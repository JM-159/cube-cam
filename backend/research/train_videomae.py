"""Turn model on a pretrained video network: VideoMAE-small fine-tuned on Something-Something v2
(Tong et al. 2022, "VideoMAE"; the authors' weights, via Kaggle Models
`itsraininnnn/videomae-small-finetuned-ssv2`).  SSv2 is 220k short clips of hands moving things in a
direction ("turning something left"), the nearest public pretraining to cube turns.

Same data and classes as research/kaggle/train_turns.py (synthetic crops only): input 16 frames of
the 128x128 cube-following crop, scaled to 224x224; output one of the 55 classes ("no turn" or a
move) for every 2 frames (VideoMAE's tubelet), repeated to frames.  A whole solve is read in windows
every 8 frames, the class probabilities averaged where windows overlap.

    python train_videomae.py --data <dir with labels.json, crops/> --model <dir with config.json> --out <dir>
Writes videomae_turns.pt (best weights + network config) and log.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASES = ["R", "L", "M", "U", "D", "E", "F", "B", "S", "Rw", "Lw", "Uw", "Dw", "Fw", "Bw", "x", "y", "z"]
POWERS = ["", "'", "2"]
CLASSES = ["-"] + [b + p for b in BASES for p in POWERS]
WIN, STRIDE, SIZE = 16, 8, 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


# ---------------------------------------------------------------- data

def read_crop_video(path: str) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return np.stack(frames) if frames else np.zeros((0, 128, 128, 3), np.uint8)


def prep(v: np.ndarray, train: bool) -> torch.Tensor:
    """T x 128 x 128 x 3 BGR crops -> T x 3 x 224 x 224, RGB, normalised as VideoMAE was trained."""
    if train:
        s = random.randint(100, 128)
        ox, oy = random.randint(0, 128 - s), random.randint(0, 128 - s)
        v = v[:, oy:oy + s, ox:ox + s]
    else:
        v = v[:, 8:120, 8:120]          # the centre 112, as the pixel model tests
    v = np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR) for f in v])[..., ::-1]
    v = v.astype(np.float32)
    if train:
        v = v * np.random.uniform(0.7, 1.3, 3) + np.random.uniform(-25, 25)       # colour and brightness
        if random.random() < 0.3:
            v = v.mean(-1, keepdims=True).repeat(3, -1) * 0.5 + v * 0.5          # washed-out colour
        v = np.clip(v, 0, 255)
    v = ((v - MEAN) / STD).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(v)).permute(0, 3, 1, 2)


class Windows(torch.utils.data.Dataset):
    """Random 16-frame windows of random training clips; with `real`, a share of them from real solves."""

    def __init__(self, root, names, labels, count, real=None, real_share=0.0):
        self.root, self.names, self.labels, self.count = root, names, labels, count
        self.real, self.real_share = real, real_share     # real: (root, names, labels)
        self.cache = {}

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if self.real and random.random() < self.real_share:
            root, names, labels = self.real
            name = random.choice(names)
            if name not in self.cache:          # a few long videos: keep them in memory
                self.cache[name] = read_crop_video(os.path.join(root, "crops", name + "_crop.mp4"))
            v = self.cache[name]
        else:
            root, names, labels = self.root, self.names, self.labels
            name = random.choice(names)
            v = read_crop_video(os.path.join(root, "crops", name + "_crop.mp4"))
        y = np.array(labels[name]["y"], np.int64)
        n = min(len(v), len(y))
        v, y = v[:n], y[:n]
        if n >= WIN:
            # windows that hold a turn twice as often as chance: most frames are "no turn"
            turning = np.flatnonzero(y > 0)
            if len(turning) and random.random() < 0.5:
                c = int(random.choice(turning))
                s = min(max(0, c - random.randint(0, WIN - 1)), n - WIN)
            else:
                s = random.randint(0, n - WIN)
            v, y = v[s:s + WIN], y[s:s + WIN]
        else:
            v = np.concatenate([v, np.repeat(v[-1:], WIN - n, 0)])
            y = np.concatenate([y, np.full(WIN - n, -100)])
        return prep(v, True), torch.from_numpy(y)


# ---------------------------------------------------------------- model

class TurnMAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import VideoMAEModel
        self.mae = VideoMAEModel(config)
        d = config.hidden_size
        self.t = config.num_frames // config.tubelet_size
        self.hw = (config.image_size // config.patch_size) ** 2
        self.norm = nn.LayerNorm(d)
        self.temporal = nn.Conv1d(d, d, 3, padding=1)
        self.head = nn.Linear(d, len(CLASSES))

    @classmethod
    def pretrained(cls, path):
        from transformers import VideoMAEConfig, VideoMAEModel
        cfg = VideoMAEConfig.from_pretrained(path)
        m = cls(cfg)
        m.mae = VideoMAEModel.from_pretrained(path)
        return m

    def forward(self, x):  # B x 16 x 3 x H x W -> B x classes x 16
        h = self.mae(pixel_values=x).last_hidden_state
        B = h.shape[0]
        h = self.norm(h.view(B, self.t, self.hw, -1).mean(2))           # B x 8 x d: one per 2 frames
        h = h + F.gelu(self.temporal(h.transpose(1, 2))).transpose(1, 2)
        return self.head(h).transpose(1, 2).repeat_interleave(WIN // self.t, dim=2)


@torch.no_grad()
def predict(model, frames: torch.Tensor, dev, chunk: int = 16) -> np.ndarray:
    """frames: T x 3 x 224 x 224 (prepared) -> T x classes probabilities, windows every 8 frames."""
    n = len(frames)
    if n < WIN:
        frames = torch.cat([frames, frames[-1:].repeat(WIN - n, 1, 1, 1)])
    T = len(frames)
    starts = list(range(0, T - WIN + 1, STRIDE))
    if starts[-1] != T - WIN:
        starts.append(T - WIN)
    acc = torch.zeros(T, len(CLASSES))
    cnt = torch.zeros(T, 1)
    for i in range(0, len(starts), chunk):
        ss = starts[i:i + chunk]
        x = torch.stack([frames[s:s + WIN] for s in ss]).to(dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            p = F.softmax(model(x).float(), 1).cpu()
        for s, pi in zip(ss, p):
            acc[s:s + WIN] += pi.T
            cnt[s:s + WIN] += 1
    return (acc / cnt)[:n].numpy()


# ---------------------------------------------------------------- scoring (as train_turns.py)

def segments(pred, min_len: int = 2) -> list[str]:
    out, prev, run = [], 0, 0
    for c in list(pred) + [0]:
        if c == prev:
            run += 1
            continue
        if prev != 0 and run >= min_len:
            out.append(CLASSES[prev])
        prev, run = c, 1
    return out


def edit(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]


def evaluate_real(model, root, names, labels, dev) -> dict:
    """Real held-out solves: the moves read against the typed moves (as research/evalturns.py)."""
    model.eval()
    out, errs, moves = {}, 0, 0
    for name in names:
        v = read_crop_video(os.path.join(root, "crops", name + "_crop.mp4"))
        p = predict(model, prep(v, False), dev).argmax(1)
        got = segments(p, max(2, round(labels[name]["fps"] / 30)))
        truth = labels[name]["moves"]
        e = edit(got, truth)
        out[name] = {"error": round(e / len(truth), 3), "output": len(got), "typed": len(truth)}
        errs += e
        moves += len(truth)
    model.train()
    out["move_error"] = errs / max(moves, 1)
    return out


def evaluate(model, root, names, labels, dev) -> dict:
    model.eval()
    right = total = right_t = total_t = errs = moves = 0
    for name in names:
        v = read_crop_video(os.path.join(root, "crops", name + "_crop.mp4"))
        y = np.array(labels[name]["y"], np.int64)
        n = min(len(v), len(y))
        p = predict(model, prep(v[:n], False), dev).argmax(1)
        y = y[:n]
        right += int((p == y).sum())
        total += n
        t = y > 0
        right_t += int((p[t] == y[t]).sum())
        total_t += int(t.sum())
        truth = segments(y, 1)
        errs += edit(segments(p), truth)
        moves += len(truth)
    model.train()
    return {"frame_acc": right / max(total, 1), "turn_frame_acc": right_t / max(total_t, 1),
            "move_error": errs / max(moves, 1)}


# ---------------------------------------------------------------- training

def find(pattern: str) -> str:
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        raise SystemExit(f"nothing matches {pattern}")
    return os.path.dirname(hits[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="default: the folder under /kaggle/input with labels.json")
    ap.add_argument("--model", default=None, help="default: the VideoMAE folder under /kaggle/input")
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4, help="pretrained network; the new head gets 10x")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--checkpointing", action="store_true", help="less GPU memory, slower")
    ap.add_argument("--init", default=None, help="start from these weights (a videomae_turns.pt) instead of --model")
    ap.add_argument("--real", default=None, help="folder of real solves (research/realpack.py) to mix in")
    ap.add_argument("--real_share", type=float, default=0.5, help="share of training windows from real solves")
    ap.add_argument("--holdout", default="sample_7,sample_11", help="real solves kept out of training, tested")
    a = ap.parse_args()
    a.data = a.data or find("/kaggle/input/**/labels.json")
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = json.load(open(os.path.join(a.data, "labels.json")))
    names = sorted(labels)
    val, tr = names[: a.val], names[a.val:]
    print(f"{len(tr)} training clips, {len(val)} validation clips, device {dev}", flush=True)
    real = held = None
    if a.real:
        rlab = json.load(open(os.path.join(a.real, "labels.json")))
        held = [n for n in a.holdout.split(",") if n in rlab]
        rtr = sorted(n for n in rlab if n not in held)
        real = (a.real, rtr, rlab)
        print(f"real solves: training {rtr}, held out {held}, {a.real_share:.0%} of windows real", flush=True)

    if a.init:
        from transformers import VideoMAEConfig
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        model = TurnMAE(VideoMAEConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
        model = model.to(dev)
        print("starting from", a.init, ck.get("val"), flush=True)
    else:
        a.model = a.model or find("/kaggle/input/**/videomae*/config.json")
        model = TurnMAE.pretrained(a.model).to(dev)
    if real and held:
        r = evaluate_real(model, a.real, held, real[2], dev)
        print("real held-out before training", json.dumps(r), flush=True)
    if a.checkpointing:
        model.mae.gradient_checkpointing_enable()
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)
    head = [p for n, p in model.named_parameters() if not n.startswith("mae.")]
    opt = torch.optim.AdamW([{"params": model.mae.parameters(), "lr": a.lr},
                             {"params": head, "lr": a.lr * 10}], weight_decay=0.05)
    warm = 300

    def lr_at(step):
        if step < warm:
            return step / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    w = torch.ones(len(CLASSES), device=dev)
    w[0] = 0.3
    dl = torch.utils.data.DataLoader(Windows(a.data, tr, labels, a.steps * a.batch, real, a.real_share),
                                     batch_size=a.batch,
                                     num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    log, best, t0 = [], None, time.time()
    model.train()
    for step, (x, y) in enumerate(dl, 1):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            o = model(x)
        loss = F.cross_entropy(o.float(), y, weight=w, ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 50 == 0:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
            print(f"step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s gpu {mem:.1f}GB", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(model, a.data, val, labels, dev)
            if real and held:
                r["real_heldout"] = evaluate_real(model, a.real, held, real[2], dev)
            r.update(step=step, loss=float(loss.item()), seconds=round(time.time() - t0))
            log.append(r)
            print("val", json.dumps(r), flush=True)
            ck = {"model": model.state_dict(), "config": model.mae.config.to_dict(), "classes": CLASSES,
                  "win": WIN, "stride": STRIDE, "size": SIZE, "val": r}
            if real:  # chosen by the held-out solves would flatter them: keep the last weights
                torch.save(ck, os.path.join(a.out, "videomae_turns.pt"))
            elif best is None or r["move_error"] < best:
                best = r["move_error"]
                torch.save(ck, os.path.join(a.out, "videomae_turns.pt"))
            json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
        if step >= a.steps:
            break


if __name__ == "__main__":
    main()

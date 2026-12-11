"""Turn model, step 8 of the video brief: which move is turning in every frame of a solve video.

Trained on the synthetic clips only (research/solvesynth.py -> research/synthpack.py), on Kaggle's
GPU or locally.  Input: a 128x128 video crop that follows the cube.  Output per frame: one of
1 + 18 x 3 classes ("no turn", or a move such as R, R', R2, M, x2, Rw').

Model: a small CNN per frame (from scratch, no downloaded weights) -> 256 numbers per frame -> a
two-stage MS-TCN (Abu Farha & Gall 2019: dilated temporal convolutions, the second stage refining
the first) -> per-frame class.  Loss: cross-entropy per frame plus MS-TCN's smoothing term.

    python train_turns.py --data <folder with labels.json and crops/> --out <folder> [--steps N]
Writes turns.pt (best weights), log.json (losses and validation scores).
"""

from __future__ import annotations

import argparse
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
SIZE = 112          # network input (random 112 crop of the 128 video while training, centre when testing)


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


class Clips(torch.utils.data.Dataset):
    def __init__(self, root: str, names: list[str], labels: dict, length: int, train: bool, per_epoch: int):
        self.root, self.names, self.labels = root, names, labels
        self.length, self.train, self.per_epoch = length, train, per_epoch

    def __len__(self):
        return self.per_epoch if self.train else len(self.names)

    def __getitem__(self, i):
        name = random.choice(self.names) if self.train else self.names[i]
        v = read_crop_video(os.path.join(self.root, "crops", name + "_crop.mp4"))
        y = np.array(self.labels[name]["y"], np.int64)
        n = min(len(v), len(y))
        v, y = v[:n], y[:n]
        L = self.length if self.train else n
        if n >= L:
            s = random.randint(0, n - L) if self.train else 0
            v, y = v[s:s + L], y[s:s + L]
        else:  # pad (masked out of the loss)
            v = np.concatenate([v, np.repeat(v[-1:], L - n, 0)])
            y = np.concatenate([y, np.full(L - n, -100)])
        if self.train:
            ox, oy = random.randint(0, 128 - SIZE), random.randint(0, 128 - SIZE)
            v = v[:, oy:oy + SIZE, ox:ox + SIZE].astype(np.float32)
            v = v * np.random.uniform(0.7, 1.3, 3) + np.random.uniform(-25, 25)        # colour and brightness
            if random.random() < 0.3:
                v = v.mean(-1, keepdims=True).repeat(3, -1) * 0.5 + v * 0.5           # washed-out colour
            v = np.clip(v, 0, 255).astype(np.float32)
        else:
            o = (128 - SIZE) // 2
            v = v[:, o:o + SIZE, o:o + SIZE].astype(np.float32)
        x = torch.from_numpy(v).permute(0, 3, 1, 2) / 255.0  # T x 3 x H x W
        return x, torch.from_numpy(y)


# ---------------------------------------------------------------- model

def block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class FrameNet(nn.Module):
    """112x112 picture -> 256 numbers."""

    def __init__(self, dim=256):
        super().__init__()
        self.net = nn.Sequential(block(3, 32, 2), block(32, 64, 2), block(64, 128, 2), block(128, 192, 2),
                                 block(192, dim, 2), nn.AdaptiveAvgPool2d(1))

    def forward(self, x):
        return self.net(x).flatten(1)


class Stage(nn.Module):
    def __init__(self, cin, ch, ncls, layers=10):
        super().__init__()
        self.inp = nn.Conv1d(cin, ch, 1)
        self.dil = nn.ModuleList([nn.Conv1d(ch, ch, 3, padding=2 ** i, dilation=2 ** i) for i in range(layers)])
        self.pw = nn.ModuleList([nn.Conv1d(ch, ch, 1) for _ in range(layers)])
        self.out = nn.Conv1d(ch, ncls, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        h = self.inp(x)
        for d, p in zip(self.dil, self.pw):
            h = h + self.drop(p(F.relu(d(h))))
        return self.out(h)


class TurnNet(nn.Module):
    def __init__(self, ncls=len(CLASSES), dim=256, ch=96, stages=2):
        super().__init__()
        self.frame = FrameNet(dim)
        self.stages = nn.ModuleList([Stage(dim, ch, ncls)] + [Stage(ncls, ch, ncls) for _ in range(stages - 1)])

    def forward(self, x):  # x: B x T x 3 x H x W -> list of B x C x T (one per stage)
        B, T = x.shape[:2]
        f = self.frame(x.flatten(0, 1)).view(B, T, -1).transpose(1, 2)
        outs = []
        h = self.stages[0](f)
        outs.append(h)
        for s in self.stages[1:]:
            h = s(F.softmax(h, 1))
            outs.append(h)
        return outs


# ---------------------------------------------------------------- scoring

def segments(pred: np.ndarray, min_len: int = 2) -> list[str]:
    """Per-frame classes -> the moves in order (runs of one class, shorter runs dropped)."""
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


@torch.no_grad()
def evaluate(model, loader, dev) -> dict:
    model.eval()
    right = total = right_t = total_t = 0
    errs = moves = 0
    for x, y in loader:
        x = x.to(dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            p = model(x)[-1].argmax(1).cpu().numpy()
        y = y.numpy()
        for pi, yi in zip(p, y):
            m = yi >= 0
            pi, yi = pi[m], yi[m]
            right += int((pi == yi).sum())
            total += len(yi)
            t = yi > 0
            right_t += int((pi[t] == yi[t]).sum())
            total_t += int(t.sum())
            truth = segments(yi, 1)
            errs += edit(segments(pi), truth)
            moves += len(truth)
    model.train()
    return {"frame_acc": right / max(total, 1), "turn_frame_acc": right_t / max(total_t, 1),
            "move_error": errs / max(moves, 1)}


# ---------------------------------------------------------------- training

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="default: the folder under /kaggle/input with labels.json")
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--length", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=1000)
    a = ap.parse_args()
    if a.data is None:
        import glob
        found = glob.glob("/kaggle/input/**/labels.json", recursive=True)
        if not found:
            raise SystemExit("no labels.json under /kaggle/input")
        a.data = os.path.dirname(found[0])
    torch.manual_seed(0)
    random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = json.load(open(os.path.join(a.data, "labels.json")))
    names = sorted(labels)
    val, tr = names[: a.val], names[a.val:]
    print(f"{len(tr)} training clips, {len(val)} validation clips, device {dev}", flush=True)
    dl = torch.utils.data.DataLoader(Clips(a.data, tr, labels, a.length, True, a.steps * a.batch), batch_size=a.batch,
                                     num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    vl = torch.utils.data.DataLoader(Clips(a.data, val, labels, 0, False, 0), batch_size=1, num_workers=a.workers)
    model = TurnNet().to(dev)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    w = torch.ones(len(CLASSES), device=dev)
    w[0] = 0.3  # most frames are "no turn"
    log, best, t0 = [], None, time.time()
    for step, (x, y) in enumerate(dl, 1):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            outs = model(x)
            loss = 0
            for o in outs:
                loss = loss + F.cross_entropy(o.float(), y, weight=w, ignore_index=-100)
                lp = F.log_softmax(o.float(), 1)
                sm = F.mse_loss(lp[:, :, 1:], lp.detach()[:, :, :-1], reduction="none").clamp(0, 16)
                loss = loss + 0.15 * (sm.mean(1) * (y[:, 1:] >= 0)).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(model, vl, dev)
            r.update(step=step, loss=float(loss.item()), seconds=round(time.time() - t0))
            log.append(r)
            print("val", json.dumps(r), flush=True)
            if best is None or r["move_error"] < best:
                best = r["move_error"]
                torch.save({"model": model.state_dict(), "classes": CLASSES, "size": SIZE, "val": r},
                           os.path.join(a.out, "turns.pt"))
            json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
        if step >= a.steps:
            break


if __name__ == "__main__":
    main()

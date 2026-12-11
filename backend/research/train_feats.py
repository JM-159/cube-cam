"""Option 1 turn model: the same temporal model as kaggle/train_turns.py (MS-TCN, 55 classes), but each
frame is described by what the app's sticker model found (stickerfeats.py), not by pixels.

Per frame, the stickers are put on a 24 x 24 grid around the cube, in cubie units (+-4 sticker gaps
from the cube's middle), with 4 channels: score, and the score-weighted face direction x, y, z.  A 5th
channel is the grey change since the last frame in the cube's area (motion).  Training adds the
reader's real faults: missed stickers, empty frames, false stickers, position and direction noise.

    .venv/Scripts/python research/train_feats.py train <feats folder> <labels.json> <out> [--steps N]
    .venv/Scripts/python research/train_feats.py test <feats.pt> <real feats folder> <tag> [--nomotion]
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "kaggle"))

from train_turns import CLASSES, Stage, edit, segments  # noqa: E402

G = 24          # grid cells per side
EXTENT = 4.0    # grid covers +-EXTENT sticker gaps around the cube's middle
CH = 5


# ---------------------------------------------------------------- features

def load(path: str, mirror: bool = False) -> dict:
    d = dict(np.load(path))
    n = d["n"].astype(int)
    st = d["st"].astype(np.float32)
    if mirror:  # left-right mirror image of the video
        W = float(d["size"][0])
        st[:, 0] = W - st[:, 0]
        st[:, 2] *= -1
        d["hint"] = d["hint"].copy()
        d["hint"][:, 0] = W - d["hint"][:, 0]
        d["grey"] = d["grey"][:, :, ::-1]
    off = np.concatenate([[0], np.cumsum(n)])
    per = [st[off[i]:off[i + 1]] for i in range(len(n))]
    gaps = []
    for s in per:
        if len(s) >= 4:
            dd = np.linalg.norm(s[:, None, :2] - s[None, :, :2], axis=-1)
            np.fill_diagonal(dd, np.inf)
            gaps.append(float(np.median(dd.min(1))))
    gap = float(np.median(gaps)) if gaps else 20.0
    # the cube's middle per frame: the finder's box centre, smoothed, carried over where lost
    hint = d["hint"]
    known = np.nonzero(~np.isnan(hint[:, 0]))[0]
    c = hint[known[0], :2].copy() if len(known) else np.array([0.0, 0.0])
    centre = np.zeros((len(n), 2), np.float32)
    for i in range(len(n)):
        if not np.isnan(hint[i, 0]):
            c = 0.6 * c + 0.4 * hint[i, :2]
        centre[i] = c
    grey = d["grey"].astype(np.float32)
    mot = np.zeros_like(grey)
    mot[1:] = np.abs(grey[1:] - grey[:-1]) / 32.0
    mot[1:][np.isnan(hint[1:, 0]) | np.isnan(hint[:-1, 0])] = 0
    # relative to the clip's own strong motion: real video changes far more overall (noise, hands,
    # background in the box) than the drawn clips
    big = mot[mot > 0]
    mot = np.clip(mot / max(float(np.percentile(big, 95)) if big.size else 1.0, 1e-3), 0, 2)
    return {"per": per, "gap": gap, "centre": centre, "mot": mot, "fps": float(d["fps"])}


def raster(c: dict, s0: int, s1: int, aug: bool, motion: bool = True) -> np.ndarray:
    """Frames s0..s1 of a loaded clip -> (T, CH, G, G) float32."""
    T = s1 - s0
    out = np.zeros((T, CH, G, G), np.float32)
    gap = c["gap"] * (np.random.uniform(0.85, 1.15) if aug else 1.0)
    shift = np.random.uniform(-0.5, 0.5, 2) if aug else np.zeros(2)
    drop = np.random.uniform(0.0, 0.65) if aug else 0.0
    for t in range(T):
        s = c["per"][s0 + t]
        if aug:
            if random.random() < 0.05:
                s = s[:0]
            elif len(s):
                s = s[np.random.rand(len(s)) >= drop].copy()
                s[:, :2] += np.random.normal(0, 0.1 * gap, (len(s), 2))
                s[:, 2:5] += np.random.normal(0, 0.1, (len(s), 3))
                s[:, 5] = np.clip(s[:, 5] * np.random.uniform(0.8, 1.2, len(s)), 0, 1)
            if random.random() < 0.2:  # false stickers (fingers, the desk)
                k = random.randint(1, 3)
                fake = np.zeros((k, 6), np.float32)
                fake[:, :2] = c["centre"][s0 + t] + np.random.uniform(-EXTENT, EXTENT, (k, 2)) * gap
                v = np.random.normal(0, 1, (k, 3))
                fake[:, 2:5] = v / np.linalg.norm(v, axis=1, keepdims=True)
                fake[:, 5] = np.random.uniform(0.35, 0.7, k)
                s = np.concatenate([s, fake])
        if not len(s):
            continue
        rel = (s[:, :2] - c["centre"][s0 + t]) / gap + shift
        ij = np.floor((rel + EXTENT) / (2 * EXTENT) * G).astype(int)
        ok = (ij >= 0).all(1) & (ij < G).all(1)
        ij, s = ij[ok], s[ok]
        nrm = s[:, 2:5] / np.maximum(np.linalg.norm(s[:, 2:5], axis=1, keepdims=True), 1e-6)
        w = s[:, 5]
        np.add.at(out[t, 0], (ij[:, 1], ij[:, 0]), w)
        for k in range(3):
            np.add.at(out[t, 1 + k], (ij[:, 1], ij[:, 0]), w * nrm[:, k])
    if motion:
        m = c["mot"][s0:s1]
        if aug:
            m = m * np.random.uniform(0.6, 1.5)
        out[:, 4] = np.stack([cv2.resize(x, (G, G), interpolation=cv2.INTER_LINEAR) for x in m])
    return out


# ---------------------------------------------------------------- model

class FeatNet(nn.Module):
    def __init__(self, ncls=len(CLASSES), dim=192, ch=96, stages=2):
        super().__init__()

        def blk(a, b, s):
            return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

        self.frame = nn.Sequential(blk(CH, 48, 1), blk(48, 64, 2), blk(64, 96, 1), blk(96, 128, 2), blk(128, dim, 2),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.stages = nn.ModuleList([Stage(dim, ch, ncls)] + [Stage(ncls, ch, ncls) for _ in range(stages - 1)])

    def forward(self, x):  # B x T x CH x G x G
        B, T = x.shape[:2]
        f = self.frame(x.flatten(0, 1)).view(B, T, -1).transpose(1, 2)
        h = self.stages[0](f)
        outs = [h]
        for s in self.stages[1:]:
            h = s(F.softmax(h, 1))
            outs.append(h)
        return outs


# ---------------------------------------------------------------- data

class Clips(torch.utils.data.Dataset):
    def __init__(self, clips, length, train, per_epoch, motion=True):
        self.clips, self.length, self.train, self.per_epoch, self.motion = clips, length, train, per_epoch, motion

    def __len__(self):
        return self.per_epoch if self.train else len(self.clips)

    def __getitem__(self, i):
        c, y = random.choice(self.clips) if self.train else self.clips[i]
        n = min(len(c["per"]), len(y))
        L = self.length if self.train else n
        s0 = random.randint(0, n - L) if self.train and n > L else 0
        s1 = min(n, s0 + L)
        x = raster(c, s0, s1, self.train, self.motion)
        yy = np.array(y[s0:s1], np.int64)
        if len(x) < L:
            x = np.concatenate([x, np.zeros((L - len(x),) + x.shape[1:], np.float32)])
            yy = np.concatenate([yy, np.full(L - len(yy), -100)])
        return torch.from_numpy(x), torch.from_numpy(yy)


def evaluate(model, clips, dev, motion=True):
    model.eval()
    right = total = right_t = total_t = errs = moves = 0
    with torch.no_grad():
        for c, y in clips:
            n = min(len(c["per"]), len(y))
            x = torch.from_numpy(raster(c, 0, n, False, motion))[None].to(dev)
            p = model(x)[-1][0].argmax(0).cpu().numpy()
            yi = np.array(y[:n])
            right += int((p == yi).sum())
            total += n
            t = yi > 0
            right_t += int((p[t] == yi[t]).sum())
            total_t += int(t.sum())
            truth = segments(yi, 1)
            errs += edit(segments(p), truth)
            moves += len(truth)
    model.train()
    return {"frame_acc": right / max(total, 1), "turn_frame_acc": right_t / max(total_t, 1),
            "move_error": errs / max(moves, 1)}


def train(a):
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = json.load(open(a.labels))
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.feats, "clip_*.npz")))
    names = [n for n in names if n in labels]
    t = time.time()
    clips = [(load(os.path.join(a.feats, n + ".npz")), labels[n]["y"]) for n in names]
    print(f"{len(clips)} clips loaded in {time.time() - t:.0f}s, device {dev}", flush=True)
    val, tr = clips[: a.val], clips[a.val:]
    os.makedirs(a.out, exist_ok=True)
    dl = torch.utils.data.DataLoader(Clips(tr, a.length, True, a.steps * a.batch, not a.nomotion), batch_size=a.batch,
                                     num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    model = FeatNet(dim=a.dim, ch=a.ch).to(dev)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    w = torch.ones(len(CLASSES), device=dev)
    w[0] = 0.3
    log, best, t0 = [], None, time.time()
    for step, (x, y) in enumerate(dl, 1):
        x, y = x.to(dev), y.to(dev)
        outs = model(x)
        loss = 0
        for o in outs:
            loss = loss + F.cross_entropy(o, y, weight=w, ignore_index=-100)
            lp = F.log_softmax(o, 1)
            sm = F.mse_loss(lp[:, :, 1:], lp.detach()[:, :, :-1], reduction="none").clamp(0, 16)
            loss = loss + 0.15 * (sm.mean(1) * (y[:, 1:] >= 0)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(model, val, dev, not a.nomotion)
            r.update(step=step, loss=float(loss.item()), seconds=round(time.time() - t0))
            log.append(r)
            print("val", json.dumps(r), flush=True)
            if best is None or r["move_error"] < best:
                best = r["move_error"]
                torch.save({"model": model.state_dict(), "classes": CLASSES, "val": r, "motion": not a.nomotion,
                            "dim": a.dim, "ch": a.ch},
                           os.path.join(a.out, "feats.pt"))
            json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
        if step >= a.steps:
            break


MIRROR = {"R": "L", "L": "R", "Rw": "Lw", "Lw": "Rw", "M": "M", "x": "x"}  # bases whose direction keeps its name


def mirror_move(m: str) -> str:
    """The move seen in a left-right mirror: R <-> L', U -> U', M -> M, x -> x, y -> y'."""
    base = m.rstrip("'2")
    pw = m[len(base):]
    if base in ("R", "L", "Rw", "Lw"):
        b = MIRROR[base]
    else:
        b = base
    keep = base in ("M", "x")
    if pw == "2":
        return b + "2"
    inv = pw != "'"
    return b + ("'" if inv != keep and not (keep and pw == "'") else "") if not keep else b + pw


Y2 = {"R": "L", "L": "R", "F": "B", "B": "F", "Rw": "Lw", "Lw": "Rw", "Fw": "Bw", "Bw": "Fw"}
Y2_FLIP = {"M", "S", "x", "z"}  # these keep their layer but turn the other way round when seen from behind


def behind(m: str) -> str:
    """The move as named by someone facing the camera, when the model names it as if from the camera's
    side (the synthetic camera looks over the solver's shoulder; a camera facing the solver sees the
    back face): conjugation by y2."""
    base = m.rstrip("'2")
    pw = m[len(base):]
    if base in Y2_FLIP and pw != "2":
        pw = "" if pw == "'" else "'"
    return Y2.get(base, base) + pw


def test(a):
    from evalturns import typed
    from harness import SCANS

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.weights, map_location=dev)
    model = FeatNet(dim=ck.get("dim", 192), ch=ck.get("ch", 96)).to(dev).eval()
    model.load_state_dict(ck["model"])
    motion = ck.get("motion", True)
    out = os.path.join(SCANS, "runs", dt.datetime.now().strftime("%Y-%m-%d_%H%M") + f"_feats-{a.tag}")
    os.makedirs(out)
    res = {"weights": a.weights, "val": ck.get("val"), "samples": {}}
    tot_e = tot_n = tot_ef = 0
    for p in sorted(glob.glob(os.path.join(a.real, "sample_*.npz")), key=lambda p: int(p.split("_")[-1][:-4])):
        n = int(p.split("_")[-1][:-4])
        c = load(p, a.mirror)
        with torch.no_grad():
            x = torch.from_numpy(raster(c, 0, len(c["per"]), False, motion))[None].to(dev)
            pred = model(x)[-1][0].argmax(0).cpu().numpy()
        got = segments(pred, 2)
        if a.mirror:
            got = [mirror_move(g) for g in got]
        if a.behind:
            got = [behind(g) for g in got]
        truth = typed(n)
        e = edit(got, truth)
        ef = edit([g.rstrip("'2") for g in got], [t.rstrip("'2") for t in truth])
        tot_e, tot_n, tot_ef = tot_e + e, tot_n + len(truth), tot_ef + ef
        res["samples"][n] = {"frames": len(pred), "typed": len(truth), "output": len(got), "edit": e,
                             "error": round(e / len(truth), 3), "layer_error": round(ef / len(truth), 3),
                             "moves": " ".join(got), "truth": " ".join(truth)}
        print(n, {k: v for k, v in res["samples"][n].items() if k not in ("moves", "truth")}, flush=True)
    res["error"] = round(tot_e / max(tot_n, 1), 3)
    res["layer_error"] = round(tot_ef / max(tot_n, 1), 3)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    print("overall move error", res["error"], "layer only", res["layer_error"], "->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("feats")
    t.add_argument("labels")
    t.add_argument("out")
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--length", type=int, default=96)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--val", type=int, default=100)
    t.add_argument("--eval_every", type=int, default=1000)
    t.add_argument("--nomotion", action="store_true")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--dim", type=int, default=192)
    t.add_argument("--ch", type=int, default=96)
    e = sub.add_parser("test")
    e.add_argument("weights")
    e.add_argument("real")
    e.add_argument("tag")
    e.add_argument("--mirror", action="store_true")
    e.add_argument("--behind", action="store_true")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else test(a)

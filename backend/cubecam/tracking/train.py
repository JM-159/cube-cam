"""Train the sticker model on practice pictures drawn on the fly.

    python -m cubecam.tracking.train --steps 20000

Saves backend/data/models/stickers.pt and prints how well it finds stickers on a fixed set of
held-out practice pictures (they're never trained on).
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from .model import StickerNet, to_input
from .synth import render

SIZE = 256
STRIDE = 4
OUT = SIZE // STRIDE
MODELS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "models")


def targets(lab) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heatmap (OUT x OUT), face directions (3 x OUT x OUT) and where they count (OUT x OUT)."""
    heat = np.zeros((OUT, OUT), np.float32)
    nmap = np.zeros((3, OUT, OUT), np.float32)
    nmask = np.zeros((OUT, OUT), np.float32)
    yy, xx = np.mgrid[0:OUT, 0:OUT].astype(np.float32)
    for (x, y), n, r in zip(lab.xy, lab.normal, lab.radius):
        cx, cy = (x - STRIDE / 2 + 0.5) / STRIDE, (y - STRIDE / 2 + 0.5) / STRIDE
        sig = max(0.8, r / STRIDE / 2.5)
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig))
        heat = np.maximum(heat, g)
        ix, iy = int(round(cx)), int(round(cy))
        if 0 <= ix < OUT and 0 <= iy < OUT:
            heat[iy, ix] = 1.0  # the sticker's own cell is exactly 1: that is what counts as "here"
        disc = ((xx - cx) ** 2 + (yy - cy) ** 2) <= max(1.0, 0.6 * r / STRIDE) ** 2
        nmap[:, disc] = n[:, None]
        nmask[disc] = 1.0
    return heat, nmap, nmask


_REAL = None


def _real():
    """Labels made from real videos (verified.py, or pseudo.py), if any."""
    global _REAL
    if _REAL is None:
        path = os.environ.get("CUBECAM_REAL_LABELS") or os.path.join(os.path.dirname(__file__), "..", "..", "data", "pseudo", "labels.npz")
        _REAL = dict(np.load(path, allow_pickle=True)) if os.path.exists(path) else {}
    return _REAL


def real_sample(rng: np.random.Generator):
    """A real labelled frame, randomly zoomed, moved, flipped and recoloured."""
    import cv2

    from .synth import Label

    d = _real()
    i = int(rng.integers(0, len(d["crops"])))
    img, P, N, box = d["crops"][i], np.asarray(d["pts"][i], float), np.asarray(d["nrms"][i], float), d["boxes"][i].astype(float)
    s = rng.uniform(0.7, 1.4)
    a = rng.uniform(-0.3, 0.3)
    c = SIZE / 2
    M = cv2.getRotationMatrix2D((c, c), np.degrees(a), s)
    M[:, 2] += rng.uniform(-30, 30, 2)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    skin = ((hsv[..., 0] <= 20) | (hsv[..., 0] >= 170)) & (hsv[..., 1] >= 30) & (hsv[..., 1] <= 175) & (hsv[..., 2] > 70)
    skin = cv2.erode(skin.astype(np.uint8), np.ones((5, 5), np.uint8))  # fingers, not the edge of an orange sticker
    img = cv2.warpAffine(img, M, (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT)
    skin = cv2.warpAffine(skin, M, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    P = P @ M[:, :2].T + M[:, 2]
    ca, sa = np.cos(-a), np.sin(-a)  # rotating the picture turns the face directions about the view axis
    N = N @ np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]).T
    corners = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]) @ M[:, :2].T + M[:, 2]
    box = np.array([*corners.min(axis=0), *corners.max(axis=0)])
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()
        skin = skin[:, ::-1].copy()
        P[:, 0] = SIZE - 1 - P[:, 0]
        N[:, 0] = -N[:, 0]
        box = np.array([SIZE - 1 - box[2], box[1], SIZE - 1 - box[0], box[3]])
    img = np.clip(img.astype(np.float32) * rng.uniform(0.75, 1.25, 3) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    keep = (P[:, 0] >= 0) & (P[:, 0] < SIZE) & (P[:, 1] >= 0) & (P[:, 1] < SIZE)
    P, N = P[keep], N[keep]
    if len(P) > 1:
        dd = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(len(P)) * 1e9
        r = 0.4 * float(np.median(dd.min(axis=1)))
    else:
        r = 6.0
    lab = Label(P, N, np.full(len(P), r), "?" * len(P), np.zeros(len(P), int))
    heat, nmap, nmask = targets(lab)
    care = np.ones((OUT, OUT), np.float32)  # inside the cube's area, unlabelled spots aren't "no sticker"
    x0, y0, x1, y1 = (box / STRIDE).round().astype(int)
    care[max(0, y0) : max(0, y1 + 1), max(0, x0) : max(0, x1 + 1)] = 0.0
    # ...but fingers over the cube are certainly not stickers
    small = cv2.resize(skin, (OUT, OUT), interpolation=cv2.INTER_AREA) > 0
    care[small & (heat < 0.3)] = 1.0
    return img, heat, nmap, nmask, care


# share of real labels per batch.  Self-made labels (pseudo.py) made the model worse, so it is
# 0 unless --real-share is given (used with labels checked against typed solves, verified.py)
REAL_SHARE = float(os.environ.get("CUBECAM_REAL_SHARE", "0"))


def sample(seed: int):
    rng = np.random.default_rng(seed)
    if _real() and rng.random() < REAL_SHARE:
        return real_sample(rng)
    img, lab = render(rng, SIZE)
    heat, nmap, nmask = targets(lab)
    return img, heat, nmap, nmask, np.ones((OUT, OUT), np.float32)


class Stream(IterableDataset):
    def __init__(self, base_seed: int):
        self.base = base_seed

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        k = 0
        while True:
            yield sample(self.base + 1_000_003 * wid + k)
            k += 1


class Fixed(Dataset):
    def __init__(self, n: int, seed: int):
        self.n, self.seed = n, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return sample(self.seed + i)[:4]


def collate(batch):
    imgs, heat, nmap, nmask, care = zip(*batch)
    return (to_input(np.stack(imgs)), torch.from_numpy(np.stack(heat)), torch.from_numpy(np.stack(nmap)),
            torch.from_numpy(np.stack(nmask)), torch.from_numpy(np.stack(care)))


def loss_fn(out, heat, nmap, nmask, care=None):
    logit = out[:, 0]
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = heat.ge(0.99).float()
    neg_w = (1 - heat) ** 4
    # CenterNet-style focal loss on the heatmap
    lp = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    ln = -(torch.log(1 - p) * p ** 2 * neg_w * (1 - pos) * (care if care is not None else 1.0)).sum()
    npos = pos.sum().clamp(min=1)
    l_heat = (lp + ln) / npos
    n = F.normalize(out[:, 1:4], dim=1)
    l_norm = ((1 - (n * nmap).sum(1)) * nmask).sum() / nmask.sum().clamp(min=1)
    return l_heat + 2.0 * l_norm, l_heat.item(), l_norm.item()


def peaks(heat: torch.Tensor, thr: float = 0.3) -> list[np.ndarray]:
    """Local maxima of the predicted heatmap -> list of (x, y, score) in input pixels."""
    hm = torch.sigmoid(heat)
    mx = F.max_pool2d(hm[:, None], 3, 1, 1)[:, 0]
    keep = (hm == mx) & (hm > thr)
    out = []
    for b in range(hm.shape[0]):
        ys, xs = torch.nonzero(keep[b], as_tuple=True)
        s = hm[b, ys, xs]
        out.append(np.stack([(xs.float().cpu().numpy() + 0.5) * STRIDE, (ys.float().cpu().numpy() + 0.5) * STRIDE, s.cpu().numpy()], 1))
    return out


@torch.no_grad()
def evaluate(model, device, n: int = 400) -> dict:
    """Precision/recall of sticker middles (within half a sticker) and face-direction error."""
    model.eval()
    tp = fp = fn = 0
    angles = []
    rng_seed = 9_000_000
    for i in range(0, n, 16):
        items = [render(np.random.default_rng(rng_seed + j), SIZE) for j in range(i, min(n, i + 16))]
        x = to_input(np.stack([im for im, _ in items])).to(device)
        out = model(x).float()
        pk = peaks(out[:, 0])
        nrm = F.normalize(out[:, 1:4], dim=1)
        for b, (_, lab) in enumerate(items):
            used = set()
            for px, py, _ in pk[b]:
                if len(lab.xy) == 0:
                    fp += 1
                    continue
                d = np.hypot(lab.xy[:, 0] - px, lab.xy[:, 1] - py)
                j = int(d.argmin())
                if d[j] <= max(3.0, lab.radius[j]) and j not in used:
                    used.add(j)
                    tp += 1
                    gx, gy = min(OUT - 1, int(px / STRIDE)), min(OUT - 1, int(py / STRIDE))
                    pn = nrm[b, :, gy, gx].cpu().numpy()
                    angles.append(math.degrees(math.acos(float(np.clip(np.dot(pn, lab.normal[j]), -1, 1)))))
                else:
                    fp += 1
            fn += len(lab.xy) - len(used)
    model.train()
    return {
        "precision": round(tp / max(1, tp + fp), 3),
        "recall": round(tp / max(1, tp + fn), 3),
        "direction_error_deg": round(float(np.median(angles)) if angles else 180.0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", help="start from this model file instead of from scratch")
    ap.add_argument("--out", default="stickers.pt", help="file name in data/models")
    ap.add_argument("--real", help="real labels (.npz from verified.py) to mix in")
    ap.add_argument("--real-share", type=float, default=0.0, help="share of each batch taken from --real")
    args = ap.parse_args()
    global REAL_SHARE
    if args.real:
        os.environ["CUBECAM_REAL_LABELS"] = os.path.abspath(args.real)  # seen by the loader workers too
        os.environ["CUBECAM_REAL_SHARE"] = str(args.real_share)
        REAL_SHARE = args.real_share

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    os.makedirs(MODELS, exist_ok=True)
    path = os.path.abspath(os.path.join(MODELS, args.out))
    model = StickerNet().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
    elif args.resume and os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loader = DataLoader(Stream(int(time.time())), batch_size=args.batch, num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    print(f"training on {device}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M weights", flush=True)
    t0 = time.time()
    it = iter(loader)
    best = -1.0
    for step in range(1, args.steps + 1):
        x, heat, nmap, nmask, care = (v.to(device, non_blocking=True) for v in next(it))
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out = model(x)
        loss, lh, ln = loss_fn(out.float(), heat, nmap, nmask, care)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} (heat {lh:.3f}, direction {ln:.3f}) {time.time() - t0:.0f}s", flush=True)
        if step % 2000 == 0 or step == args.steps:
            m = evaluate(model, device)
            score = 2 * m["precision"] * m["recall"] / max(1e-6, m["precision"] + m["recall"])
            print(f"  held-out: {m}", flush=True)
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "metrics": m, "step": step}, path)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()

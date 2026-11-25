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
        disc = ((xx - cx) ** 2 + (yy - cy) ** 2) <= max(1.0, 0.6 * r / STRIDE) ** 2
        nmap[:, disc] = n[:, None]
        nmask[disc] = 1.0
    return heat, nmap, nmask


def sample(seed: int):
    img, lab = render(np.random.default_rng(seed), SIZE)
    heat, nmap, nmask = targets(lab)
    return img, heat, nmap, nmask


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
        return sample(self.seed + i)


def collate(batch):
    imgs, heat, nmap, nmask = zip(*batch)
    return to_input(np.stack(imgs)), torch.from_numpy(np.stack(heat)), torch.from_numpy(np.stack(nmap)), torch.from_numpy(np.stack(nmask))


def loss_fn(out, heat, nmap, nmask):
    logit = out[:, 0]
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = heat.ge(0.99).float()
    neg_w = (1 - heat) ** 4
    # CenterNet-style focal loss on the heatmap
    lp = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    ln = -(torch.log(1 - p) * p ** 2 * neg_w * (1 - pos)).sum()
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
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    os.makedirs(MODELS, exist_ok=True)
    path = os.path.abspath(os.path.join(MODELS, "stickers.pt"))
    model = StickerNet().to(device)
    if args.resume and os.path.exists(path):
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
        x, heat, nmap, nmask = (v.to(device, non_blocking=True) for v in next(it))
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out = model(x)
        loss, lh, ln = loss_fn(out.float(), heat, nmap, nmask)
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

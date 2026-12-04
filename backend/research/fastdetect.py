"""Step 4: the same sticker detection, faster (research patch for cubecam/tracking/detect.py).

detect._run refines each detected sticker's position with a small loop of GPU operations and
.item() calls (10-20 stickers x ~8 tiny GPU round trips per frame). Here the 64x64 heat map and
the direction map are copied to the CPU once and every peak is refined in one numpy step. Same
maths, same output (checked by compare()).

    import fastdetect; fastdetect.install()   # patches detect._run
"""

from __future__ import annotations

import numpy as np

import cubecam.tracking.detect as D

_orig_run = D._run


def _run_fast(img: np.ndarray, thr: float = 0.35, half: bool = False):
    import torch
    from torch.nn import functional as F

    from cubecam.tracking.model import to_input

    m, dev = D._model()
    with torch.no_grad():
        x = to_input(img[None]).to(dev)
        if half and dev == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(x).float()[0]
        else:
            out = m(x).float()[0]
        hm_t = torch.sigmoid(out[0])
        mx = F.max_pool2d(hm_t[None, None], 3, 1, 1)[0, 0]
        peak = ((hm_t == mx) & (hm_t > thr))
        nrm_t = F.normalize(out[1:4], dim=0)
        hm = hm_t.cpu().numpy()
        pk = peak.cpu().numpy()
        nrm = nrm_t.cpu().numpy()
    ys, xs = np.nonzero(pk)
    if len(ys) == 0:
        return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0)
    H, W = hm.shape
    pad = np.pad(hm, 1)
    xy = np.zeros((len(ys), 2))
    for k, (y, x) in enumerate(zip(ys, xs)):
        w = pad[y:y + 3, x:x + 3].copy()
        # cells outside the map are not part of the neighbourhood (as in the original)
        if y == 0:
            w[0] = 0
        if y == H - 1:
            w[2] = 0
        if x == 0:
            w[:, 0] = 0
        if x == W - 1:
            w[:, 2] = 0
        gy, gx = np.mgrid[y - 1:y + 2, x - 1:x + 2]
        s = w.sum()
        xy[k] = (((gx * w).sum() / s + 0.5) * D.STRIDE, ((gy * w).sum() / s + 0.5) * D.STRIDE)
    return xy, nrm[:, ys, xs].T, hm[ys, xs]


def install(half: bool = False) -> None:
    D._run = (lambda img, thr=0.35: _run_fast(img, thr, half))


def uninstall() -> None:
    D._run = _orig_run


def compare(n_frames: int = 150) -> None:
    import glob
    import time

    import cv2

    p = glob.glob("D:/Claude/Cube Cam/Sample Video/1080p/sample-7_*.mp4")[0]
    frames = []
    cap = cv2.VideoCapture(p)
    cap.set(cv2.CAP_PROP_POS_MSEC, 9000)
    for _ in range(n_frames):
        frames.append(cap.read()[1])
    for label, setup in (("original", uninstall), ("fast", lambda: install(False)), ("fast + fp16", lambda: install(True))):
        setup()
        D.find_stickers(frames[0], None)
        hint, res = None, []
        t = time.perf_counter()
        for f in frames:
            xy, nn, s, h2 = D.find_stickers(f, hint)
            res.append(xy)
            hint = h2 or hint
        dt = (time.perf_counter() - t) / len(frames)
        if label == "original":
            ref = res
            diff = 0.0
        else:
            diffs = [np.abs(a - b).max() if len(a) == len(b) and len(a) else (0.0 if len(a) == len(b) else np.inf) for a, b in zip(ref, res)]
            diff = float(np.max(diffs))
        print(f"{label:12s} {1000*dt:6.1f} ms/frame   largest position difference vs original: {diff:.3f} px")
    uninstall()


if __name__ == "__main__":
    compare()

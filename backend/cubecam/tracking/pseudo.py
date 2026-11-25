"""Make training labels from real videos with the current model (self-training).

For frames where the model confidently finds a face (enough stickers on a regular 3x3 grid),
the grid gives every sticker of that face, including ones the model missed; those become
labels.  Only faces that fit well are used, and when training, parts of the cube that weren't
labelled aren't counted as "no sticker" (see train.py), so a missed sticker isn't taught as
background.

    python -m cubecam.tracking.pseudo "D:/video1.mp4" "D:/video2.mp4"

Writes backend/data/pseudo/labels.npz (crops are kept on this computer only).
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from . import detect
from .faces3d import assemble

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "pseudo")
SIZE = detect.SIZE


def _grid_fit(fs):
    """Fit the face's 9 slots as a (projective-ish) grid from the seen ones: returns 9 x 2
    positions and the worst fitting error in sticker steps, or None."""
    rows = [(k % 3, k // 3, fs.xy[k]) for k in range(9) if fs.seen[k]]
    if len(rows) < 5:
        return None
    A = np.array([[1, c, r, c * r, c * c, r * r][: 4 if len(rows) < 7 else 6] for c, r, _ in rows], float)
    Y = np.array([p for *_, p in rows])
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    err = np.abs(A @ coef - Y).max() / max(fs.pitch, 1e-6)
    full = np.array([[1, c, r, c * r, c * c, r * r][: A.shape[1]] for r in range(3) for c in range(3)], float) @ coef
    return full, err


def frame_labels(frame: np.ndarray, hint=None):
    """(crop SIZE x SIZE, sticker positions in crop, face directions, care-region box) or None."""
    xy, n, s, hint2 = detect.find_stickers(frame, hint)
    if hint2 is None or len(xy) < 5:
        return None, hint2
    faces, _ = assemble(xy, n, s, size=frame.shape[1::-1])
    pos, nrm = [], []
    for name, fs in faces.items():
        fit = _grid_fit(fs)
        if fit is None or fit[1] > 0.25:
            continue
        full, _ = fit
        # the face's direction: average of the model's directions at its stickers
        idx = [int(np.argmin(np.hypot(xy[:, 0] - fs.xy[k, 0], xy[:, 1] - fs.xy[k, 1]))) for k in range(9) if fs.seen[k]]
        fn = n[idx].mean(axis=0)
        fn /= np.linalg.norm(fn)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        H, W = frame.shape[:2]
        for k in range(9):
            if not fs.seen[k]:
                # a slot the model missed: skip it if a finger covers it (skin-coloured)
                x, y = int(np.clip(full[k][0], 0, W - 1)), int(np.clip(full[k][1], 0, H - 1))
                r = max(1, int(0.2 * fs.pitch))
                patch = hsv[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1].reshape(-1, 3)
                h_, s_, v_ = np.median(patch, axis=0)
                if (h_ <= 20 or h_ >= 170) and 30 <= s_ <= 175 and v_ > 70:
                    continue
            pos.append(full[k])
            nrm.append(fn)
    if not pos:
        return None, hint2
    cx, cy, side = hint2
    crop, x0, y0, sc = detect._square(frame, cx, cy, side)
    P = (np.array(pos) - [x0, y0]) * sc
    inside = (P[:, 0] >= 0) & (P[:, 0] < SIZE) & (P[:, 1] >= 0) & (P[:, 1] < SIZE)
    if inside.sum() < 5:
        return None, hint2
    allp = (xy - [x0, y0]) * sc
    lo = np.minimum(allp.min(axis=0), P.min(axis=0))
    hi = np.maximum(allp.max(axis=0), P.max(axis=0))
    pad = 0.25 * (hi - lo).max()
    box = np.array([lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad])  # the cube's area: unlabelled parts ignored
    return (crop, P[inside], np.array(nrm)[inside], box), hint2


def main(paths: list[str]) -> None:
    os.makedirs(OUT, exist_ok=True)
    crops, pts, nrms, boxes = [], [], [], []
    for path in paths:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, int(round(fps / 12)))
        i = 0
        hint = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                lab, hint = frame_labels(frame, hint)
                if lab:
                    c, p, nn, b = lab
                    crops.append(c)
                    pts.append(p)
                    nrms.append(nn)
                    boxes.append(b)
            i += 1
        print(f"{path}: {len(crops)} labelled frames so far", flush=True)
    np.savez_compressed(
        os.path.join(OUT, "labels.npz"),
        crops=np.array(crops),
        pts=np.array(pts, dtype=object),
        nrms=np.array(nrms, dtype=object),
        boxes=np.array(boxes),
    )
    print("saved", len(crops), "frames")


if __name__ == "__main__":
    main(sys.argv[1:])

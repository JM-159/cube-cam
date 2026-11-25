"""Read the cube's visible faces from one video frame with the sticker model.

Two passes: the whole frame (shrunk) to find roughly where the cube is, then a close-up of
that area for exact sticker positions.  Stickers are grouped into faces (faces3d) and each
sticker's colour is read from the full-size frame.
"""

from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np

from .faces3d import assemble

SIZE = 256
STRIDE = 4
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "models", "stickers.pt"))


def available() -> bool:
    """True when a trained model is there, loads, and has been switched on for videos
    (CUBECAM_TRACKER=model) - the classic reader stays the default until the model is
    shown to do better on real recordings."""
    if os.environ.get("CUBECAM_TRACKER", "classic") != "model" or not os.path.exists(MODEL_PATH):
        return False
    try:
        _model()
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _model():
    import torch

    from .model import StickerNet

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = StickerNet()
    m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu")["model"])
    return m.to(dev).eval(), dev


def _run(img: np.ndarray, thr: float = 0.35):
    """img: SIZE x SIZE BGR.  Returns (xy N x 2, normals N x 3, scores N) in img pixels."""
    import torch
    from torch.nn import functional as F

    from .model import to_input

    m, dev = _model()
    with torch.no_grad():
        out = m(to_input(img[None]).to(dev)).float()[0]
    hm = torch.sigmoid(out[0])
    mx = F.max_pool2d(hm[None, None], 3, 1, 1)[0, 0]
    ys, xs = torch.nonzero((hm == mx) & (hm > thr), as_tuple=True)
    nrm = F.normalize(out[1:4], dim=0)
    # sub-cell refinement: weighted average of the 3x3 neighbourhood
    xy = []
    H, W = hm.shape
    for y, x in zip(ys.tolist(), xs.tolist()):
        y0, y1, x0, x1 = max(0, y - 1), min(H, y + 2), max(0, x - 1), min(W, x + 2)
        w = hm[y0:y1, x0:x1]
        gy, gx = torch.meshgrid(torch.arange(y0, y1, device=w.device), torch.arange(x0, x1, device=w.device), indexing="ij")
        s = w.sum()
        xy.append((((gx * w).sum() / s).item() + 0.5) * STRIDE)
        xy.append((((gy * w).sum() / s).item() + 0.5) * STRIDE)
    xy = np.array(xy).reshape(-1, 2)
    n = nrm[:, ys, xs].T.cpu().numpy() if len(ys) else np.zeros((0, 3))
    sc = hm[ys, xs].cpu().numpy() if len(ys) else np.zeros(0)
    return xy, n, sc


def _square(frame: np.ndarray, cx: float, cy: float, side: float) -> tuple[np.ndarray, float, float, float]:
    """A side x side square around (cx, cy), padded where it leaves the frame, resized to SIZE."""
    h, w = frame.shape[:2]
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    pad = max(0, -x0, -y0, x0 + s - w, y0 + s - h)
    src = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)) if pad else frame
    crop = src[y0 + pad : y0 + pad + s, x0 + pad : x0 + pad + s]
    scale = SIZE / s
    return cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR), x0, y0, scale


def _locate(frame: np.ndarray, long_side: int = 640):
    """Find the cube in the whole frame: run the model on the frame at a size where a small
    cube is still visible, group the hits by position, and keep the group with the most,
    surest and most colourful hits (vent grilles and keyboards are grey).  -> (cx, cy, side)."""
    h, w = frame.shape[:2]
    s = long_side / max(h, w)
    W, H = int(round(w * s / 32)) * 32, int(round(h * s / 32)) * 32
    img = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
    xy, n, sc = _run(img, thr=0.3)
    if len(xy) < 3:
        return None
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    nn = np.sort(d + np.eye(len(xy)) * 1e9, axis=1)[:, 0]
    link = 2.5 * float(np.median(nn))
    group = -np.ones(len(xy), int)
    g = 0
    for i in range(len(xy)):
        if group[i] >= 0:
            continue
        stack = [i]
        group[i] = g
        while stack:
            j = stack.pop()
            for k in np.nonzero((d[j] < link) & (group < 0))[0]:
                group[k] = g
                stack.append(k)
        g += 1
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    best = None
    for k in range(g):
        sel = group == k
        if sel.sum() < 3:
            continue
        pts = xy[sel]
        sat = np.mean([hsv[min(H - 1, int(y)), min(W - 1, int(x)), 1] for x, y in pts]) / 255
        score = sel.sum() * float(sc[sel].mean()) * (0.3 + sat)
        if best is None or score > best[0]:
            best = (score, pts)
    if best is None:
        return None
    pts = best[1] / s
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(hi - lo) * 1.9 + 24)


def find_stickers(frame: np.ndarray, hint: tuple[float, float, float] | None = None):
    """Sticker middles (frame pixels), face directions and scores.  ``hint``: (cx, cy, side) of
    the cube in the last frame, to skip the whole-frame pass.  Also returns the new hint."""
    h, w = frame.shape[:2]
    if hint is None:
        hint = _locate(frame)
        if hint is None:
            return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0), None
    cx, cy, side = hint
    side = max(48.0, min(side, 1.5 * max(h, w)))
    img, x0, y0, sc = _square(frame, cx, cy, side)
    xy, n, s = _run(img)
    if len(xy) < 3:
        return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0), None
    xy = xy / sc + [x0, y0]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    new_hint = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(hi - lo) * 1.9 + 24)
    return xy, n, s, new_hint


def _skin(rgb: tuple[int, int, int]) -> bool:
    """A finger rather than a sticker: reddish-brown and only moderately saturated (red and
    orange stickers are vivid)."""
    hsv = cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    return (h <= 22 or h >= 170) and 35 <= s <= 165 and v >= 60


def read_faces(frame: np.ndarray, hint=None, with_rotation: bool = False):
    """Returns ({face: (9 colours '#rrggbb', 9 seen flags)}, new hint), plus the cube's
    rotation (3 x 3, held cube -> camera) when ``with_rotation``."""
    from ..vision.faces import _hex, _sample

    xy, n, s, hint = find_stickers(frame, hint)
    if len(xy) < 3:
        return ({}, None, None, 0) if with_rotation else ({}, None)
    h, w = frame.shape[:2]
    faces, rot = assemble(xy, n, s, size=(w, h))
    out = {}
    for name, fs in faces.items():
        cols, seen = [], []
        for k in range(9):
            if fs.seen[k]:
                rgb, glare = _sample(frame, float(fs.xy[k, 0]), float(fs.xy[k, 1]), max(1.0, 0.22 * fs.pitch))
                cols.append(_hex(rgb))
                seen.append(glare < 0.3 and not _skin(rgb))
            else:
                cols.append("#808080")
                seen.append(False)
        out[name] = (cols, seen)
    if with_rotation:
        # Stickers pointing between the cube's six face directions belong to a layer caught
        # part-way through a turn: count them, so such frames can be skipped.
        odd = 0
        if rot is not None and len(n):
            from .faces3d import CANON

            axes = np.array([rot @ v for v in CANON.values()])
            nn = n / np.linalg.norm(n, axis=1, keepdims=True)
            odd = int((np.max(nn @ axes.T, axis=1) < np.cos(np.radians(25))).sum())
        return out, hint, rot, odd
    return out, hint

"""Read the cube's visible faces from one video frame with the sticker model.

Two passes: the whole frame (shrunk) to find roughly where the cube is, then a close-up of
that area for exact sticker positions.  Stickers are grouped into faces (faces_grid) and each
sticker's colour is read from the full-size frame.
"""

from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np

from .faces_grid import assemble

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
        hm_t = torch.sigmoid(out[0])
        mx = F.max_pool2d(hm_t[None, None], 3, 1, 1)[0, 0]
        peak = ((hm_t == mx) & (hm_t > thr)).cpu().numpy()
        nrm = F.normalize(out[1:4], dim=0).cpu().numpy()
        hm = hm_t.cpu().numpy()
    ys, xs = np.nonzero(peak)
    if len(ys) == 0:
        return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0)
    # sub-cell refinement: weighted average of the 3x3 neighbourhood (cells outside the map
    # don't count).  Done on the CPU in one go: per-peak GPU steps took half the frame's time.
    H, W = hm.shape
    pad = np.pad(hm, 1)
    xy = np.zeros((len(ys), 2))
    for k, (y, x) in enumerate(zip(ys, xs)):
        w = pad[y:y + 3, x:x + 3].copy()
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
        xy[k] = (((gx * w).sum() / s + 0.5) * STRIDE, ((gy * w).sum() / s + 0.5) * STRIDE)
    return xy, nrm[:, ys, xs].T, hm[ys, xs]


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


STILL_AREA = 0.3   # a search area whose motion (motion map, 0-1) stays below this is not the cube
STILL_GROUP = 0.4  # ...and a group of detections whose average motion stays below this
# (sample 9: groups on a colourful box 0.21 median, 0.31 at the 90th percentile; on the cube 0.78, 0.56 at the 10th)


def motion_at(motion: np.ndarray | None, frame_size: tuple[int, int], x: float, y: float) -> float:
    """The motion map's value (0 = never changes, 1 = changes most) at frame pixel (x, y).  1
    without a map.  ``frame_size``: (width, height) of the frame the map covers."""
    if motion is None:
        return 1.0
    mh, mw = motion.shape
    w, h = frame_size
    return float(motion[int(np.clip(y * mh / h, 0, mh - 1)), int(np.clip(x * mw / w, 0, mw - 1))])


def _groups(xy: np.ndarray) -> np.ndarray:
    """Group points that lie close together (within 2.5 typical sticker gaps): a group per thing."""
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
    return group


def _moving(xy: np.ndarray, motion: np.ndarray | None, size: tuple[int, int]) -> np.ndarray:
    """Which points to keep: all of them, except groups that on average sit where nothing moves
    (a colourful box on the desk).  A group is judged as a whole, so stickers at the cube's edge,
    where the map is weaker, stay with their cube."""
    keep = np.ones(len(xy), bool)
    if motion is None or len(xy) < 2:
        return keep if motion is None or not len(xy) else np.array([motion_at(motion, size, *xy[0]) >= STILL_GROUP])
    group = _groups(xy)
    for k in range(group.max() + 1):
        sel = group == k
        if np.mean([motion_at(motion, size, x, y) for x, y in xy[sel]]) < STILL_GROUP:
            keep[sel] = False
    return keep


def _locate(frame: np.ndarray, long_side: int = 640, motion: np.ndarray | None = None):
    """Find the cube in the whole frame: run the model on the frame at a size where a small
    cube is still visible, group the hits by position, and keep the group with the most,
    surest and most colourful hits (vent grilles and keyboards are grey).  With a motion map
    (where the picture changes during the solve), groups where nothing moves count for little:
    a colourful box on the desk never moves, the cube in the hands always does.  -> (cx, cy, side)."""
    h, w = frame.shape[:2]
    s = long_side / max(h, w)
    W, H = int(round(w * s / 32)) * 32, int(round(h * s / 32)) * 32
    img = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
    xy, n, sc = _run(img, thr=0.3)
    if len(xy):  # groups of hits where nothing ever moves are not the cube
        keep = _moving(xy, motion, (W, H))
        xy, n, sc = xy[keep], n[keep], sc[keep]
    if len(xy) < 3:
        return None
    group = _groups(xy)
    g = group.max() + 1
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    best = None
    for k in range(g):
        sel = group == k
        if sel.sum() < 3:
            continue
        pts = xy[sel]
        sat = np.mean([hsv[min(H - 1, int(y)), min(W - 1, int(x)), 1] for x, y in pts]) / 255
        score = sel.sum() * float(sc[sel].mean()) * (0.3 + sat)
        if motion is not None:
            score *= 0.05 + float(np.mean([motion_at(motion, (W, H), x, y) for x, y in pts]))
        if best is None or score > best[0]:
            best = (score, pts)
    if best is None:
        return None
    pts = best[1] / s
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(hi - lo) * 1.9 + 24)


def find_stickers(frame: np.ndarray, hint: tuple[float, float, float] | None = None, motion: np.ndarray | None = None):
    """Sticker middles (frame pixels), face directions and scores.  ``hint``: (cx, cy, side) of
    the cube in the last frame, to skip the whole-frame pass.  ``motion``: where the picture
    changes during the solve (video.motion_map); a search area that never moves is dropped and
    the cube looked for again.  Also returns the new hint."""
    h, w = frame.shape[:2]
    if hint is not None and motion_at(motion, (w, h), hint[0], hint[1]) < STILL_AREA:
        hint = None
    if hint is None:
        hint = _locate(frame, motion=motion)
        if hint is None:
            return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0), None
    cx, cy, side = hint
    side = max(48.0, min(side, 1.5 * max(h, w)))
    img, x0, y0, sc = _square(frame, cx, cy, side)
    xy, n, s = _run(img)
    xy = xy / sc + [x0, y0]
    if motion is not None and len(xy):  # a group of "stickers" where nothing moves (a box on the desk)
        keep = _moving(xy, motion, (w, h))
        xy, n, s = xy[keep], n[keep], s[keep]
    if len(xy) < 3:
        return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0), None
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    new_hint = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(hi - lo) * 1.9 + 24)
    return xy, n, s, new_hint


def _skin(rgb: tuple[int, int, int]) -> bool:
    """A finger rather than a sticker: reddish-brown and only moderately saturated (red and
    orange stickers are vivid)."""
    hsv = cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    return (h <= 22 or h >= 170) and 35 <= s <= 165 and v >= 60


def read_faces(frame: np.ndarray, hint=None, with_rotation: bool = False, motion: np.ndarray | None = None):
    """Returns ({face: (9 colours '#rrggbb', 9 seen flags)}, new hint), plus the cube's
    rotation (3 x 3, held cube -> camera) when ``with_rotation``.  ``motion``: see find_stickers."""
    from ..vision.faces import _hex, _sample

    xy, n, s, hint = find_stickers(frame, hint, motion) if motion is not None else find_stickers(frame, hint)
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

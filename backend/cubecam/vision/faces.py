"""Find the 3x3 sticker grid of one cube face in a picture and read its nine colours.

Two kinds of picture come in:

* ``guide=True``: the square the camera guide showed, so the face should roughly fill it.
  If no sticker grid is found the colours are read at the guide squares instead.
* ``guide=False``: any photo; the face can be anywhere but must be found.

Stickers are found as small square-ish regions (from edges and from the bright / colourful
parts against dark plastic), then a 3x3 grid is fitted through the ones that line up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

MAX_SIDE = 640


@dataclass
class FaceRead:
    colors: list[str]                 # 9 x "#rrggbb", row by row as the camera sees the face
    cells: list[list[list[float]]]    # 9 x 4 corner points (x, y) in the processed picture
    width: int
    height: int
    grid_found: bool
    warnings: list[str] = field(default_factory=list)
    seen: list[bool] = field(default_factory=lambda: [True] * 9)  # a sticker shape was found there


@dataclass
class _Cand:
    x: float
    y: float
    side: float
    angle: float  # degrees in [-45, 45)
    fill: float


# ---------------------------------------------------------------------------------------
# candidates


def _shape(contour, m: float) -> _Cand | None:
    area = cv2.contourArea(contour)
    if area < (0.035 * m) ** 2 or area > (0.36 * m) ** 2:
        return None
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(contour)
    if rw < 2 or rh < 2:
        return None
    if max(rw, rh) / min(rw, rh) > 1.35:
        return None
    fill = area / (rw * rh)
    if fill < 0.72:
        return None
    hull = cv2.convexHull(contour)
    if area / max(cv2.contourArea(hull), 1) < 0.88:
        return None
    a = ((ang + 45) % 90) - 45
    return _Cand(cx, cy, math.sqrt(rw * rh), a, fill)


def _candidates(img: np.ndarray) -> list[_Cand]:
    h, w = img.shape[:2]
    m = min(h, w)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    k3 = np.ones((3, 3), np.uint8)

    masks: list[np.ndarray] = []
    # (a) regions enclosed by edges
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    for lo, hi in ((20, 60), (40, 110)):
        edges = cv2.dilate(cv2.Canny(blur, lo, hi), k3, iterations=1)
        masks.append(255 - edges)
    # (b) stickers are brighter or more colourful than the black plastic around them
    s, v = hsv[..., 1].astype(np.int32), hsv[..., 2].astype(np.int32)
    score = np.clip(np.maximum(v, s * 0.5 + v * 0.5), 0, 255).astype(np.uint8)
    _, th = cv2.threshold(cv2.GaussianBlur(score, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(cv2.erode(th, k3, iterations=2))

    out: list[_Cand] = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            cand = _shape(c, m)
            if cand:
                out.append(cand)

    out.sort(key=lambda c: -c.fill)
    kept: list[_Cand] = []
    for c in out:
        if all(math.hypot(c.x - k.x, c.y - k.y) > 0.45 * min(c.side, k.side) for k in kept):
            kept.append(c)
    return kept


# ---------------------------------------------------------------------------------------
# grid


def _rot(x: float, y: float, cx: float, cy: float, deg: float) -> tuple[float, float]:
    t = math.radians(deg)
    dx, dy = x - cx, y - cy
    return cx + dx * math.cos(t) - dy * math.sin(t), cy + dx * math.sin(t) + dy * math.cos(t)


def _fit_grid(cands: list[_Cand], w: int, h: int, prefer: tuple[float, float]):
    """Returns (centres 3x3 as list of (x, y), pitch, angle) or None."""
    if len(cands) < 4:
        return None
    side = float(np.median([c.side for c in cands]))
    keep = [c for c in cands if 0.7 * side <= c.side <= 1.4 * side]
    if len(keep) < 4:
        return None
    theta = float(np.median([c.angle for c in keep]))
    cx, cy = w / 2, h / 2
    pts = [_rot(c.x, c.y, cx, cy, -theta) for c in keep]

    # pitch from nearest neighbours
    nn = []
    for i, (x, y) in enumerate(pts):
        d = [math.hypot(x - a, y - b) for j, (a, b) in enumerate(pts) if j != i]
        if d:
            nn.append(min(d))
    near = [d for d in nn if 0.95 * side <= d <= 1.7 * side]
    pitch = float(np.median(near)) if near else 1.12 * side

    best = None
    for ax, ay in pts:
        idx: dict[tuple[int, int], tuple[float, float]] = {}
        for x, y in pts:
            dx, dy = (x - ax) / pitch, (y - ay) / pitch
            kx, ky = round(dx), round(dy)
            if abs(dx - kx) < 0.22 and abs(dy - ky) < 0.22 and abs(kx) <= 2 and abs(ky) <= 2:
                idx.setdefault((kx, ky), (x, y))
        for ox in range(-2, 1):
            for oy in range(-2, 1):
                inside = {(k[0] - ox, k[1] - oy): p for k, p in idx.items() if ox <= k[0] <= ox + 2 and oy <= k[1] <= oy + 2}
                if len(inside) < 4:
                    continue
                cols = [k[0] for k in inside]
                rows = [k[1] for k in inside]
                xs = [p[0] for p in inside.values()]
                ys = [p[1] for p in inside.values()]
                if len(set(cols)) >= 2:
                    px, x0 = np.polyfit(cols, xs, 1)
                else:
                    px, x0 = pitch, float(np.mean(xs)) - cols[0] * pitch
                if len(set(rows)) >= 2:
                    py, y0 = np.polyfit(rows, ys, 1)
                else:
                    py, y0 = pitch, float(np.mean(ys)) - rows[0] * pitch
                if not (0.8 < px / pitch < 1.25 and 0.8 < py / pitch < 1.25):
                    continue
                gx, gy = x0 + px, y0 + py  # grid centre (rotated frame)
                gx, gy = _rot(gx, gy, cx, cy, theta)
                off = math.hypot(gx - prefer[0], gy - prefer[1])
                key = (len(inside), -off)
                if best is None or key > best[0]:
                    best = (key, x0, y0, px, py, [r * 3 + c for c, r in inside])
    if best is None:
        return None
    _, x0, y0, px, py, seen = best
    centres = [_rot(x0 + c * px, y0 + r * py, cx, cy, theta) for r in range(3) for c in range(3)]
    p = float((px + py) / 2)
    # every sticker's middle must be inside the picture
    for x, y in centres:
        if not (0.2 * p < x < w - 0.2 * p and 0.2 * p < y < h - 0.2 * p):
            return None
    return centres, p, theta, [i in seen for i in range(9)]


def _guide_grid(w: int, h: int):
    m = min(w, h)
    margin = 0.06 * m
    p = (m - 2 * margin) / 3
    x0 = (w - m) / 2 + margin + p / 2
    y0 = (h - m) / 2 + margin + p / 2
    return [(x0 + c * p, y0 + r * p) for r in range(3) for c in range(3)], p, 0.0, [True] * 9


# ---------------------------------------------------------------------------------------
# reading


def _sample(img: np.ndarray, x: float, y: float, half: float) -> tuple[tuple[int, int, int], float]:
    h, w = img.shape[:2]
    x0, x1 = int(max(0, x - half)), int(min(w, x + half + 1))
    y0, y1 = int(max(0, y - half)), int(min(h, y + half + 1))
    patch = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    if len(patch) == 0:
        return (0, 0, 0), 0.0
    bright = patch.max(axis=1)
    sat = bright - patch.min(axis=1)
    glare = float(np.mean((bright > 245) & (sat < 30)))
    lo, hi = np.percentile(bright, [10, 85])
    keep = patch[(bright >= lo) & (bright <= hi)]
    if len(keep) < 4:
        keep = patch
    b, g, r = np.median(keep, axis=0)
    return (int(round(r)), int(round(g)), int(round(b))), glare


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb


def prepare(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def read_face(img: np.ndarray, guide: bool = True, prefer: tuple[float, float] | None = None) -> FaceRead | None:
    """Read one face.  Returns None when ``guide`` is False and no face is found.
    ``prefer``: where the face was last seen (as a fraction of width and height), used to
    place the grid when only part of it is visible."""
    img = prepare(img)
    h, w = img.shape[:2]
    warnings: list[str] = []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) < 45:
        warnings.append("The picture is very dark. Turn on a light or face a window.")
    elif cv2.Laplacian(gray, cv2.CV_64F).var() < 12:
        warnings.append("The picture looks blurry. Hold the cube still while you capture.")

    grid = _fit_grid(_candidates(img), w, h, (prefer[0] * w, prefer[1] * h) if prefer else (w / 2, h / 2))
    found = grid is not None
    if not found:
        if not guide:
            return None
        grid = _guide_grid(w, h)
        warnings.append(
            "Cube Cam couldn't see the sticker edges, so it read the colours at the guide squares. "
            "Keep the face inside the guide."
        )
    centres, pitch, theta, seen = grid

    colors: list[str] = []
    cells: list[list[list[float]]] = []
    glare_cells = 0
    for x, y in centres:
        rgb, glare = _sample(img, x, y, 0.24 * pitch)
        colors.append(_hex(rgb))
        glare_cells += glare > 0.3
        half = 0.45 * pitch
        cells.append(
            [[round(a, 1) for a in _rot(x + dx, y + dy, x, y, theta)] for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half))]
        )
    if glare_cells:
        warnings.append("Light is reflecting off some stickers. Tilt the cube a little away from the light.")
    return FaceRead(colors, cells, w, h, found, warnings, seen)


# ---------------------------------------------------------------------------------------
# the top face, seen at a slant above the front face (video)


def _top_candidates(img: np.ndarray) -> list[tuple[float, float, float]]:
    """Sticker-like blobs of any flatness: (x, y, area)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    k3 = np.ones((3, 3), np.uint8)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    masks = [255 - cv2.dilate(cv2.Canny(blur, lo, hi), k3) for lo, hi in ((20, 60), (40, 110))]
    sat, v = hsv[..., 1].astype(np.int32), hsv[..., 2].astype(np.int32)
    score = np.clip(np.maximum(v, sat * 0.5 + v * 0.5), 0, 255).astype(np.uint8)
    _, th = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(cv2.erode(th, k3))
    out = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < 30:
                continue
            (x, y), (rw, rh), _ = cv2.minAreaRect(c)
            if rw < 2 or rh < 2 or area / (rw * rh) < 0.7:
                continue
            if area / max(cv2.contourArea(cv2.convexHull(c)), 1) < 0.88:
                continue
            out.append((x, y, area))
    return out


def read_top(img: np.ndarray, front_cells: list[list[list[float]]]) -> tuple[list[str], list[bool]] | None:
    """Read the top face from ``img`` (already ``prepare``d), given the front face's cells.

    The top face shares the front's top edge and runs away from the camera, so it shows up as
    three rows of flat stickers above the front face.  Its stickers are found directly; their
    heights above the shared edge give the row spacing and their sideways drift the slant.
    Returns the nine colours in U-face order (back row first) and which cells were seen."""
    h, w = img.shape[:2]
    C = np.array([[np.mean(c, axis=0) for c in front_cells[r * 3 : r * 3 + 3]] for r in range(3)])  # 3x3x2
    u = np.mean(C[:, 1:] - C[:, :-1], axis=(0, 1))
    v = np.mean(C[1:, :] - C[:-1, :], axis=(0, 1))
    pu, pv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if pu < 6 or pv < 6:
        return None
    uh, vh = u / pu, v / pv
    edge = C[0] - 0.5 * v  # midpoints of the shared edge above each front column
    cands = []
    for x, y, area in _top_candidates(img):
        p = np.array([x, y])
        up = float(np.dot(edge[1] - p, vh))  # height above the edge
        side = float(np.dot(p - edge[1], uh))  # sideways from the middle column
        if 0.08 * pv < up < 3.2 * pv and abs(side) < 2.2 * pu and 0.04 * pu * pu < area < 1.0 * pu * pu:
            cands.append((up, side, p))
    if len(cands) < 3:
        return None
    # rows: three clusters of heights above the shared edge
    ups = np.array([c[0] for c in cands])
    m = np.quantile(ups, [0.15, 0.5, 0.85])
    for _ in range(10):
        lab = np.argmin(np.abs(ups[:, None] - m[None, :]), axis=1)
        m = np.array([ups[lab == i].mean() if (lab == i).any() else m[i] for i in range(3)])
    m.sort()
    d = float((m[2] - m[0]) / 2)
    if not (0.1 * pv < d < 0.95 * pv) or not (0.55 < (m[1] - m[0]) / max(m[2] - m[1], 1e-6) < 1.8):
        return None
    r0 = float(m[0])  # height of the near row's middle above the estimated edge
    ks = [int(np.argmin(np.abs(c[0] - m))) for c in cands]
    # slant: sideways drift per row, from each sticker's offset to its nearest column
    drift = []
    for (up, side, _), k in zip(cands, ks):
        if k == 0:
            continue
        col = round(side / pu)
        if abs(col) <= 1:
            drift.append((side - col * pu) / k)
    near = [c[1] - round(c[1] / pu) * pu for c, k in zip(cands, ks) if k == 0 and abs(round(c[1] / pu)) <= 1]
    off0 = float(np.median(near)) if near else 0.0
    a = float(np.median(drift)) if drift else 0.0
    if abs(a) > 0.6 * pu:
        return None
    # perspective: farther rows look narrower
    shrink = []
    for (up, side, _), k in zip(cands, ks):
        col = round(side / pu)
        if k >= 1 and abs(col) == 1:
            ratio = (side - off0 - k * a) / (col * pu)
            shrink.append((1 - ratio) / k)
    g = float(np.clip(np.median(shrink), 0.0, 0.25)) if shrink else 0.0
    colors: list[str] = []
    seen: list[bool] = []
    hits = {(k, round(c[1] / pu)) for c, k in zip(cands, ks)}
    for row in (2, 1, 0):  # U face order: back row (farthest) first
        for col in range(3):
            x, y = edge[1] + ((col - 1) * pu * (1 - g * row) + off0 + row * a) * uh - (r0 + row * d) * vh
            if not (0 <= x < w and 0 <= y < h):
                return None
            rgb, glare = _sample(img, float(x), float(y), 0.18 * min(pu, d))
            colors.append(_hex(rgb))
            seen.append((row, col - 1) in hits and glare < 0.3)
    return colors, seen

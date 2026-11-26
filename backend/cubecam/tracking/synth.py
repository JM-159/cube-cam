"""Labelled practice pictures for the sticker model.

Each picture shows a cube at a random angle, size and place, sometimes with a layer part-way
through a turn, on a random background, with finger-like hands, uneven light, shine, blur and
video compression.  The label lists every sticker that can be seen: where its middle is in the
picture, how big it looks, and which way its face points (in camera coordinates: x right,
y down, z away from the camera).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..cube.model import GEOMETRY, SOLVED_COLORS, Cube
from ..cube.rotations import FACE_MOVES
from ..vision.render3d import move_motion

_POS = np.array([g[0] for g in GEOMETRY], float)
_NRM = np.array([g[1] for g in GEOMETRY], float)


def _tangents(n):
    a = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.5 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


_TAN = np.array([_tangents(n) for n in _NRM])  # 54 x 2 x 3
_CORNERS = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)

# sticker colours (RGB) around which each picture's palette is drawn
BASE = {
    "W": (235, 238, 232),
    "Y": (245, 215, 20),
    "G": (10, 165, 80),
    "B": (15, 75, 185),
    "R": (195, 20, 40),
    "O": (250, 110, 15),
}


# stickerless cubes: brighter, more vivid plastic
BRIGHT = {
    "W": (245, 246, 240),
    "Y": (250, 236, 45),
    "G": (70, 225, 95),
    "B": (35, 125, 245),
    "R": (245, 45, 70),
    "O": (255, 140, 30),
}
STICKERLESS_SHARE = 0.4


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _axis_rot(axis: int, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass
class Label:
    xy: np.ndarray      # N x 2 sticker middles (pixels)
    normal: np.ndarray  # N x 3 face directions, camera coordinates
    radius: np.ndarray  # N, half the sticker's apparent size (pixels)
    color: str          # N letters
    index: np.ndarray   # N facelet numbers (0-53) in the cube's own frame
    turning: bool = False  # a layer is part-way through a turn


_BG_DIR = __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..", "data", "backgrounds")
_BG: list[np.ndarray] | None = None


def _real_background(rng: np.random.Generator, size: int) -> np.ndarray | None:
    """A random piece of a real room picture (data/backgrounds/*.jpg), if there are any."""
    global _BG
    if _BG is None:
        import glob

        _BG = [im for im in (cv2.imread(f) for f in glob.glob(_BG_DIR + "/*.jpg")) if im is not None]
    if not _BG:
        return None
    im = _BG[int(rng.integers(0, len(_BG)))]
    h, w = im.shape[:2]
    s = int(rng.uniform(0.3, 1.0) * min(h, w))
    y, x = int(rng.integers(0, h - s + 1)), int(rng.integers(0, w - s + 1))
    crop = cv2.resize(im[y : y + s, x : x + s], (size, size)).astype(np.float32)
    return crop[:, ::-1].copy() if rng.random() < 0.5 else crop


def _background(rng: np.random.Generator, size: int) -> np.ndarray:
    if rng.random() < 0.4:
        real = _real_background(rng, size)
        if real is not None:
            return real
    h = w = size
    kind = rng.integers(0, 3)
    base = rng.uniform(20, 235, 3)
    img = np.full((h, w, 3), base, np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / size
    g = rng.uniform(-0.6, 0.6, 2)
    img *= (1 + g[0] * (xx - 0.5) + g[1] * (yy - 0.5))[..., None]
    if kind >= 1:  # clutter
        for _ in range(int(rng.integers(3, 14))):
            col = rng.uniform(0, 255, 3).tolist()
            p = rng.integers(-size // 4, size + size // 4, 2)
            if rng.random() < 0.5:
                q = p + rng.integers(-size // 2, size // 2, 2)
                cv2.rectangle(img, tuple(int(v) for v in p), tuple(int(v) for v in q), col, -1)
            else:
                cv2.circle(img, tuple(int(v) for v in p), int(rng.integers(5, size // 3)), col, -1)
        for _ in range(int(rng.integers(0, 6))):
            p, q = rng.integers(0, size, 2), rng.integers(0, size, 2)
            cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), rng.uniform(0, 255, 3).tolist(), int(rng.integers(1, 6)))
    if kind == 2:  # texture
        noise = cv2.resize(rng.uniform(-40, 40, (size // 16, size // 16, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        img += noise
    # things in real rooms that look a bit like stickers but aren't
    if rng.random() < 0.5:  # vents, grilles, keyboards: grids of small squares
        for _ in range(int(rng.integers(1, 3))):
            cell = rng.uniform(4, 18)
            nx, ny = int(rng.integers(3, 9)), int(rng.integers(2, 7))
            x0, y0 = rng.uniform(-20, size - 20, 2)
            dark = rng.random() < 0.5
            bg = rng.uniform(150, 250) if dark else rng.uniform(10, 60)
            fg = rng.uniform(10, 70, 3) if dark else rng.uniform(120, 250, 3)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + nx * cell), int(y0 + ny * cell)), (bg, bg, bg), -1)
            for i in range(nx):
                for j in range(ny):
                    a = (int(x0 + i * cell + cell * 0.15), int(y0 + j * cell + cell * 0.15))
                    b = (int(x0 + (i + 1) * cell - cell * 0.15), int(y0 + (j + 1) * cell - cell * 0.15))
                    cv2.rectangle(img, a, b, fg.tolist(), -1)
    if rng.random() < 0.35:  # a bright window, washed out
        x0 = rng.uniform(-size / 2, size)
        cv2.rectangle(img, (int(x0), int(rng.uniform(-size, 0))), (int(x0 + rng.uniform(size / 4, size)), int(rng.uniform(size / 2, size * 1.5))), (250, 250, 250), -1)
        for k in range(int(rng.integers(0, 6))):  # curtain folds
            xx0 = int(x0 + rng.uniform(0, size / 2))
            cv2.line(img, (xx0, 0), (xx0 + int(rng.uniform(-20, 20)), size), (rng.uniform(170, 230),) * 3, int(rng.integers(2, 10)))
    if rng.random() < 0.4:  # a person behind: a big skin-coloured area
        skin = np.array([rng.uniform(70, 150), rng.uniform(100, 175), rng.uniform(150, 235)])
        c = (int(rng.uniform(0, size)), int(rng.uniform(size * 0.4, size * 1.3)))
        cv2.ellipse(img, c, (int(rng.uniform(size / 3, size)), int(rng.uniform(size / 3, size))), 0, 0, 360, skin.tolist(), -1)
        cv2.circle(img, (c[0] + int(rng.uniform(-30, 30)), c[1] - int(rng.uniform(size * 0.5, size))), int(rng.uniform(size / 8, size / 4)), (skin * 0.9).tolist(), -1)
    return img


def _hands(rng, img, ids, centre, scale):
    """Finger-like shapes over the cube's edges; marks covered pixels in ``ids`` as -1."""
    n = int(rng.choice([0, 1, 2, 2, 2, 2]))
    skin = np.array([rng.uniform(70, 150), rng.uniform(100, 175), rng.uniform(150, 235)])  # BGR
    mask = np.zeros(ids.shape, np.uint8)
    for _ in range(n):
        ang = rng.uniform(0, 2 * math.pi)
        palm = centre + np.array([math.cos(ang), math.sin(ang)]) * scale * rng.uniform(0.7, 1.4)
        cv2.ellipse(mask, tuple(int(v) for v in palm), (int(scale * 0.6), int(scale * 0.9)), math.degrees(ang) + 90, 0, 360, 255, -1)
        for _ in range(int(rng.integers(1, 5))):
            a2 = ang + math.pi + rng.uniform(-0.9, 0.9)
            length = scale * rng.uniform(0.5, 1.3)
            tip = palm + np.array([math.cos(a2), math.sin(a2)]) * length
            cv2.line(mask, tuple(int(v) for v in palm), tuple(int(v) for v in tip), 255, max(2, int(scale * rng.uniform(0.18, 0.3))))
    if n:
        shade = cv2.GaussianBlur(rng.uniform(0.75, 1.15, ids.shape).astype(np.float32), (0, 0), max(1.0, scale / 4))
        m = mask > 0
        img[m] = (skin[None, :] * shade[m][:, None]).astype(np.float32)
        ids[m] = -1


def render(rng: np.random.Generator, size: int = 256) -> tuple[np.ndarray, Label]:
    """One labelled picture (BGR uint8, size x size)."""
    # cube state and a possible half-done turn
    state = Cube(SOLVED_COLORS).move([FACE_MOVES[int(i)] for i in rng.integers(0, 18, 25)]).s
    pts_c = _POS + 0.5 * _NRM  # sticker middles, cube coordinates (cube spans -1.5..1.5)
    nrm = _NRM.copy()
    tan = _TAN.copy()
    turning = rng.random() < 0.35
    if turning:
        axis, layers, ang = move_motion(FACE_MOVES[int(rng.integers(0, 18))])
        sel = np.isin(np.round(_POS[:, axis]), layers)
        Rl = _axis_rot(axis, ang * rng.uniform(0.1, 0.9))
        pts_c[sel] = pts_c[sel] @ Rl.T
        nrm[sel] = nrm[sel] @ Rl.T
        tan[sel] = tan[sel] @ Rl.T

    # pose and camera (x right, y down, z forward)
    R = random_rotation(rng)
    f = size * rng.uniform(0.9, 1.8)
    r_ = rng.random()
    target = size * (rng.uniform(0.06, 0.2) if r_ < 0.25 else rng.uniform(0.8, 1.3) if r_ > 0.85 else rng.uniform(0.15, 0.8))
    z = f * 3.4 / target
    cx, cy = size / 2, size / 2
    px, py = rng.uniform(0.15, 0.85, 2) * size
    t = np.array([(px - cx) * z / f, (py - cy) * z / f, z])

    def to_cam(p):
        return p @ R.T + t

    def proj(pc):
        return np.stack([f * pc[..., 0] / pc[..., 2] + cx, f * pc[..., 1] / pc[..., 2] + cy], axis=-1)

    # palette for this picture
    stickerless = rng.random() < STICKERLESS_SHARE
    pal = {}
    for k, (r_, g_, b_) in (BRIGHT if stickerless else BASE).items():
        jitter = rng.normal(0, 12, 3)
        pal[k] = np.clip(np.array([b_, g_, r_], float) + jitter, 0, 255)
    if stickerless:  # coloured plastic tiles nearly touching, thin dark gaps between pieces
        body = rng.uniform(15, 70)
        stick = rng.uniform(0.93, 0.985)
    else:
        body = rng.uniform(8, 45) if rng.random() < 0.8 else rng.uniform(150, 240)  # black or white plastic
        stick = rng.uniform(0.8, 0.95)
    light = rng.normal(size=3)
    light[2] = -abs(light[2]) - 0.3  # mostly from the camera side
    light /= np.linalg.norm(light)

    img = _background(rng, size)
    ids = np.full((size, size), -1, np.int32)
    quads = []
    for i in range(54):
        c = to_cam(pts_c[i])
        n = nrm[i] @ R.T
        if np.dot(n, -c) <= 0:
            continue
        u, v = tan[i, 0] @ R.T, tan[i, 1] @ R.T
        bodyq = np.array([c + 0.5 * (a * u + b * v) for a, b in _CORNERS])
        stq = np.array([c + 0.5 * stick * (a * u + b * v) for a, b in _CORNERS])
        quads.append((c[2], i, n, bodyq, stq))
    quads.sort(key=lambda q: -q[0])
    shine = []
    for depth, i, n, bodyq, stq in quads:
        lam = 0.45 + 0.65 * max(0.0, float(np.dot(n, -light)))
        bq = np.round(proj(bodyq) * 8).astype(np.int32)
        sq = np.round(proj(stq) * 8).astype(np.int32)
        cv2.fillConvexPoly(img, bq, (body * lam,) * 3, cv2.LINE_AA, 3)
        cv2.fillConvexPoly(img, sq, tuple(float(x) for x in pal[state[i]] * lam), cv2.LINE_AA, 3)
        cv2.fillConvexPoly(ids, np.round(proj(stq)).astype(np.int32), int(i))
        refl = n - 2 * np.dot(n, light) * light
        shine.append((i, float(np.dot(refl, np.array([0, 0, -1.0]))), proj(stq).mean(axis=0)))

    centre = proj(t[None, :])[0]
    scale = target / 2
    # shine on a few stickers facing the light's reflection
    for i, s, p in shine:
        if s > 0.85 and rng.random() < 0.5:
            r = max(2, int(scale * rng.uniform(0.05, 0.15)))
            overlay = img.copy()
            cv2.circle(overlay, (int(p[0] + rng.normal(0, r)), int(p[1] + rng.normal(0, r))), r, (255, 255, 255), -1)
            img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
    _hands(rng, img, ids, centre, scale)

    # camera effects
    cast = rng.uniform(0.85, 1.15, 3)
    if rng.random() < 0.3:  # phone white balance gone cool or warm, washed-out contrast
        cast = np.array([rng.uniform(1.0, 1.3), 1.0, rng.uniform(0.75, 1.0)])[:: 1 if rng.random() < 0.6 else -1]
        img = img * rng.uniform(0.6, 0.9) + rng.uniform(30, 80)
    img *= cast[None, None, :] * rng.uniform(0.6, 1.3)
    img += rng.normal(0, rng.uniform(1, 7), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        k = int(rng.integers(3, 9))
        kern = np.zeros((k, k), np.float32)
        a = rng.uniform(0, math.pi)
        cv2.line(kern, (int(k / 2 - math.cos(a) * k / 2), int(k / 2 - math.sin(a) * k / 2)), (int(k / 2 + math.cos(a) * k / 2), int(k / 2 + math.sin(a) * k / 2)), 1.0, 1)
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1))
    elif rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 95))])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    # labels: stickers whose middle is visible (not covered by another piece or a hand)
    xy, nn, rad, col, idx = [], [], [], [], []
    for depth, i, n, bodyq, stq in quads:
        p = proj(to_cam(pts_c[i])[None, :])[0]
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < size and 0 <= y < size) or ids[y, x] != i:
            continue
        sq = proj(stq)
        d1, d2 = sq[2] - sq[0], sq[3] - sq[1]
        area = 0.5 * abs(d1[0] * d2[1] - d1[1] * d2[0])
        xy.append(p)
        nn.append(n / np.linalg.norm(n))
        rad.append(math.sqrt(max(area, 1.0)) / 2)
        col.append(state[i])
        idx.append(i)
    lab = Label(np.array(xy).reshape(-1, 2), np.array(nn).reshape(-1, 3), np.array(rad), "".join(col), np.array(idx, int), turning)
    return img, lab

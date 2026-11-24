"""Draw made-up pictures of cube faces, for testing the scanner without a camera.

The pictures vary the things a real camera varies: light colour and strength, uneven light,
noise, blur, a little tilt, glare, where the face is and the background.  They are not real
photos, so they only show the scanner works on clean-ish input, not how it does in a room.
"""

from __future__ import annotations

import cv2
import numpy as np

# Rough sticker colours as a phone camera records them (sRGB).
PAINT = {
    "W": (222, 224, 216),
    "Y": (228, 206, 30),
    "G": (10, 152, 78),
    "B": (16, 72, 172),
    "R": (178, 22, 42),
    "O": (238, 104, 24),
}


def render_face(
    colors: str,
    rng: np.random.Generator,
    size: int = 480,
    *,
    photo: bool = False,
    light: float | None = None,
) -> np.ndarray:
    """A BGR picture of one face whose nine sticker letters are ``colors`` (row by row)."""
    h = w = size
    if photo:
        bg = rng.uniform(60, 230, 3)
        img = np.full((h, w, 3), bg, np.float32)
        # some clutter
        for _ in range(int(rng.integers(2, 6))):
            p = rng.integers(0, size, 2)
            r = int(rng.integers(10, size // 5))
            cv2.circle(img, (int(p[0]), int(p[1])), r, rng.uniform(40, 240, 3).tolist(), -1)
        face = size * rng.uniform(0.35, 0.6)
        cx = rng.uniform(face * 0.75, size - face * 0.75)
        cy = rng.uniform(face * 0.75, size - face * 0.75)
    else:
        img = np.full((h, w, 3), rng.uniform(30, 200, 3), np.float32)
        face = size * rng.uniform(0.8, 0.96)
        cx = size / 2 + rng.uniform(-0.04, 0.04) * size
        cy = size / 2 + rng.uniform(-0.04, 0.04) * size
    angle = np.radians(rng.uniform(-8, 8))
    ca, sa = np.cos(angle), np.sin(angle)

    def pt(x, y):
        return [cx + x * ca - y * sa, cy + x * sa + y * ca]

    half = face / 2
    body = np.array([pt(-half, -half), pt(half, -half), pt(half, half), pt(-half, half)], np.int32)
    cv2.fillPoly(img, [body], tuple(float(v) for v in rng.uniform(15, 40, 3)))
    pitch = face / 3
    s = pitch * rng.uniform(0.82, 0.9) / 2
    for i, letter in enumerate(colors):
        r, c = divmod(i, 3)
        x = (c - 1) * pitch
        y = (r - 1) * pitch
        poly = np.array([pt(x - s, y - s), pt(x + s, y - s), pt(x + s, y + s), pt(x - s, y + s)], np.int32)
        rgb = np.array(PAINT[letter], np.float32) + rng.normal(0, 6, 3)
        cv2.fillPoly(img, [poly], (float(rgb[2]), float(rgb[1]), float(rgb[0])))

    # light: colour cast, strength, gradient
    tint = rng.uniform(0.85, 1.1, 3)  # B, G, R
    strength = light if light is not None else rng.uniform(0.6, 1.15)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / size
    gx, gy = rng.uniform(-0.35, 0.35, 2)
    field = 1 + gx * (xx - 0.5) + gy * (yy - 0.5)
    img = img * tint * strength * field[..., None]

    # an occasional glare spot
    if rng.random() < 0.3:
        mask = np.zeros((h, w), np.float32)
        p = pt(rng.uniform(-half, half), rng.uniform(-half, half))
        cv2.circle(mask, (int(p[0]), int(p[1])), int(pitch * 0.12), 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), pitch * 0.04)
        img = img * (1 - mask[..., None]) + 255 * mask[..., None]

    img = img + rng.normal(0, 5, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    k = int(rng.choice([0, 3, 5]))
    if k:
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img

"""Draw made-up solve videos of a 3D cube, for testing video analysis without a real recording.

A camera in front of the cube, a little above and to the side, films a scrambled cube being
solved with known moves at a known speed: an inspection pause, quick turns, look-ahead pauses,
hands covering parts of the cube, sway, blur during turns and a final still solved cube.
The pictures are drawn, not filmed, so they show the pipeline works on clean-ish input only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..cube.model import GEOMETRY, SOLVED_COLORS, Cube, _BASE, split_move
from ..cube.notation import parse

PAINT = {  # BGR
    "W": (215, 222, 224),
    "Y": (30, 206, 228),
    "G": (78, 152, 10),
    "B": (172, 72, 16),
    "R": (42, 22, 178),
    "O": (24, 104, 238),
}

_POS = np.array([g[0] for g in GEOMETRY], float)
_NRM = np.array([g[1] for g in GEOMETRY], float)


def _tangents(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.5 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


_TAN = [_tangents(n) for n in _NRM]


def _rotm(axis: int, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def move_motion(move: str) -> tuple[int, tuple[int, ...], float]:
    """(axis, layers, total angle in radians) of a move, matching the model's permutations."""
    base, power = split_move(move)
    axis, layers, sign = _BASE[base]
    quarter = sign * math.pi / 2
    ang = {1: quarter, 2: 2 * quarter, 3: -quarter}[power]
    return axis, layers, ang


@dataclass
class Camera:
    elev: float = 22.0  # degrees above the cube
    azim: float = 12.0  # degrees to the right
    dist: float = 10.0
    focal: float = 900.0
    cx: float = 320.0
    cy: float = 250.0

    def matrix(self) -> np.ndarray:
        e, a = math.radians(self.elev), math.radians(self.azim)
        # world -> camera: first turn the world so the camera looks down -z
        ry = _rotm(1, -a)
        rx = _rotm(0, e)
        return rx @ ry

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cam = pts @ self.matrix().T
        z = self.dist - cam[:, 2]
        xy = np.stack([self.cx + self.focal * cam[:, 0] / z, self.cy - self.focal * cam[:, 1] / z], axis=1)
        return xy, z


def draw_cube(img: np.ndarray, colors: str, cam: Camera, turning: tuple[int, tuple[int, ...], float] | None = None) -> None:
    """Draw the cube state ``colors`` (54 letters); ``turning`` = a layer part-way through a turn."""
    quads = []
    cam_pos = np.linalg.inv(cam.matrix()) @ np.array([0, 0, cam.dist])
    for i in range(54):
        p = _POS[i] * 1.0
        n = _NRM[i]
        u, v = _TAN[i]
        centre = p + 0.5 * n
        body = np.array([centre + s * 0.5 * u + t * 0.5 * v for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        stick = np.array([centre + s * 0.44 * u + t * 0.44 * v for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        nn = n
        if turning is not None:
            axis, layers, ang = turning
            if round(_POS[i][axis]) in layers:
                R = _rotm(axis, ang)
                body, stick, centre, nn = body @ R.T, stick @ R.T, R @ centre, R @ n
        if np.dot(nn, cam_pos - centre) <= 0:
            continue
        depth = np.linalg.norm(cam_pos - centre)
        quads.append((depth, body, stick, colors[i]))
    quads.sort(key=lambda q: -q[0])
    for _, body, stick, c in quads:
        b, _ = cam.project(body)
        s, _ = cam.project(stick)
        cv2.fillConvexPoly(img, np.round(b * 4).astype(np.int32), (28, 26, 24), lineType=cv2.LINE_AA, shift=2)
        cv2.fillConvexPoly(img, np.round(s * 4).astype(np.int32), PAINT[c], lineType=cv2.LINE_AA, shift=2)


@dataclass
class TimedMove:
    move: str
    start: float
    end: float


def plan_timing(moves: list[str], rng: np.random.Generator, tps: float = 4.0, inspect: float = 1.2) -> tuple[list[TimedMove], float]:
    """Spread moves over time like a person: quick turns, small gaps, some look-ahead pauses."""
    t = inspect
    out = []
    base = 1.0 / tps
    for m in moves:
        _, power = split_move(m)
        dur = base * rng.uniform(0.55, 0.8) * (1.5 if power == 2 else 1.0)
        if m[0] in "xyz":
            dur *= 1.3
        out.append(TimedMove(m, t, t + dur))
        gap = base * rng.uniform(0.15, 0.45)
        if rng.random() < 0.12:
            gap += rng.uniform(0.3, 0.9)  # looking for the next pair
        t += dur + gap
    return out, t


def render_video(
    path: str,
    scramble: str,
    moves: list[str],
    rng: np.random.Generator,
    *,
    fps: int = 30,
    tps: float = 4.0,
    size: tuple[int, int] = (640, 480),
    hands: bool = True,
) -> list[TimedMove]:
    """Write an .mp4 (or .avi) of the solve and return the true move timings (seconds)."""
    w, h = size
    timed, end = plan_timing(moves, rng, tps)
    total = end + 1.0
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*("mp4v" if path.endswith(".mp4") else "MJPG")), fps, (w, h))
    bg = np.full((h, w, 3), rng.uniform(70, 200, 3), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg *= (1 + 0.25 * (xx / w - 0.5))[..., None]
    tint = rng.uniform(0.9, 1.08, 3)
    cam0 = Camera(azim=float(rng.uniform(8, 20)), elev=float(rng.uniform(16, 26)), cx=w / 2, cy=h * 0.52)

    state = Cube(SOLVED_COLORS).move(parse(scramble)) if scramble.strip() else Cube(SOLVED_COLORS)
    k = 0
    n_frames = int(total * fps)
    for f in range(n_frames):
        t = f / fps
        while k < len(timed) and timed[k].end <= t:
            state = state.move([timed[k].move])
            k += 1
        turning = None
        blur = 0
        if k < len(timed) and timed[k].start <= t < timed[k].end:
            tm = timed[k]
            axis, layers, ang = move_motion(tm.move)
            frac = (t - tm.start) / (tm.end - tm.start)
            frac = 0.5 - 0.5 * math.cos(math.pi * frac)
            turning = (axis, layers, ang * frac)
            blur = 7
        cam = Camera(
            azim=cam0.azim + 2.5 * math.sin(t * 0.9),
            elev=cam0.elev + 1.5 * math.sin(t * 0.6 + 1),
            cx=cam0.cx + 8 * math.sin(t * 0.7),
            cy=cam0.cy + 5 * math.sin(t * 1.1),
            focal=cam0.focal,
        )
        img = bg.copy().astype(np.uint8)
        draw_cube(img, state.s, cam, turning)
        if hands:
            busy = 1.0 if turning else 0.0
            for side in (-1, 1):
                hx = cam.cx + side * (150 + 10 * math.sin(t * 3 + side))
                hy = cam.cy + 95 - 25 * busy * (0.5 + 0.5 * side * math.sin(t * 7))
                cv2.ellipse(img, (int(hx), int(hy)), (70, 105), side * 25, 0, 360, (120, 150, 200), -1, cv2.LINE_AA)
        out = img.astype(np.float32) * tint + rng.normal(0, 3, img.shape)
        out = np.clip(out, 0, 255).astype(np.uint8)
        if blur:
            out = cv2.GaussianBlur(out, (blur, blur), 0)
        writer.write(out)
    writer.release()
    return timed

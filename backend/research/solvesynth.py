"""Synthetic solve clips for the step 8 temporal model (STEP8_PLAN.md, order of work step 4).

Each clip is a whole made-up solve filmed by a still camera: a random scramble, the app's CFOP
solution done like a person (inspection, quick turns with uneven speed, pauses before pairs and
before OLL/PLL, regrips, cube rotations, the odd cancelled or split turn), held by two simple
hands whose fingers follow the turns, on a made-up background, with random light, colours,
camera, motion blur, noise and video compression.

Domain randomization (Tobin et al. 2017): every clip draws its own look, so the model cannot
learn any one look.  Backgrounds are drawn only (data/backgrounds holds frames of real
videos, never used here).  Drawn with OpenCV, no Blender.

Ground truth per frame, free: the cube state, which move is turning and how far, where every
sticker's middle is in the picture and whether it can be seen, the cube's pose.

    .venv/Scripts/python research/solvesynth.py --n 20 --workers 8
Writes Sample Video/synth/<date>_<time>/clip_<seed>.mp4 + .npz (per-frame labels) + .json (moves).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from cubecam.cube.model import GEOMETRY, SOLVED_COLORS, Cube, split_move  # noqa: E402
from cubecam.cube.notation import parse  # noqa: E402
from cubecam.solvers.cfop.solver import solve_cfop  # noqa: E402
from cubecam.tracking import synth as S  # noqa: E402
from cubecam.vision.jobs import _ffmpeg  # noqa: E402
from cubecam.vision.render3d import move_motion  # noqa: E402

S._BG = []  # never the real backgrounds: they are frames of real videos

OUT = "D:/Claude/Cube Cam/Sample Video/synth"
CROP = 128   # side of the cube-following crop video
_POS = np.array([g[0] for g in GEOMETRY], float)
_NRM = np.array([g[1] for g in GEOMETRY], float)
_TAN = S._TAN  # 54 x 2 x 3
_SQ = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
_CTR0 = _POS + 0.5 * _NRM                                                  # sticker middles
_OFF = 0.5 * (_SQ[None, :, 0, None] * _TAN[:, None, 0] + _SQ[None, :, 1, None] * _TAN[:, None, 1])  # 54 x 4 x 3
FACES = "URFDLB"
AXES = {"x": 0, "y": 1, "z": 2}


def rot(axis: int, ang: float) -> np.ndarray:
    return S._axis_rot(axis, ang)


# ---------------------------------------------------------------- the solve and its timing

def random_scramble(rng: np.random.Generator, n: int = 22) -> list[str]:
    out: list[str] = []
    while len(out) < n:
        f = FACES[int(rng.integers(0, 6))]
        if out and out[-1][0] == f:
            continue
        if len(out) > 1 and out[-2][0] == f and {out[-1][0], f} in ({"U", "D"}, {"R", "L"}, {"F", "B"}):
            continue
        out.append(f + ["", "'", "2"][int(rng.integers(0, 3))])
    return out


def humanize(moves: list[str], rng: np.random.Generator) -> list[str]:
    """What people actually turn: some U2 as U U, the odd turn undone (U U'), an extra AUF."""
    out = []
    for m in moves:
        base, power = split_move(m)
        if base in ("U", "D") and power == 2 and rng.random() < 0.3:
            q = base + ("'" if rng.random() < 0.3 else "")
            out += [q, q]
            continue
        if base == "U" and rng.random() < 0.04:
            q = "U" if rng.random() < 0.5 else "U'"
            out += [q, q.rstrip("'") if q.endswith("'") else q + "'"]
        out.append(m)
    return out


@dataclass
class Turn:
    move: str
    phase: str
    start: float
    end: float


@dataclass
class Plan:
    scramble: list[str]
    turns: list[Turn]
    regrips: list[tuple[float, float, np.ndarray]] = field(default_factory=list)  # start, end, axis-angle
    total: float = 0.0


def plan_solve(rng: np.random.Generator) -> Plan:
    scr = random_scramble(rng)
    sol = solve_cfop(Cube(SOLVED_COLORS).move(scr))
    quarter = rng.uniform(0.08, 0.25)          # this solver's quarter-turn time
    skew = rng.uniform(0.7, 1.4)
    t = rng.uniform(0.6, 3.0)                 # still scrambled cube, inspection
    turns: list[Turn] = []
    regrips = []
    prev_phase = None
    for step in sol.steps:
        moves = humanize(step.moves, rng) if step.phase != "inspection" else step.moves
        if (prev_phase is not None and step.phase != prev_phase) or step.phase == "f2l":
            t += {"cross": rng.uniform(0.0, 0.3), "f2l": rng.uniform(0.05, 1.3),
                  "oll": rng.uniform(0.2, 1.5), "pll": rng.uniform(0.2, 1.5),
                  "auf": rng.uniform(0.0, 0.5)}.get(step.phase, rng.uniform(0.1, 0.6))
        prev_phase = step.phase
        for m in moves:
            base, power = split_move(m)
            d = quarter * rng.uniform(0.8, 1.25) ** skew
            if power == 2:
                d *= rng.uniform(1.4, 1.8)
            if base in AXES:
                d = rng.uniform(0.2, 0.45) * (1.3 if power == 2 else 1.0)
            turns.append(Turn(m, step.phase, t, t + d))
            t += d + rng.uniform(0.0, 0.08) * (quarter / 0.15)
            if rng.random() < 0.05:
                t += rng.uniform(0.15, 0.7)   # a hesitation inside a step
            if rng.random() < 0.08:           # a regrip: the cube wobbles in the hands
                ax = rng.normal(size=3)
                ax *= math.radians(rng.uniform(4, 14)) / np.linalg.norm(ax)
                dur = rng.uniform(0.12, 0.3)
                regrips.append((t, t + dur, ax))
                t += dur * 0.7
    return Plan(scr, turns, regrips, t + rng.uniform(0.5, 1.5))


def ease(p: float, k: float) -> float:
    p = min(1.0, max(0.0, p)) ** k
    return 0.5 - 0.5 * math.cos(math.pi * p)


# ---------------------------------------------------------------- looks of one clip

def axis_angle(v: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


@dataclass
class Look:
    W: int
    H: int
    fps: int
    focal: float
    cam_R: np.ndarray       # world -> camera rotation (camera: x right, y down, z forward)
    cam_pos: np.ndarray
    cube_off: np.ndarray    # cube centre in world
    yaw: float
    drift: np.ndarray       # 3 axes x (amplitude, frequency, phase)
    sway: np.ndarray        # 2 x (amplitude, frequency, phase), world units
    pal: dict
    body: float
    stick: float
    light: np.ndarray       # direction light travels, camera coords
    amb: float
    bg: np.ndarray
    skin: np.ndarray
    sleeve: np.ndarray | None
    hand_scale: float
    hand_jit: dict
    cast: np.ndarray
    gain: float
    lift: float
    noise: float
    exposure: float
    crf: int
    vignette: np.ndarray


FACING = 0.85   # share of clips filmed by a camera facing the solver (the rest: over the shoulder)


def make_look(rng: np.random.Generator) -> Look:
    W, H = [(640, 360), (854, 480), (960, 540), (640, 360), (360, 640), (480, 854)][int(rng.integers(0, 6))]
    fps = int(rng.choice([30, 30, 60]))
    hfov = math.radians(rng.uniform(45, 72))
    focal = W / (2 * math.tan(hfov / 2))
    size = rng.uniform(0.18, 0.6) * min(W, H)     # cube's size in the picture
    dist = focal * 3.4 / size
    # where the camera stands: most people film themselves, the camera facing them (it sees the cube's
    # back face and their fingers; samples 3-10), some over their own shoulder; from below to well above
    elev = math.radians(rng.uniform(-30, 45))
    azim = math.radians(rng.uniform(-35, 35) + (180.0 if rng.random() < FACING else 0.0))
    pos = dist * np.array([math.cos(elev) * math.sin(azim), math.sin(elev), math.cos(elev) * math.cos(azim)])
    f = -pos / np.linalg.norm(pos)
    right = np.cross(f, [0, 1.0, 0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])
    R = rot(2, math.radians(rng.normal(0, 4))) @ R   # camera roll
    # where the cube sits in the picture
    px, py = rng.uniform(-0.25, 0.25) * W, rng.uniform(-0.2, 0.25) * H
    off = R.T @ np.array([px * dist / focal, py * dist / focal, 0.0])
    stickerless = rng.random() < S.STICKERLESS_SHARE
    pal = {k: np.clip(np.array(v[::-1], float) + rng.normal(0, 12, 3), 0, 255)
           for k, v in (S.BRIGHT if stickerless else S.BASE).items()}
    if stickerless:
        body, stick = rng.uniform(15, 60), rng.uniform(0.93, 0.985)
    else:
        body = rng.uniform(8, 45) if rng.random() < 0.85 else rng.uniform(150, 235)
        stick = rng.uniform(0.8, 0.93)
    light = rng.normal(size=3)
    light[2] = abs(light[2]) + 0.3
    light /= np.linalg.norm(light)
    bg = np.clip(S._background(rng, max(W, H))[:H, :W], 0, 255).astype(np.uint8)
    skin = np.array([rng.uniform(70, 150), rng.uniform(100, 175), rng.uniform(150, 235)])
    sleeve = rng.uniform(10, 230, 3) if rng.random() < 0.6 else None
    cast = rng.uniform(0.88, 1.12, 3)
    gain, lift = rng.uniform(0.7, 1.25), 0.0
    if rng.random() < 0.25:
        cast = np.array([rng.uniform(1.0, 1.25), 1.0, rng.uniform(0.8, 1.0)])[:: 1 if rng.random() < 0.6 else -1]
        gain, lift = rng.uniform(0.6, 0.9), rng.uniform(20, 70)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (W * W / 4 + H * H / 4)
    vig = (1 - rng.uniform(0, 0.35) * r2)[..., None]
    jit = {k: rng.normal(0, 0.2, (2, 3)) for k in ("palm", "arm", "thumb", "index", "middle", "ring")}
    jit["ring_on"] = [rng.random() < 0.5, rng.random() < 0.5]
    return Look(W, H, fps, focal, R, pos, off, math.radians(rng.uniform(-40, 40)),
                np.stack([rng.uniform(0.02, 0.15, 3), rng.uniform(0.2, 1.2, 3), rng.uniform(0, 6.3, 3)], 1),
                np.stack([rng.uniform(0.02, 0.15, 2), rng.uniform(0.3, 1.5, 2), rng.uniform(0, 6.3, 2)], 1),
                pal, body, stick, light, rng.uniform(0.35, 0.6), bg, skin, sleeve, rng.uniform(0.9, 1.35), jit,
                cast, gain, lift, rng.uniform(1, 6), rng.uniform(0.3, 1.0), int(rng.integers(18, 33)), vig)


# ---------------------------------------------------------------- hands

# capsules in the cube's frame (cube spans -1.5..1.5; x right, y up, z front): right hand
HAND = {
    "palm": ((2.4, -1.0, 0.2), (2.5, -2.6, 0.4), 1.05),
    "arm": ((2.5, -2.6, 0.4), (3.2, -7.5, 3.5), 0.9),       # down and towards the body
    "thumb": ((2.1, -1.4, 1.3), (0.9, -0.8, 1.95), 0.45),
    "index": ((2.1, 0.9, -0.2), (1.0, 1.95, -0.9), 0.4),
    "middle": ((2.15, 0.4, -0.9), (1.0, 0.9, -1.95), 0.4),
    "ring": ((2.2, -0.2, 0.9), (1.2, -0.3, 1.95), 0.4),     # a finger round the front edge (some clips)
}
FLICK = ((1.5, 1.7, 1.3), (-0.5, 1.7, 1.6))   # the index tip's path for a U flick
# how much each hand follows a layer: move base -> (right weight, left weight)
FOLLOW = {"R": (1, 0), "Rw": (1, 0), "L": (0, 1), "Lw": (0, 1), "M": (0, 0.6), "F": (0.5, 0), "Fw": (0.5, 0),
          "D": (0, 0.3), "x": (1, 1), "y": (1, 1), "z": (1, 1)}
PART_FOLLOW = {"palm": 0.35, "arm": 0.0, "thumb": 1.0, "index": 1.0, "middle": 1.0, "ring": 1.0}  # the forearm stays put


def hand_capsules(look: Look, turns: list[Turn], k: int, t: float, rng_w: np.ndarray):
    """Both hands at time t: list of (p0, p1, radius, kind) in the cube's held frame."""
    s = look.hand_scale
    follow = [None, None]              # right, left: (axis, full angle)
    flick = [None, None]
    # the turn in progress, or the one just done (the hand going back)
    for j in (k, k - 1):
        if not 0 <= j < len(turns):
            continue
        tm = turns[j]
        base, power = split_move(tm.move)
        ret = 0.12
        if tm.start <= t <= tm.end:
            p = (t - tm.start) / (tm.end - tm.start)
            back = 1.0
        elif tm.end < t < tm.end + ret:
            p, back = 1.0, 1 - (t - tm.end) / ret
        else:
            continue
        axis, layers, ang = move_motion(tm.move)
        w = FOLLOW.get(base)
        if w:
            for h in (0, 1):
                if w[h]:
                    follow[h] = (axis, ang * ease(p, 1.0) * w[h] * back)
        if base == "U":
            h = 0 if power in (1, 2) else 1
            flick[h] = (p, back, power)
        break
    caps = []
    for h, sign in ((0, 1.0), (1, -1.0)):
        for kind, (a, b, r) in HAND.items():
            if kind == "ring" and not look.hand_jit["ring_on"][h]:
                continue
            a = np.array(a) * [sign, 1, 1] + look.hand_jit[kind][0] * [sign, 1, 1]
            b = np.array(b) * [sign, 1, 1] + look.hand_jit[kind][1] * [sign, 1, 1]
            if kind == "index" and flick[h] is not None:
                p, back, power = flick[h]
                p = (p * 2) % 1.0 if power == 2 else p
                f0, f1 = (np.array(v) * [sign, 1, 1] for v in FLICK)
                tip = f0 + (f1 - f0) * p if p > 0.2 else b + (f0 - b) * (p / 0.2)
                b = b + (tip - b) * back
            b = b + rng_w[h] * 0.06
            if follow[h] is not None:
                Rf = rot(follow[h][0], follow[h][1] * PART_FOLLOW[kind])
                a, b = Rf @ a, Rf @ b
            caps.append((a, b, r * s, kind))
    return caps


# ---------------------------------------------------------------- drawing one picture

def pose_at(look: Look, plan: Plan, t: float) -> tuple[np.ndarray, np.ndarray]:
    """The cube's pose: held frame -> world rotation, and its centre."""
    d = look.drift
    R = rot(1, look.yaw)
    for ax in range(3):
        R = rot(ax, d[ax, 0] * math.sin(d[ax, 1] * t + d[ax, 2])) @ R
    for a, b, v in plan.regrips:
        if a <= t <= b:
            R = axis_angle(v * math.sin(math.pi * (t - a) / (b - a))) @ R
    sw = look.sway
    c = look.cube_off + look.cam_R.T @ np.array([sw[0, 0] * math.sin(sw[0, 1] * t + sw[0, 2]),
                                                 sw[1, 0] * math.sin(sw[1, 1] * t + sw[1, 2]), 0.0])
    return R, c


def draw(look: Look, colors: str, turning, R: np.ndarray, c: np.ndarray, caps, want_labels: bool):
    """One picture.  Returns (image float32, ids or None, xy 54x2, mask of front hands or None)."""
    Rc, cp, f = look.cam_R, look.cam_pos, look.focal
    W, H = look.W, look.H
    M = Rc @ R                        # held frame -> camera
    T = Rc @ (c - cp)                 # cube centre in camera coords

    def proj(pc):
        return np.stack([f * pc[..., 0] / pc[..., 2] + W / 2, f * pc[..., 1] / pc[..., 2] + H / 2], -1)

    img = look.bg.copy()
    ids = np.full((H, W), -1, np.int32) if want_labels else None
    axis, layers, ang = turning if turning else (1, (), 0.0)
    slab_rot = {k: (rot(axis, ang) if k in layers else np.eye(3)) for k in (-1, 0, 1)}
    layer_of = np.round(_POS[:, axis]).astype(int)

    # hands behind the cube first
    cam_dir = -T / np.linalg.norm(T)
    front_caps, back_caps = [], []
    for a, b, r, kind in caps:
        mid = M @ ((a + b) / 2)
        (front_caps if np.dot(mid / np.linalg.norm(mid), cam_dir) > -0.15 else back_caps).append((a, b, r, kind))

    def draw_caps(cs, mask=None):
        for a, b, r, kind in cs:
            pa, pb = M @ a + T, M @ b + T
            if pa[2] < 0.5 or pb[2] < 0.5:
                continue
            q = proj(np.stack([pa, pb]))
            rp = f * r / ((pa[2] + pb[2]) / 2)
            col = look.sleeve if (kind == "arm" and look.sleeve is not None) else look.skin
            p0, p1 = tuple(int(v) for v in q[0] * 4), tuple(int(v) for v in q[1] * 4)
            cv2.line(img, p0, p1, (col * 0.7).tolist(), max(2, int(2 * rp + 2)), cv2.LINE_AA, 2)
            cv2.line(img, p0, p1, col.tolist(), max(1, int(2 * rp)), cv2.LINE_AA, 2)
            if mask is not None:
                cv2.line(mask, tuple(int(v) for v in q[0]), tuple(int(v) for v in q[1]), 255, max(1, int(2 * rp + 1)))

    draw_caps(back_caps)
    xy = np.zeros((54, 2), np.float32)
    slabs = []
    for k in (-1, 0, 1):
        Rk = slab_rot[k]
        ctr = np.zeros(3)
        ctr[axis] = k
        slabs.append(((M @ (Rk @ ctr) + T)[2], k, Rk))
    cols = np.array([look.pal[ch] for ch in colors])
    for _, k, Rk in sorted(slabs, key=lambda s: -s[0]):
        lo, hi = np.full(3, -1.5), np.full(3, 1.5)
        lo[axis], hi[axis] = k - 0.5, k + 0.5
        box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        MR = M @ Rk
        pb = proj(box @ MR.T + T)
        hull = cv2.convexHull(np.round(pb * 8).astype(np.int32))
        cv2.fillConvexPoly(img, hull, (look.body * look.amb,) * 3, cv2.LINE_AA, 3)
        sel = np.nonzero(layer_of == k)[0]
        pc = _CTR0[sel] @ MR.T + T                     # sticker middles, camera coords
        xy[sel] = proj(pc)
        n = _NRM[sel] @ MR.T
        seen = np.einsum("ij,ij->i", n, -pc) > 0
        quads = proj((_CTR0[sel, None] + look.stick * _OFF[sel]) @ MR.T + T)   # m x 4 x 2
        lam = look.amb + (1 - look.amb) * np.maximum(0.0, n @ -look.light)
        shade = cols[sel] * lam[:, None]
        q8 = np.round(quads * 8).astype(np.int32)
        q1 = np.round(quads).astype(np.int32)
        for j in np.nonzero(seen)[0]:
            cv2.fillConvexPoly(img, q8[j], shade[j].tolist(), cv2.LINE_AA, 3)
            if ids is not None:
                cv2.fillConvexPoly(ids, q1[j], int(sel[j]))
    mask = np.zeros((H, W), np.uint8) if want_labels else None
    draw_caps(front_caps, mask)
    return img, ids, xy, mask


# ---------------------------------------------------------------- one clip

def render_clip(seed: int, out_dir: str, seconds: float | None = None) -> dict:
    """One clip: the whole solve, or (``seconds``) a random stretch of it that long."""
    rng = np.random.default_rng(seed)
    plan = plan_solve(rng)
    look = make_look(rng)
    W, H, fps = look.W, look.H, look.fps
    f0, f1 = 0, int(plan.total * fps)
    if seconds and seconds * fps < f1:
        f0 = int(rng.integers(0, f1 - int(seconds * fps)))
        f1 = f0 + int(seconds * fps)
    n = f1 - f0
    state = Cube(SOLVED_COLORS).move(plan.scramble)
    ff = _ffmpeg()
    path = os.path.join(out_dir, f"clip_{seed:06d}.mp4")
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(look.crf),
                             "-threads", "2", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    # camera look, per pixel, in saturating 8-bit steps: x * mul/128 + lift + noise
    mul = np.clip(look.vignette * look.cast * look.gain * 128, 0, 255).astype(np.uint8)
    noise = [look.vignette * look.lift + rng.normal(0, look.noise, (H, W, 3)) for _ in range(6)]
    plus = [np.clip(z, 0, 255).astype(np.uint8) for z in noise]
    minus = [np.clip(-z, 0, 255).astype(np.uint8) for z in noise]
    wig = rng.normal(size=(8, 2, 3))
    # a second, small video: a CROP x CROP square following the cube, as the app's cube finder would
    # (a bit off, a bit too big or small, smoothed) - what the turn model is trained on
    cpath = os.path.join(out_dir, f"clip_{seed:06d}_crop.mp4")
    cproc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{CROP}x{CROP}",
                              "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                              "-threads", "1", "-pix_fmt", "yuv420p", cpath], stdin=subprocess.PIPE)
    boxes = np.zeros((n, 3), np.float32)
    box = None
    bj = np.stack([rng.uniform(0, 0.12, 3), rng.uniform(0.2, 1.5, 3), rng.uniform(0, 6.3, 3)], 1)  # jitter x, y, size
    bscale = rng.uniform(1.35, 1.8)
    states = np.zeros((n, 54), "S1")
    move_idx = np.full(n, -1, np.int16)
    frac = np.zeros(n, np.float16)
    xys = np.zeros((n, 54, 2), np.float16)
    vis = np.zeros((n, 54), bool)
    poses = np.zeros((n, 3, 3), np.float32)
    k = 0
    turns = plan.turns
    kk = [rng.uniform(0.7, 1.4) for _ in turns]   # each turn's speed curve
    for fi in range(n):
        t = (f0 + fi) / fps
        while k < len(turns) and turns[k].end <= t:
            state = state.move([turns[k].move])
            k += 1
        active = k < len(turns) and turns[k].start <= t < turns[k].end
        sub = [0.0]
        if active:
            sub = list(np.linspace(-0.5, 0.5, 3) * look.exposure / fps)
        acc = None
        for si, dt_ in enumerate(sub):
            ts = t + dt_
            turning = None
            if active:
                tm = turns[k]
                axis, layers, ang = move_motion(tm.move)
                p = ease((ts - tm.start) / (tm.end - tm.start), kk[k])
                turning = (axis, layers, ang * p)
            R, c = pose_at(look, plan, ts)
            caps = hand_capsules(look, turns, k, ts, wig[int(ts * 3) % 8] * math.sin(ts * 5))
            centre = si == len(sub) // 2
            img, ids, xy, mask = draw(look, state.s, turning, R, c, caps, centre)
            if len(sub) == 1:
                acc = img
            else:
                acc = img.astype(np.float32) if acc is None else cv2.add(acc, img.astype(np.float32))
            if centre:
                xys[fi] = xy
                poses[fi] = look.cam_R @ R
                xi = np.clip(np.round(xy).astype(int), [0, 0], [W - 1, H - 1])
                inside = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
                vis[fi] = inside & (ids[xi[:, 1], xi[:, 0]] == np.arange(54)) & (mask[xi[:, 1], xi[:, 0]] == 0)
                if active:
                    move_idx[fi] = k
                    frac[fi] = (t - turns[k].start) / (turns[k].end - turns[k].start)
        img = acc if len(sub) == 1 else cv2.convertScaleAbs(acc, alpha=1.0 / len(sub))
        img = cv2.subtract(cv2.add(cv2.multiply(img, mul, scale=1 / 128), plus[fi % 6]), minus[fi % 6])
        proc.stdin.write(img.tobytes())
        p = xys[fi].astype(np.float32)
        t_ = (f0 + fi) / fps
        jit = [bj[j, 0] * math.sin(bj[j, 1] * t_ + bj[j, 2]) for j in range(3)]
        side = float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))) * bscale * (1 + jit[2])
        now = np.array([p[:, 0].mean() + jit[0] * side, p[:, 1].mean() + jit[1] * side, side])
        box = now if box is None else 0.6 * box + 0.4 * now
        boxes[fi] = box
        sc = CROP / box[2]
        A = np.array([[sc, 0, CROP / 2 - sc * box[0]], [0, sc, CROP / 2 - sc * box[1]]], np.float32)
        cproc.stdin.write(cv2.warpAffine(img, A, (CROP, CROP), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).tobytes())
        states[fi] = list(state.s)
    proc.stdin.close()
    cproc.stdin.close()
    proc.wait()
    cproc.wait()
    solved = state.move([m.move for m in turns[k:]]).is_solved()
    np.savez_compressed(os.path.join(out_dir, f"clip_{seed:06d}.npz"), state=states, move=move_idx, frac=frac,
                        xy=xys, visible=vis, pose=poses, box=boxes)
    meta = {"seed": seed, "scramble": " ".join(plan.scramble), "fps": fps, "size": [W, H], "frames": n,
            "t0": round(f0 / fps, 4), "start_state": states[0].tobytes().decode() if n else None,
            "solved": bool(solved),
            "moves": [{"move": m.move, "phase": m.phase, "start": round(m.start, 4), "end": round(m.end, 4)} for m in turns],
            "look": {"focal": look.focal, "crf": look.crf, "stickerless": bool(look.stick > 0.93),
                     "hand_scale": look.hand_scale, "sleeve": look.sleeve is not None}}
    json.dump(meta, open(os.path.join(out_dir, f"clip_{seed:06d}.json"), "w"), indent=1)
    return {"seed": seed, "frames": n, "seconds": round(n / fps, 1), "moves": len(turns), "solved": bool(solved),
            "visible": float(vis.sum(1).mean())}


def _work(args):
    seed, out, seconds = args
    cv2.setNumThreads(1)
    t = time.time()
    r = render_clip(seed, out, seconds)
    r["render_s"] = round(time.time() - t, 1)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seconds", type=float, default=6.0, help="length of each clip; 0 = the whole solve")
    a = ap.parse_args()
    out = a.out or os.path.join(OUT, dt.datetime.now().strftime("%Y-%m-%d_%H%M"))
    os.makedirs(out, exist_ok=True)
    jobs = [(a.seed + i, out, a.seconds or None) for i in range(a.n)]
    t0 = time.time()
    if a.workers > 1:
        from multiprocessing import Pool

        with Pool(a.workers) as pool:
            res = list(pool.imap_unordered(_work, jobs))
    else:
        res = [_work(j) for j in jobs]
    for r in sorted(res, key=lambda r: r["seed"]):
        print(json.dumps(r), flush=True)
    print(f"{len(res)} clips in {time.time() - t0:.0f}s -> {out}")

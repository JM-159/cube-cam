"""A second sticker reader: CubeCheck's trained models (Darshan VSS, AGPL-3.0,
huggingface.co/darshanvss/cubecheck), run by our own code.

The model files (finder.onnx, refiner.onnx, reader-3.onnx) go in data/models/cubecheck/, which
is not in git; without them, or without onnxruntime, Cube Cam uses its own sticker model only.
This wrapper was written from CubeCheck's published description; none of its code is copied.
Putting Cube Cam online for other people means offering them its source (AGPL).

The finder looks for the cube's seven visible corners in the whole picture, the refiner sharpens
them, and the reader gives each of the 27 stickers of the three faces one of six colours or
"covered".  Only stickers it is at least SURE of are used: below that it is wrong more often than
Cube Cam's own reader (backend/research/NOTES.md, stage B1).
"""

from __future__ import annotations

import os
import threading
import time
from functools import lru_cache
from typing import Callable

import cv2
import numpy as np

from ..cube.model import FACES
from ..vision.colors import PROTOTYPES
from ..vision.tracker import LETTERS, _rotations
from ..vision.video import LEAD, MAX_SECONDS, TAIL, Observation, VideoError, VideoScan, _open, _small_gray
from .faces3d import _ROTS, CANON

MODELS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "models", "cubecheck")
FILES = ("finder.onnx", "refiner.onnx", "reader-3.onnx")
SURE = 0.9        # a sticker counts only when the reader is this sure of it
BAR = 0.5         # the finder/refiner has to be this sure there is a cube
MARGIN = 1.35     # how far round the corners the refiner looks
FACE_PX = 72
THIN = 0.12       # a face thinner than this share of the cube's longest edge is seen edge-on: not used
# each face's corners (top left, top right, bottom right, bottom left); 0-5 run clockwise round the
# outline from the lower left, 6 is the middle one
FACE = {"U": (2, 3, 6, 1), "R": (6, 3, 4, 5), "F": (1, 6, 5, 0)}
CLASSES = "URFDLBx"  # x = covered
LETTER = {"U": "W", "R": "R", "F": "G", "D": "Y", "L": "O", "B": "B"}
HEX = {c: "#%02x%02x%02x" % tuple(int(v) for v in PROTOTYPES[c]) for c in LETTERS}
GREY = "#808080"
_LOCK = threading.Lock()  # one video at a time on the graphics card


def available() -> bool:
    if not all(os.path.exists(os.path.join(MODELS, f)) for f in FILES):
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _provider() -> list:
    """The fastest processor: a graphics card if it works (tried on the finder), else the CPU."""
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    best: tuple[float, list] = (float("inf"), ["CPUExecutionProvider"])
    if "DmlExecutionProvider" not in ort.get_available_providers():
        return best[1]
    x = np.zeros((1, 3, 256, 256), np.float32)
    for dev in range(2):  # laptops often have two; the number of the fast one varies
        p = [("DmlExecutionProvider", {"device_id": dev}), "CPUExecutionProvider"]
        try:
            net = ort.InferenceSession(os.path.join(MODELS, FILES[0]), providers=p)
            if net.get_providers()[0] != "DmlExecutionProvider":
                continue
            net.run(None, {"image": x})
            t = time.perf_counter()
            for _ in range(3):
                net.run(None, {"image": x})
            best = min(best, (time.perf_counter() - t, p), key=lambda b: b[0])
        except Exception:
            continue
    return best[1]


@lru_cache(maxsize=1)
def _nets():
    import onnxruntime as ort

    return [ort.InferenceSession(os.path.join(MODELS, f), providers=_provider()) for f in FILES]


class Reader:
    """Reads the cube frame by frame, starting each time from where it was."""

    def __init__(self):
        self.finder, self.refiner, self.reader = _nets()
        self.last: np.ndarray | None = None

    @staticmethod
    def _corners(net, img: np.ndarray) -> tuple[np.ndarray, float]:
        x = (img[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None]
        c, p = net.run(None, {"image": x})
        return c[0] * 256, float(p[0])

    def _look(self, net, f: np.ndarray, cx: float, cy: float, side: float) -> tuple[np.ndarray, float]:
        s = 256 / side
        A = np.array([[s, 0, 128 - s * cx], [0, s, 128 - s * cy]], np.float32)
        if 1 / s > 1.3:  # warpAffine doesn't average when shrinking: blur, round the cube only
            h, w = f.shape[:2]
            m = side / 2 + 8
            x0, y0 = int(np.clip(cx - m, 0, w - 1)), int(np.clip(cy - m, 0, h - 1))
            x1, y1 = int(np.clip(cx + m, x0 + 1, w)), int(np.clip(cy + m, y0 + 1, h))
            B = A.copy()
            B[:, 2] += s * np.array([x0, y0])
            g = cv2.warpAffine(cv2.GaussianBlur(f[y0:y1, x0:x1], (0, 0), 0.4 / s), B, (256, 256), flags=cv2.INTER_LINEAR)
        else:
            g = cv2.warpAffine(f, A, (256, 256), flags=cv2.INTER_LINEAR)
        c, p = self._corners(net, g)
        return (c - A[:, 2]) / s, p

    def _refine(self, f: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float]:
        p = 0.0
        for _ in range(2):
            lo, hi = c.min(0), c.max(0)
            c, p = self._look(self.refiner, f, *((lo + hi) / 2), max(MARGIN * float((hi - lo).max()), 32.0))
        return c, p

    @staticmethod
    def _usable(p: float, c: np.ndarray) -> tuple[bool, np.ndarray]:
        """Is there a cube, and which of its faces are proper four-sided shapes?"""
        edge = max(np.linalg.norm(c[a] - c[b]) for q in FACE.values() for a, b in zip(q, q[1:] + q[:1]))
        use = []
        for q in FACE.values():
            v = c[list(q)]
            d = np.roll(v, -1, 0) - v
            turn = d[:, 0] * np.roll(d, -1, 0)[:, 1] - d[:, 1] * np.roll(d, -1, 0)[:, 0]
            area = 0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1])
            use.append(bool((turn > 0).all() and area / np.linalg.norm(d, axis=1).max() >= THIN * edge))
        return p >= BAR and sum(use) >= 2, np.array(use)

    def read(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(corners 7 x 2 in pixels, usable faces U R F, colour chances 27 x 7), or None: no cube."""
        ok = False
        if self.last is not None:
            c, p = self._refine(f, self.last)
            ok, use = self._usable(p, c)
        if not ok:
            h, w = f.shape[:2]
            k = 256 / max(h, w)
            g = cv2.resize(f, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
            y, x = (256 - g.shape[0]) // 2, (256 - g.shape[1]) // 2
            sq = np.zeros((256, 256, 3), np.uint8)
            sq[y : y + g.shape[0], x : x + g.shape[1]] = g
            c, p = self._corners(self.finder, sq)
            c = (c - [x, y]) / k
            if p < BAR:  # look again, twice closer
                c2, p2 = self._look(self.finder, f, *((c.min(0) + c.max(0)) / 2), max(h, w) / 2)
                if p2 > p:
                    c, p = c2, p2
            if p >= BAR:
                c, p = self._refine(f, c)
                ok, use = self._usable(p, c)
        self.last = c if ok else None
        if not ok:
            return None
        e = FACE_PX - 1
        to = np.float32([[0, 0], [e, 0], [e, e], [0, e]])
        faces = [cv2.warpPerspective(f, cv2.getPerspectiveTransform(c[list(q)].astype(np.float32), to), (FACE_PX, FACE_PX),
                                     flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE) for q in FACE.values()]
        x = (np.stack(faces)[..., ::-1].astype(np.float32) / 255).transpose(0, 3, 1, 2)[None]
        return c, use, self.reader.run(None, {"faces": x})[0][0]


def hold_matrix(p: np.ndarray) -> np.ndarray:
    """The cube's orientation (cube -> camera; x right, y down, z away) from its seven corners,
    ignoring perspective."""
    C = p[6]
    right = (p[3] - p[2]) + (C - p[1]) + (p[5] - p[0])
    down = (p[5] - C) + (p[0] - p[1]) + (p[4] - p[3])
    away = (p[3] - C) + (p[4] - p[5]) + (p[2] - p[1])
    u, _, vt = np.linalg.svd(np.stack([right, down, away], 1), full_matrices=False)
    m = u @ vt
    return np.vstack([m, np.cross(m[0], m[1])])


@lru_cache(maxsize=None)
def _rename(k: int) -> np.ndarray:
    """The sticker order when the cube's faces are named after turn _ROTS[k]."""
    q = _ROTS[k]
    of = {g: next(f for f in FACES if np.allclose(CANON[f], q @ CANON[g])) for g in FACES}
    for perm in _rotations()[1]:
        if all(FACES[perm[FACES.index(g) * 9 + 4] // 9] == of[g] for g in FACES):
            return np.array(perm)
    raise ValueError("no such turn")


def as_held(labels: str, m: np.ndarray) -> tuple[str, np.ndarray]:
    """CubeCheck calls the three faces it sees U, R and F however the cube is held.  Name them as
    Cube Cam does, by which way they point (U up, F to the camera, R right)."""
    k = max(range(len(_ROTS)), key=lambda j: np.trace(m @ _ROTS[j]))
    return "".join(labels[i] for i in _rename(k)), m @ _ROTS[k]


def labels_from(probs: np.ndarray, use: np.ndarray) -> str:
    """54 letters, "?" where a sticker is covered, not seen or not sure."""
    a, p = probs.argmax(1), probs.max(1)
    return "".join("?" if a[k] == 6 or p[k] < SURE or not use[k // 9] else LETTER[CLASSES[a[k]]] for k in range(27)) + "?" * 27


# the reader's classes as Cube Cam's colour numbers (LETTERS)
_COLOUR = [LETTERS.index(LETTER[c]) for c in CLASSES[:6]]


def look(t: float, corners: np.ndarray, use: np.ndarray, probs: np.ndarray):
    """The whole reading of one frame, sure or not, for the search through every frame (vision.wholesolve)."""
    from ..vision.wholesolve import from_chances

    c, known = np.zeros((54, 6)), np.zeros(54)
    c[np.arange(27)[:, None], _COLOUR] = probs[:, :6]
    known[:27] = np.repeat(use, 9)
    return from_chances(t, hold_matrix(corners), c, known)


def observation(t: float, labels: str, rot: np.ndarray) -> Observation:
    faces = {}
    for i, f in enumerate(FACES):
        s = labels[i * 9 : i * 9 + 9]
        if s != "?" * 9:
            faces[f] = ([HEX.get(ch, GREY) for ch in s], [ch != "?" for ch in s])
    front = faces.get("F", ([GREY] * 9, [False] * 9))
    return Observation(round(t, 3), front[0], front[1], faces=faces, rotation=rot.round(4).tolist(), labels=labels)


def _crop(gray: np.ndarray, box) -> np.ndarray:
    cx, cy, side = box
    h, w = gray.shape
    x0, x1 = int(max(0, cx - side / 2)), int(min(w, cx + side / 2))
    y0, y1 = int(max(0, cy - side / 2)), int(min(h, cy + side / 2))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return np.zeros((64, 64), np.int16)
    return cv2.resize(gray[y0:y1, x0:x1], (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16)


def scan(path: str, progress: Callable[[float], None] | None = None, start: float | None = None, end: float | None = None) -> tuple[VideoScan, list[float], list]:
    """Read every frame of the marked solve (and a moment round it).  Returns the readings, and per
    frame how much the picture of the cube itself changed (0 outside the part read), and every reading
    in full (``look``)."""
    cap = _open(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1 <= fps <= 480):
        fps = 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    i0, i1 = 0, int(MAX_SECONDS * fps)
    if start is not None and end is not None and total:
        i0, i1 = max(0, int((start - LEAD) * fps)), min(total, int((end + TAIL) * fps) + 1)
        if i1 - i0 < 10:
            i0, i1 = 0, int(MAX_SECONDS * fps)
    i1 = min(i1, i0 + int(MAX_SECONDS * fps))
    if i0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    want = max(1, (min(i1, total) if total else i1) - i0)
    motion, cube_motion = [0.0] * i0, [0.0] * i0
    obs: list[Observation] = []
    looks: list = []
    box = prev = small = None
    with _LOCK:
        reader = Reader()
        for i in range(i0, i1):
            ok, f = cap.read()
            if not ok:
                break
            s = _small_gray(f)
            motion.append(0.0 if small is None else float(np.mean(np.abs(s - small))))
            small = s
            r = reader.read(f)
            if r is not None:
                lo, hi = r[0].min(0), r[0].max(0)
                box = (*((lo + hi) / 2), 1.2 * float((hi - lo).max()))
            g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            cube_motion.append(0.0 if prev is None or box is None else float(np.mean(np.abs(_crop(g, box) - _crop(prev, box)))))
            prev = g
            if r is not None:
                looks.append(look(i / fps, r[0], r[1], r[2]))
                lab = labels_from(r[2], r[1])
                if 54 - lab.count("?") >= 3:
                    obs.append(observation(i / fps, *as_held(lab, hold_matrix(r[0]))))
            if progress and i % 20 == 0:
                progress(min(1.0, (i - i0) / want))
    cap.release()
    read_to = len(motion)
    if read_to - i0 < 10:
        raise VideoError("That video is too short or can't be read. Use an MP4, MOV or WebM file.")
    n = max(read_to, total)
    motion += [0.0] * (n - read_to)
    cube_motion += [0.0] * (n - read_to)
    return VideoScan(fps, n / fps, width, height, n, obs, [round(x, 2) for x in motion]), cube_motion, looks

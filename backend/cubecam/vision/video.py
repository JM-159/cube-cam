"""Read a solve video into observations: at moments when the cube is still, the nine colours of
the face turned towards the camera.

Two passes over the file (with the solve marked, over that part only): the first measures how
much each frame differs from the one before (movement), the second reads the faces on the still
frames only, because frames taken mid-turn are blurred and show a layer half-way round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .faces import prepare, read_face, read_top

MAX_SECONDS = 180
READ_WIDTH = 1920   # wider frames are shrunk before reading: as accurate, and 4K reads ~4x slower
LEAD = 1.5          # seconds read before a marked solve start (the scrambled cube, for its colours)
TAIL = 0.5          # ...and after the marked end


@dataclass
class Observation:
    t: float
    colors: list[str]  # 9 x "#rrggbb", row by row as the camera sees the face
    seen: list[bool]   # a sticker shape was found in that cell (not hidden by a hand)
    top: list[str] | None = None        # the top face, U-face order, when it could be read
    top_seen: list[bool] | None = None
    # with the sticker model: every face read, by name as the cube is held -> (colours, seen)
    faces: dict[str, tuple[list[str], list[bool]]] | None = None
    rotation: list[list[float]] | None = None  # the cube's orientation (held cube -> camera), 3 x 3
    odd: int = 0  # stickers pointing between face directions (a layer mid-turn)
    labels: str | None = None  # the 54 colours by letter, when the reader names them itself (cubecheck.py)


@dataclass
class VideoScan:
    fps: float
    duration: float
    width: int
    height: int
    frames: int
    observations: list[Observation]
    motion: list[float]  # per frame, for the timeline
    warnings: list[str] = field(default_factory=list)


class VideoError(ValueError):
    pass


def _open(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise VideoError("Cube Cam can't open that video. Use an MP4, MOV or WebM file.")
    return cap


def _small_gray(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    s = 160 / w
    g = cv2.cvtColor(cv2.resize(frame, (160, max(1, round(h * s))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (3, 3), 0).astype(np.int16)


def motion_map(change: np.ndarray | None, frames: int) -> np.ndarray | None:
    """Where the picture changes during the part read, 0-1 (1 = the most), blurred: the hands and
    the cube.  None when nothing moves enough to tell (or the camera itself moves everywhere)."""
    if change is None or frames < 10:
        return None
    m = cv2.GaussianBlur(change / frames, (0, 0), 4)
    top = float(np.percentile(m, 99))
    if top < 1.0:  # a few grey levels at most: noise
        return None
    m = np.clip(m / top, 0, 1)
    if float(np.mean(m > 0.3)) > 0.8:  # changes everywhere (a moving camera): no help
        return None
    return m


def scan_video(
    path: str,
    progress: Callable[[float], None] | None = None,
    method: str = "auto",
    start: float | None = None,
    end: float | None = None,
    every: bool = False,
) -> VideoScan:
    """``method``: "model" (sticker model, every visible face), "classic" (front + top face
    from shapes), or "auto" (the model when it has been trained).  ``start``/``end``: the solve
    as the person marked it (seconds); only that part (plus a moment before it) is read.
    ``every``: read the frames where the picture moves too (the sticker model only): more readings,
    some of them wrong, which is what guessing the moves needs (decode.py)."""
    from ..tracking import detect

    use_model = method == "model" or (method == "auto" and detect.available())
    cap = _open(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1 <= fps <= 480):
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(MAX_SECONDS * fps)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # With the solve marked, only that part (and a moment before/after) is decoded, in both
    # passes, by seeking to it: the rest of the file is never read.
    marked = start is not None and end is not None and n_total > 0
    i_from = max(0, int((start - LEAD) * fps)) if marked else 0
    i_to = min(n_total, int((end + TAIL) * fps) + 1) if marked else max_frames
    if marked and i_to - i_from < 10:
        marked, i_from, i_to = False, 0, max_frames
    i_to = min(i_to, i_from + max_frames)

    # pass 1: movement (frames outside the read part stay 0)
    motion: list[float] = [0.0] * i_from
    if i_from:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i_from)
    prev = None
    change = None  # per pixel (160 wide): how much the picture changes, added up
    total = max(1, i_to - i_from)
    while len(motion) < i_to:
        ok, frame = cap.read()
        if not ok:
            break
        g = _small_gray(frame)
        if prev is None:
            motion.append(0.0)
        else:
            d = np.abs(g - prev)
            motion.append(float(np.mean(d)))
            change = d.astype(np.float32) if change is None else change + d
        prev = g
        if progress and len(motion) % 30 == 0:
            progress(0.15 * min(1.0, (len(motion) - i_from) / total))
    cap.release()
    read_to = len(motion)
    n = max(read_to, n_total) if marked else read_to
    if read_to - i_from < 10:
        raise VideoError("That video is too short or can't be read. Use an MP4, MOV or WebM file.")
    warnings: list[str] = []
    if read_to - i_from >= max_frames:
        warnings.append(f"Only {MAX_SECONDS // 60} minutes were read.")
    motion[i_from] = motion[min(i_from + 1, read_to - 1)]
    motion += [0.0] * (n - read_to)
    i_to = read_to

    # Read only frames where the picture is nearly still: mid-turn frames show a layer (or
    # the whole cube) half-way round and give wrong readings.
    m = np.array(motion)
    part = m[i_from:i_to]
    low = float(np.mean(np.sort(part)[: max(3, len(part) // 5)]))
    thr = low * 1.8 + 1.0
    still = np.append(m[1:], m[-1]) <= thr  # this frame matches the next one: at rest

    if every and use_model:
        still[:] = True

    mmap = motion_map(change, read_to - i_from)

    # pass 2: read the front face
    cap = _open(path)
    if i_from:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i_from)
    obs: list[Observation] = []
    want = int(still[i_from:i_to].sum())
    done = 0
    last: tuple[float, float] | None = None
    hint = None
    for i in range(i_from, i_to):
        ok, frame = cap.read()
        if not ok:
            break
        if not still[i]:
            continue
        if frame.shape[1] > READ_WIDTH:
            frame = cv2.resize(frame, (READ_WIDTH, round(frame.shape[0] * READ_WIDTH / frame.shape[1])), interpolation=cv2.INTER_AREA)
        if use_model:
            faces, hint, rot, odd = detect.read_faces(frame, hint, with_rotation=True, motion=mmap)
            done += 1
            if progress and done % 10 == 0:
                progress(0.15 + 0.75 * done / max(1, want))
            if faces:
                f = faces.get("F", (["#808080"] * 9, [False] * 9))
                obs.append(Observation(round(i / fps, 3), f[0], f[1], faces=faces, rotation=None if rot is None else rot.round(4).tolist(), odd=odd))
            continue
        img = prepare(frame)
        r = read_face(img, guide=False, prefer=last)
        done += 1
        if progress and done % 10 == 0:
            progress(0.15 + 0.75 * done / max(1, want))
        if r is not None:
            cx = sum(p[0] for c in r.cells for p in c) / 36 / r.width
            cy = sum(p[1] for c in r.cells for p in c) / 36 / r.height
            last = (cx, cy)
            top = read_top(img, r.cells)
            obs.append(Observation(round(i / fps, 3), r.colors, r.seen, top[0] if top else None, top[1] if top else None))
    cap.release()
    if len(obs) < 5:
        warnings.append(
            "The cube's front face was hard to find in this video. Film it from the front, with the face "
            "large in the picture and evenly lit."
        )
    return VideoScan(fps, n / fps, width, height, n, obs, [round(x, 2) for x in motion], warnings)

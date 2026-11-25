"""Read a solve video into observations: at moments when the cube is still, the nine colours of
the face turned towards the camera.

Two passes over the file: the first measures how much each frame differs from the one
before (movement), the second reads the front face on the still frames only, because frames
taken mid-turn are blurred and show a layer half-way round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .faces import prepare, read_face, read_top

MAX_SECONDS = 180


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


def scan_video(path: str, progress: Callable[[float], None] | None = None, method: str = "auto") -> VideoScan:
    """``method``: "model" (sticker model, every visible face), "classic" (front + top face
    from shapes), or "auto" (the model when it has been trained)."""
    from ..tracking import detect

    use_model = method == "model" or (method == "auto" and detect.available())
    cap = _open(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1 <= fps <= 480):
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(MAX_SECONDS * fps)

    # pass 1: movement
    motion: list[float] = []
    prev = None
    while len(motion) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        g = _small_gray(frame)
        motion.append(0.0 if prev is None else float(np.mean(np.abs(g - prev))))
        prev = g
        if progress and len(motion) % 30 == 0:
            progress(0.15 * min(1.0, len(motion) / max(1, cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames)))
    cap.release()
    n = len(motion)
    if n < 10:
        raise VideoError("That video is too short or can't be read. Use an MP4, MOV or WebM file.")
    warnings: list[str] = []
    if n >= max_frames:
        warnings.append(f"Only the first {MAX_SECONDS // 60} minutes were read.")
    if len(motion) > 1:
        motion[0] = motion[1]

    # Read only frames where the picture is nearly still: mid-turn frames show a layer (or
    # the whole cube) half-way round and give wrong readings.
    m = np.array(motion)
    low = float(np.mean(np.sort(m)[: max(3, n // 5)]))
    thr = low * 1.8 + 1.0
    still = np.append(m[1:], m[-1]) <= thr  # this frame matches the next one: at rest

    # pass 2: read the front face
    cap = _open(path)
    obs: list[Observation] = []
    want = int(still.sum())
    done = 0
    last: tuple[float, float] | None = None
    hint = None
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        if not still[i]:
            continue
        if use_model:
            faces, hint, rot, odd = detect.read_faces(frame, hint, with_rotation=True)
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

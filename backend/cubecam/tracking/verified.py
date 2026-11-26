"""Make training labels from real solve videos, checked against the moves the person typed.

Self-made labels (pseudo.py) only repeat what the model already thinks, mistakes included.
Here every frame is also checked against the true cube: the typed solve is timed from the
video (vision/align.py), so the cube's real colours are known at every moment.  A face found
by the model becomes a label only when the colours read on it match the true cube; the 3x3
grid then fills in the stickers the model missed on that face.

    python -m cubecam.tracking.verified cases.json --out data/pseudo/verified.npz

``cases.json``: [{"video": "...mp4", "scramble": "...", "solution": "..."}, ...]
The crops are pictures of the person's room and stay on this computer (data/pseudo is
git-ignored).
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from ..cube.model import SOLVED_COLORS, Cube
from ..cube.notation import parse
from ..vision.align import align
from ..vision.faces import _hex, _sample
from ..vision.tracker import FACES, LETTERS, _rotations, colour_costs
from ..vision.video import Observation, scan_video
from . import detect
from .faces3d import assemble
from .pseudo import _grid_fit

PER_SECOND = 20      # frames looked at per second of video
MIN_SEEN = 6         # stickers a frame must show for its colours to pin down the cube
MAX_WRONG = 1        # stickers allowed to disagree with the true cube in the whole frame
FACE_MIN = 5         # stickers a face needs to become a label
MAX_GAP_MOVES = 6    # frames between readings that this many moves apart are too uncertain


def _states(scramble: str, solution: str) -> np.ndarray:
    solution = " ".join(line.split("//")[0] for line in solution.splitlines())
    cube = Cube(SOLVED_COLORS).move(parse(scramble))
    out = [cube]
    for m in parse(solution):
        out.append(out[-1].move([m]))
    return np.array([[LETTERS.index(ch) for ch in c.s] for c in out])


def _candidates(t: float, path: list[tuple[float, float, int]]) -> list[int] | None:
    """Moves done by time t: every count between the readings around t."""
    before = [k for t0, _, k in path if t0 <= t]
    after = [k for t0, _, k in path if t0 >= t]
    lo = before[-1] if before else 0
    hi = after[0] if after else (before[-1] if before else 0)
    if hi < lo or hi - lo > MAX_GAP_MOVES:
        return None
    return list(range(lo, hi + 1))


def video_labels(video: str, scramble: str, solution: str, scan=None, log=print):
    if scan is None:
        scan = scan_video(video, method="model")
    a = align(scramble, solution, scan.observations, scan.duration)
    S = _states(scramble, solution)
    _, R, _ = _rotations()
    start = "".join(LETTERS[i] for i in S[0])

    # pass 1: every few frames, what the model finds
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps / PER_SECOND)))
    found = []  # (t, frame, xy, n, hint, faces, Observation)
    hint = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            xy, n, s, hint = detect.find_stickers(frame, hint)
            if hint is not None and len(xy) >= FACE_MIN:
                faces, _ = assemble(xy, n, s, size=frame.shape[1::-1])
                read = {}
                for name, fs in faces.items():
                    cols, seen = [], []
                    for k in range(9):
                        if fs.seen[k]:
                            rgb, glare = _sample(frame, float(fs.xy[k, 0]), float(fs.xy[k, 1]), max(1.0, 0.22 * fs.pitch))
                            cols.append(_hex(rgb))
                            seen.append(glare < 0.3 and not detect._skin(rgb))
                        else:
                            cols.append("#808080")
                            seen.append(False)
                    read[name] = (cols, seen)
                if read:
                    found.append((i / fps, frame, xy, n, hint, faces, Observation(i / fps, *read.get("F", (["#808080"] * 9, [False] * 9)), faces=read)))
        i += 1
    cap.release()
    if not found:
        return []

    # colours as letters, with the colour references of the whole video
    views = colour_costs([f[-1] for f in found], False, start, merge=False)

    out = []
    stats = {"frames": len(found), "pinned": 0, "faces": 0}
    for (t, frame, xy, n, hint, faces, _), v in zip(found, views):
        cand = _candidates(t, a.path or [])
        if cand is None:
            continue
        seen = np.array([c != "?" for c in v.labels])
        if seen.sum() < MIN_SEEN:
            continue
        idx = np.nonzero(seen)[0]
        lab = np.array([LETTERS.index(v.labels[j]) for j in idx])
        best = None
        for k in cand:
            wrong = (S[k][R[:, idx]] != lab[None, :]).sum(axis=1)  # per hold
            r = int(wrong.argmin())
            if best is None or wrong[r] < best[0]:
                best = (int(wrong[r]), k, r)
        if best[0] > MAX_WRONG:
            continue
        _, k, r = best
        truth = S[k][R[r]]
        stats["pinned"] += 1
        pos, nrm = [], []
        H, W = frame.shape[:2]
        hsv = None
        for name, fs in faces.items():
            base = FACES.index(name) * 9
            cells = [base + q for q in range(9) if seen[base + q]]
            if len(cells) < FACE_MIN:
                continue
            if any(truth[c] != LETTERS.index(v.labels[c]) for c in cells):
                continue
            fit = _grid_fit(fs)
            if fit is None or fit[1] > 0.25:
                continue
            full, _ = fit
            near = [int(np.argmin(np.hypot(xy[:, 0] - fs.xy[q, 0], xy[:, 1] - fs.xy[q, 1]))) for q in range(9) if fs.seen[q]]
            fn = n[near].mean(axis=0)
            fn /= np.linalg.norm(fn)
            for q in range(9):
                if not fs.seen[q]:
                    # a slot the model missed: skip it if the grid puts it far from the face's
                    # stickers (a poor fit), or if a finger covers it
                    gap = np.hypot(*(fs.xy[np.asarray(fs.seen, bool)] - full[q]).T).min()
                    if gap > 1.6 * fs.pitch:
                        continue
                    if hsv is None:
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    x, y = int(np.clip(full[q][0], 0, W - 1)), int(np.clip(full[q][1], 0, H - 1))
                    rr = max(1, int(0.2 * fs.pitch))
                    patch = hsv[max(0, y - rr) : y + rr + 1, max(0, x - rr) : x + rr + 1].reshape(-1, 3)
                    h_, s_, v_ = np.median(patch, axis=0)
                    if (h_ <= 20 or h_ >= 170) and 30 <= s_ <= 175 and v_ > 70:
                        continue
                pos.append(full[q])
                nrm.append(fn)
            stats["faces"] += 1
        if len(pos) < FACE_MIN:
            continue
        cx, cy, side = hint
        crop, x0, y0, sc = detect._square(frame, cx, cy, side)
        P = (np.array(pos) - [x0, y0]) * sc
        inside = (P[:, 0] >= 0) & (P[:, 0] < detect.SIZE) & (P[:, 1] >= 0) & (P[:, 1] < detect.SIZE)
        if inside.sum() < FACE_MIN:
            continue
        allp = (xy - [x0, y0]) * sc
        lo = np.minimum(allp.min(axis=0), P.min(axis=0))
        hi = np.maximum(allp.max(axis=0), P.max(axis=0))
        pad = 0.25 * (hi - lo).max()
        box = np.array([lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad])
        out.append((crop, P[inside], np.array(nrm)[inside], box))
    log(f"{os.path.basename(video)}: {stats['frames']} frames with stickers, {stats['pinned']} match the true cube, {len(out)} labelled ({stats['faces']} faces)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "pseudo", "verified.npz"))
    args = ap.parse_args()
    labels = []
    for c in json.load(open(args.cases)):
        labels += video_labels(c["video"], c["scramble"], c["solution"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        crops=np.array([c for c, *_ in labels]),
        pts=np.array([p for _, p, _, _ in labels] + [None], dtype=object)[:-1],
        nrms=np.array([q for _, _, q, _ in labels] + [None], dtype=object)[:-1],
        boxes=np.array([b for *_, b in labels]),
    )
    print("saved", len(labels), "frames to", os.path.abspath(args.out))


if __name__ == "__main__":
    main()

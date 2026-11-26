"""Make training labels from real solve videos, checked against the moves the person typed.

Self-made labels (pseudo.py) only repeat what the model already thinks, mistakes included.
Here every frame is also checked against the true cube: the typed solve is timed from the
video (vision/align.py), so the cube's real colours are known at every moment.  A face found
by the model becomes a label only when the colours read on it match the true cube; the 3x3
grid then fills in the stickers the model missed on that face.

With ``--fill``, frames the model missed (blur, fingers, steep angles) get labels too: the
stickers of each checked frame are followed frame by frame (optical flow) into the frames
around it.  A followed point is kept only if following it back returns to where it started,
and, where a checked frame before and one after both reach a frame, only where they agree.

    python -m cubecam.tracking.verified cases.json --fill --out data/pseudo/verified.npz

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

FILL_REACH = 12      # frames a checked frame's stickers are followed forwards and backwards
FILL_ALONE = 6       # ...and how far one side alone is trusted (both sides must agree further out)
FB_ERROR = 0.8       # pixels (half size) a point may miss by when followed back again
AGREE = 0.35         # sticker steps two sides' points may differ by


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


def _pitch(P: np.ndarray) -> float:
    if len(P) < 2:
        return 10.0
    d = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(len(P)) * 1e9
    return float(np.median(d.min(axis=1)))


def _check(found, a, S, R, views):
    """Checked frames: frame index -> (sticker positions, face directions, model points, hint)."""
    anchors = {}
    stats = {"frames": len(found), "pinned": 0}
    for (i, _, xy, n, hint, faces, _), v in zip(found, views):
        cand = _candidates(v.t0, a.path or [])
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
                    # stickers (a poor fit); fingers are dropped in _label
                    gap = np.hypot(*(fs.xy[np.asarray(fs.seen, bool)] - full[q]).T).min()
                    if gap > 1.6 * fs.pitch:
                        continue
                pos.append(full[q])
                nrm.append(fn)
        if len(pos) >= FACE_MIN:
            anchors[i] = (np.array(pos, float), np.array(nrm, float), xy, hint)
    return anchors, stats


def _follow(grays, i0, P, direction):
    """Follow points from frame i0 frame by frame: {frame: (points, still-followed mask)}."""
    out = {}
    pts = (P / 2).astype(np.float32).reshape(-1, 1, 2)
    ok = np.ones(len(P), bool)
    i = i0
    for _ in range(FILL_REACH):
        j = i + direction
        if j < 0 or j >= len(grays):
            break
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(grays[i], grays[j], pts, None, winSize=(21, 21), maxLevel=3)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(grays[j], grays[i], nxt, None, winSize=(21, 21), maxLevel=3)
        err = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
        ok &= (st.ravel() == 1) & (st2.ravel() == 1) & (err < FB_ERROR)
        if ok.sum() < FACE_MIN:
            break
        pts = nxt
        i = j
        out[j] = (pts.reshape(-1, 2) * 2, ok.copy())
    return out


def _fill(anchors, grays, targets):
    """Labels for frames around checked ones, by following their stickers.  Also returns how
    far followed points land from the next checked frame's own labels (in sticker steps)."""
    reach: dict[int, list] = {}
    errs = []
    for i0, (P, N, _, hint) in anchors.items():
        pitch = _pitch(P)
        for direction in (1, -1):
            for j, (Q, ok) in _follow(grays, i0, P, direction).items():
                if j in anchors and direction == 1:
                    B = anchors[j][0]
                    for q in Q[ok]:
                        d = np.hypot(*(B - q).T).min() / pitch
                        if d < 1.0:
                            errs.append(d)
                if j in targets:
                    shift = Q[ok].mean(axis=0) - P[ok].mean(axis=0)
                    reach.setdefault(j, []).append((abs(j - i0), direction, Q[ok], N[ok], hint, pitch, shift))
    filled = {}
    for j, got in reach.items():
        before = min((g for g in got if g[1] == 1), key=lambda g: g[0], default=None)
        after = min((g for g in got if g[1] == -1), key=lambda g: g[0], default=None)
        if before and after:
            A, B = before, after
            pitch = min(A[5], B[5])
            d = np.linalg.norm(A[2][:, None] - B[2][None], axis=2)
            pts, nrm = [], []
            for ai in range(len(A[2])):
                bi = int(d[ai].argmin())
                if d[ai, bi] < AGREE * pitch:
                    pts.append((A[2][ai] + B[2][bi]) / 2)
                    nrm.append(A[3][ai] if A[0] <= B[0] else B[3][bi])
            near = A if A[0] <= B[0] else B
            if len(pts) >= FACE_MIN:
                filled[j] = (np.array(pts), np.array(nrm), near[4], near[6])
                continue
        one = min((g for g in (before, after) if g), key=lambda g: g[0])
        if one[0] <= FILL_ALONE and len(one[2]) >= FACE_MIN:
            filled[j] = (one[2], one[3], one[4], one[6])
    return filled, np.array(errs)


def _label(frame, pos, nrm, hint, xy=None):
    """(crop, points in crop, face directions, cube area box) or None."""
    cx, cy, side = hint
    crop, x0, y0, sc = detect._square(frame, cx, cy, side)
    P = (np.asarray(pos, float) - [x0, y0]) * sc
    keep = (P[:, 0] >= 0) & (P[:, 0] < detect.SIZE) & (P[:, 1] >= 0) & (P[:, 1] < detect.SIZE)
    # drop points a finger covers
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    rr = max(1, int(0.2 * _pitch(P)))
    for q in np.nonzero(keep)[0]:
        x, y = int(P[q, 0]), int(P[q, 1])
        patch = hsv[max(0, y - rr) : y + rr + 1, max(0, x - rr) : x + rr + 1].reshape(-1, 3)
        h_, s_, v_ = np.median(patch, axis=0)
        if (h_ <= 20 or h_ >= 170) and 30 <= s_ <= 175 and v_ > 70:
            keep[q] = False
    if keep.sum() < FACE_MIN:
        return None
    allp = P[keep] if xy is None or not len(xy) else np.vstack([P[keep], (xy - [x0, y0]) * sc])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    pad = 0.25 * (hi - lo).max()
    box = np.array([lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad])  # unlabelled parts inside are ignored
    return crop, P[keep], np.asarray(nrm)[keep], box


def video_labels(video: str, scramble: str, solution: str, scan=None, fill: bool = False, log=print):
    """Checked labels for one video (and, with ``fill``, labels for the frames around them)."""
    if scan is None:
        scan = scan_video(video, method="model")
    a = align(scramble, solution, scan.observations, scan.duration, scan.motion, scan.fps)
    S = _states(scramble, solution)
    _, R, _ = _rotations()
    start = "".join(LETTERS[i] for i in S[0])

    # pass 1: every few frames, what the model finds (and small grey frames for following)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps / PER_SECOND)))
    found = []  # (frame index, frame, xy, n, hint, faces, Observation)
    grays = []
    hint = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fill:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            grays.append(cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA))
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
                    found.append((i, frame, xy, n, hint, faces, Observation(i / fps, *read.get("F", (["#808080"] * 9, [False] * 9)), faces=read)))
        i += 1
    cap.release()
    n_frames = i
    if not found:
        return []

    # colours as letters, with the colour references of the whole video
    views = colour_costs([f[-1] for f in found], False, start, merge=False)
    anchors, stats = _check(found, a, S, R, views)
    frames = {f[0]: f[1] for f in found}

    out = []
    for i0, (P, N, xy, hint) in anchors.items():
        lab = _label(frames[i0], P, N, hint, xy)
        if lab:
            out.append(lab)
    msg = f"{os.path.basename(video)}: {stats['frames']} frames with stickers, {stats['pinned']} match the true cube, {len(out)} labelled"
    if fill:
        targets = {j for j in range(0, n_frames, step) if j not in anchors}
        filled, errs = _fill(anchors, grays, targets)
        need = set(filled)
        cap = cv2.VideoCapture(video)
        j = extra = 0
        while need:
            ok, frame = cap.read()
            if not ok:
                break
            if j in need:
                P, N, (cx, cy, side), shift = filled[j]
                lab = _label(frame, P, N, (cx + shift[0], cy + shift[1], side))
                if lab:
                    out.append(lab)
                    extra += 1
                need.discard(j)
            j += 1
        cap.release()
        msg += f"; filled {extra} more"
        if len(errs):
            msg += f" (followed points land {np.median(errs):.2f} sticker steps from the next checked frame's; {np.mean(errs > AGREE):.0%} further than {AGREE})"
    log(msg)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--fill", action="store_true", help="also label frames around the checked ones")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "pseudo", "verified.npz"))
    args = ap.parse_args()
    labels = []
    for c in json.load(open(args.cases)):
        labels += video_labels(c["video"], c["scramble"], c["solution"], fill=args.fill)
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

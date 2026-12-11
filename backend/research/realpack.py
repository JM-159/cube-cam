"""Real solves for training the turn model on Kaggle (the user agreed on 2026-12-10 to upload these):
only the 128x128 crop that follows the cube (cube, fingers, a little skin behind it; never full frames
or the room) and per-frame move labels.  Same layout as synthpack.py, so train_videomae.py reads both.

Labels: the typed moves placed in time by the app (cubecam.vision.align on the cached readings
scan_<n>_1080p.pkl).  Those times are estimates, so a move is labelled +-0.07 s around its time, and
the frames from 0.07 to 0.2 s either side are left unlabelled (-100, out of the loss) rather than
called "no turn".

    .venv/Scripts/python research/realpack.py <out> [samples...]
Writes <out>/crops/sample_<n>_crop.mp4, <out>/labels.json, <out>/sheet_<n>.jpg (to check by eye).
"""

from __future__ import annotations

import glob
import json
import os
import pickle
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "kaggle"))

from cases import CASES  # noqa: E402
from cubecam.cube.model import split_move  # noqa: E402
from cubecam.vision.align import align  # noqa: E402
from evalturns import SV, crops, typed  # noqa: E402
from harness import SCANS  # noqa: E402
from train_turns import CLASSES  # noqa: E402

POWER = {1: "", 3: "'", 2: "2"}
CORE, BAND = 0.07, 0.2


def readings(n: int, video: str, t0: float, t1: float, out: str):
    """The app's readings: the cached full-video ones, else read the marked solve now (cached in out)."""
    p = f"{SCANS}/scan_{n}_1080p.pkl"
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    p = os.path.join(out, f"scan_{n}.pkl")
    if not os.path.exists(p):
        from cubecam.vision.video import scan_video
        print(n, "reading the solve with the app...", flush=True)
        pickle.dump(scan_video(video, method="model", start=t0, end=t1), open(p, "wb"))
    return pickle.load(open(p, "rb"))


def labels(n: int, T: int, start: float, fps: float, scan) -> tuple[np.ndarray, list]:
    c = CASES[n]
    a = align(c["scramble"], " ".join(m for _, m in c["steps"]), scan.observations, scan.duration, scan.motion, scan.fps)
    y = np.zeros(T, np.int64)
    fr = lambda t: int(round((t - start) * fps))  # noqa: E731
    for m in a.moves:  # unsure band first, then the moves over it
        y[max(0, fr(m.t - BAND)):max(0, min(T, fr(m.t + BAND) + 1))] = -100
    for m in a.moves:
        base, p = split_move(m.move)
        y[max(0, fr(m.t - CORE)):max(0, min(T, fr(m.t + CORE) + 1))] = CLASSES.index(base + POWER[p])
    return y, [(m.move, m.t) for m in a.moves]


def main(out: str, samples: list[int]) -> None:
    os.makedirs(os.path.join(out, "crops"), exist_ok=True)
    win = json.load(open(os.path.join(SCANS, "windows.json")))
    lab = {}
    for n in samples:
        vids = glob.glob(f"{SV}/1080p_app/sample-{n}_*.mp4")
        if not vids or str(n) not in win:
            print("skip", n)
            continue
        t0, t1 = win[str(n)]
        scan = readings(n, vids[0], t0, t1, out)
        v, fps = crops(vids[0], t0, t1)
        start = int(max(0, t0 - 0.3) * fps) / fps          # time of the first crop (as evalturns.crops)
        y, moves = labels(n, len(v), start, fps, scan)
        name = f"sample_{n}"
        w = cv2.VideoWriter(os.path.join(out, "crops", name + "_crop.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (128, 128))
        for f in v:
            w.write(f)
        w.release()
        lab[name] = {"fps": round(fps, 3), "y": y.tolist(), "moves": typed(n)}
        turns = int(((y[1:] > 0) & (y[1:] != y[:-1])).sum() + (y[0] > 0))
        print(n, f"{len(v)} frames at {fps:.1f} fps, {len(moves)} typed moves, {turns} labelled runs,"
                 f" {(y > 0).mean():.0%} turning, {(y < 0).mean():.0%} unlabelled", flush=True)
        # a sheet to check by eye: 12 frames each labelled with its class
        idx = np.linspace(0, len(v) - 1, 12).astype(int)
        tiles = []
        for i in idx:
            t = v[i].copy()
            cv2.putText(t, CLASSES[y[i]] if y[i] >= 0 else "?", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles.append(t)
        cv2.imwrite(os.path.join(out, f"sheet_{n}.jpg"), np.hstack(tiles))
    json.dump(lab, open(os.path.join(out, "labels.json"), "w"))
    print("wrote", len(lab), "samples to", out)


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2:]] or [3, 4, 5, 6, 7, 8, 9, 10, 11])

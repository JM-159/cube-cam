"""Add a new sample to the research data after newsample.py: its marked window (windows.json), its
cube-crop motion (cube_motion.pkl, same method as cubemotion.py) and its readings as scan_<n>.pkl in
the newsample run folder, so decoder.evaluate can run on it. Existing entries are never changed.

    .venv/Scripts/python research/addsample.py 9 "<run folder>"
"""

from __future__ import annotations

import glob
import json
import os
import pickle
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from cubemotion import crop  # noqa: E402
from harness import SCANS  # noqa: E402

import cubecam.tracking.detect as D  # noqa: E402
from cubecam.vision.video import READ_WIDTH  # noqa: E402


def cube_motion(path: str, t0: float, t1: float) -> dict:
    """Motion of a crop around the cube, every frame (0 outside the read part)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i0, i1 = max(0, int((t0 - 1.5) * fps)), min(n, int((t1 + 0.5) * fps) + 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    motion = np.zeros(n)
    hint = box = prev = None
    for i in range(i0, i1):
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] > READ_WIDTH:
            f = cv2.resize(f, (READ_WIDTH, round(f.shape[0] * READ_WIDTH / f.shape[1])), interpolation=cv2.INTER_AREA)
        if i % 3 == 0 or box is None:  # where the cube is (the reader's search area)
            _, _, _, h2 = D.find_stickers(f, hint)
            if h2:
                hint = h2
                box = (h2[0], h2[1], h2[2] * 0.8)
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if prev is not None and box is not None:
            motion[i] = float(np.mean(np.abs(crop(g, box) - crop(prev, box))))
        prev = g
    return {"fps": fps, "motion": motion}


def main(n: int, run: str) -> None:
    summary = json.load(open(os.path.join(run, "summary.json")))
    t0, t1 = summary["marked"]["start"], summary["marked"]["end"]
    wp = os.path.join(SCANS, "windows.json")
    win = json.load(open(wp))
    if str(n) not in win:
        win[str(n)] = [t0, t1]
        json.dump(win, open(wp, "w"), indent=1)
    cp = os.path.join(SCANS, "cube_motion.pkl")
    cm = pickle.load(open(cp, "rb"))
    if n not in cm:
        shutil.copy2(cp, cp + ".before_sample%d" % n)
        cm[n] = cube_motion(summary["copy"], t0, t1)
        pickle.dump(cm, open(cp, "wb"))
    shutil.copy2(os.path.join(run, "scan_marked.pkl"), os.path.join(run, f"scan_{n}.pkl"))
    print("window", win[str(n)], "cube motion frames", len(cm[n]["motion"]))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])

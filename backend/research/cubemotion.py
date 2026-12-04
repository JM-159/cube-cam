"""Step 3: motion measured on the cube, not the whole picture.

On sharp, wide videos the cube is a small part of a quiet picture, so whole-frame motion never
rises above the app's "still" threshold and every frame counts as still (mid-turn frames get
read). Here: per frame, the mean absolute change of a 64x64 grey crop around the cube (where the
sticker model last found it), against the previous frame's crop at the same place.

    .venv/Scripts/python research/cubemotion.py      # -> Sample Video/scans/cube_motion.pkl
"""

from __future__ import annotations

import glob
import os
import pickle
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from harness import SCANS, VIDEOS, SAMPLES  # noqa: E402


def crop(gray: np.ndarray, box) -> np.ndarray:
    cx, cy, side = box
    h, w = gray.shape
    half = side / 2
    x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
    y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return np.zeros((64, 64), np.int16)
    return cv2.resize(gray[y0:y1, x0:x1], (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16)


def build(videos: str = VIDEOS) -> str:
    det = pickle.load(open(os.path.join(SCANS, "detections_stickers.pkl"), "rb"))
    out = {}
    for n in SAMPLES:
        t = time.time()
        d = det[n]
        boxes = [(fr["i"], fr["hint"]) for fr in d["frames"] if fr["hint"] is not None]
        if not boxes:
            continue
        idx = np.array([i for i, _ in boxes])
        med = tuple(np.median(np.array([b for _, b in boxes]), axis=0))
        path = glob.glob(f"{videos}/sample-{n}_*.mp4")[0]
        cap = cv2.VideoCapture(path)
        motion = []
        prev_frame = None
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            j = int(np.searchsorted(idx, i))
            box = boxes[min(j, len(boxes) - 1)][1] if abs(idx[min(j, len(idx) - 1)] - i) < 30 else med
            box = (box[0], box[1], box[2] * 0.8)
            if prev_frame is None:
                motion.append(0.0)
            else:
                motion.append(float(np.mean(np.abs(crop(g, box) - crop(prev_frame, box)))))
            prev_frame = g
            i += 1
        cap.release()
        m = np.array(motion)
        out[n] = {"fps": d["fps"], "motion": m}
        lo, hi = d["window"]
        seg = m[int(lo * d["fps"]): int(hi * d["fps"])]
        print(f"sample {n}: {len(m)} frames, cube motion in solve: median {np.median(seg):.2f}, 90th pct {np.percentile(seg, 90):.2f}, max {seg.max():.1f} ({time.time()-t:.0f}s)", flush=True)
    dst = os.path.join(SCANS, "cube_motion.pkl")
    pickle.dump(out, open(dst, "wb"))
    print("saved", dst)
    return dst


if __name__ == "__main__":
    build()

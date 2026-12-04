"""Save the sticker model's raw detections for every frame the reader looks at (solve windows of
samples 3-8), so face builders can be compared offline in seconds.

    .venv/Scripts/python research/detcache.py            # -> Sample Video/scans/detections_<model>.pkl

Per frame: time, detected sticker middles (x, y), face directions, scores, the search area (hint),
frame size, and per detection the colour around it (radius ~0.22 sticker steps), its glare share
and whether it looks like skin (the same checks read_faces does).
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
from harness import SCANS, VIDEOS, SAMPLES, windows  # noqa: E402

import cubecam.tracking.detect as D  # noqa: E402
from cubecam.vision.faces import _sample  # noqa: E402
from cubecam.vision.video import LEAD, READ_WIDTH, TAIL, _small_gray  # noqa: E402


def still_mask(motion: np.ndarray, i_from: int, i_to: int) -> np.ndarray:
    part = motion[i_from:i_to]
    low = float(np.mean(np.sort(part)[: max(3, len(part) // 5)]))
    thr = low * 1.8 + 1.0
    return np.append(motion[1:], motion[-1]) <= thr


def build(model: str = "stickers.pt", videos: str = VIDEOS, suffix: str = "") -> str:
    D.MODEL_PATH = os.path.join(os.path.dirname(HERE), "data", "models", model)
    D._model.cache_clear()
    win = windows()
    out = {}
    for n in SAMPLES:
        t = time.time()
        path = glob.glob(f"{videos}/sample-{n}_*.mp4")[0]
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        # motion as the reader computes it
        motion, prev = [], None
        while True:
            ok, f = cap.read()
            if not ok:
                break
            g = _small_gray(f)
            motion.append(0.0 if prev is None else float(np.mean(np.abs(g - prev))))
            prev = g
        cap.release()
        motion[0] = motion[1]
        m = np.array(motion)
        t0, t1 = win[n]
        i_from, i_to = max(0, int((t0 - LEAD) * fps)), min(len(m), int((t1 + TAIL) * fps) + 1)
        still = still_mask(m, i_from, i_to)
        frames = []
        cap = cv2.VideoCapture(path)
        hint = None
        for i in range(i_to):
            ok, f = cap.read()
            if not ok:
                break
            if i < i_from or not still[i]:
                continue
            if f.shape[1] > READ_WIDTH:
                f = cv2.resize(f, (READ_WIDTH, round(f.shape[0] * READ_WIDTH / f.shape[1])), interpolation=cv2.INTER_AREA)
            xy, nrm, s, new_hint = D.find_stickers(f, hint)
            rgb, glare, skin = [], [], []
            if len(xy):
                dd = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(xy)) * 1e9
                pitch = float(np.median(dd.min(axis=1))) if len(xy) > 1 else 20.0
                for x, y in xy:
                    c, gl = _sample(f, float(x), float(y), max(1.0, 0.22 * pitch))
                    rgb.append(c)
                    glare.append(gl)
                    skin.append(D._skin(c))
            frames.append({"i": i, "t": round(i / fps, 3), "xy": xy, "n": nrm, "s": s, "hint": hint, "size": f.shape[1::-1],
                           "rgb": np.array(rgb), "glare": np.array(glare), "skin": np.array(skin, bool)})
            hint = new_hint
        cap.release()
        out[n] = {"fps": fps, "window": (t0, t1), "frames": frames, "motion": m}
        print(f"sample {n}: {len(frames)} frames, {np.mean([len(fr['xy']) for fr in frames]):.1f} detections each ({time.time()-t:.0f}s)", flush=True)
    dst = os.path.join(SCANS, f"detections_{os.path.splitext(model)[0]}{suffix}.pkl")
    pickle.dump(out, open(dst, "wb"))
    print("saved", dst)
    return dst


if __name__ == "__main__":
    # detcache.py [model] [videos folder] [suffix]
    a = sys.argv[1:]
    build(a[0] if a else "stickers.pt", a[1] if len(a) > 1 else VIDEOS, a[2] if len(a) > 2 else "")

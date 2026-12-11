"""Stage B1 of PROMPT-hand-tracking.md: the app's own reader on every frame of the marked solves (the same
frames cubecheckrun.py reads), so the two can be compared frame by frame.

    .venv/Scripts/python research/b1app.py <times.json> <out dir> [samples...]

As cubecam.vision.video.scan_video reads (motion map, search area followed from frame to frame), but on
every frame; `still` marks the ones the app would read.  Writes <out dir>/sample_<n>.pkl: list of
{i, t, still, detected, faces, rotation, odd}.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cubecam.tracking.detect as D  # noqa: E402
from cubecam.vision.video import LEAD, TAIL, _small_gray, motion_map  # noqa: E402


def run(video: str, t0: float, t1: float) -> list[dict]:
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    i0, i1 = max(0, int((t0 - LEAD) * fps)), min(int(cap.get(7)), int((t1 + TAIL) * fps) + 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    m, prev, change = [], None, None
    for _ in range(i0, i1):
        ok, f = cap.read()
        if not ok:
            break
        g = _small_gray(f)
        if prev is None:
            m.append(0.0)
        else:
            d = np.abs(g - prev)
            m.append(float(np.mean(d)))
            change = d.astype(np.float32) if change is None else change + d
        prev = g
    m[0] = m[1]
    mm = np.array(m)
    thr = float(np.mean(np.sort(mm)[: max(3, len(mm) // 5)])) * 1.8 + 1.0
    still = np.append(mm[1:], mm[-1]) <= thr
    mmap = motion_map(change, len(m))

    found = [0]
    orig = D.find_stickers

    def find(*a, **k):
        r = orig(*a, **k)
        found[0] = len(r[0])
        return r

    D.find_stickers = find
    cap.release()
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    out, hint = [], None
    for k in range(len(m)):
        ok, f = cap.read()
        if not ok:
            break
        found[0] = 0
        faces, hint, rot, odd = D.read_faces(f, hint, with_rotation=True, motion=mmap)
        out.append({"i": i0 + k, "t": (i0 + k) / fps, "still": bool(still[k]), "detected": found[0], "faces": faces,
                    "rotation": None if rot is None else rot.round(4).tolist(), "odd": odd})
    D.find_stickers = orig
    return out


if __name__ == "__main__":
    info, dst = json.load(open(sys.argv[1])), sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for n in [int(x) for x in sys.argv[3:]] or sorted(int(k) for k in info):
        t = time.time()
        r = run(info[str(n)]["video"], *info[str(n)]["window"])
        pickle.dump(r, open(os.path.join(dst, f"sample_{n}.pkl"), "wb"))
        print(f"{n}: {len(r)} frames, still {np.mean([x['still'] for x in r]):.0%}, read {np.mean([bool(x['faces']) for x in r]):.0%}, {time.time() - t:.0f} s", flush=True)

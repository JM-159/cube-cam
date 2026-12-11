"""Stage A1 of PROMPT-hand-tracking.md: when each typed move happened, for the hand-tracking test.

The times are the app's own estimate (cubecam.vision.align places the typed moves in time from the
sticker readings and the motion), NOT ground truth. Run with the app's environment; the hand tracker
has its own (backend/.venv-hands, because mediapipe would replace the app's OpenCV).

    .venv/Scripts/python research/handtimes.py <out.json>
"""

from __future__ import annotations

import glob
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from addsample import cube_motion  # noqa: E402
from cases import CASES  # noqa: E402
from cubecam.vision.align import align  # noqa: E402
from harness import SCANS  # noqa: E402

SV = "D:/Claude/Cube Cam/Sample Video"


def main(out: str) -> None:
    win = json.load(open(f"{SCANS}/windows.json"))
    cmo = pickle.load(open(f"{SCANS}/cube_motion.pkl", "rb"))
    res = {}
    for n in range(3, 14):
        video = glob.glob(f"{SV}/1080p_app/sample-{n}_*.mp4")[0]
        p = f"{SCANS}/scan_{n}_1080p.pkl"
        if not os.path.exists(p):
            p = f"{SV}/synth/real_crops/scan_{n}.pkl"
        scan = pickle.load(open(p, "rb"))
        c = CASES[n]
        a = align(c["scramble"], " ".join(m for _, m in c["steps"]), scan.observations, scan.duration, scan.motion, scan.fps)
        cm = cmo[n] if n in cmo else cube_motion(video, *win[str(n)])
        res[n] = {"video": video, "window": win[str(n)], "moves": [[m.move, m.t, m.confidence] for m in a.moves],
                  "motion_fps": float(cm["fps"]), "motion": [round(float(x), 2) for x in cm["motion"]]}
        print(n, len(a.moves), "moves,", sum(m.confidence is not None for m in a.moves), "seen by the app", flush=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1])

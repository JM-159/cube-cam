"""Stage A1 of PROMPT-hand-tracking.md: the hand points drawn over 10 frames per sample (5 settled, 5
mid-turn, spread evenly through the solve, not picked by how they look), cropped to where things move.

    .venv-hands/Scripts/python research/handoverlay.py <times.json> <dir with sample_<n>.npz> <out dir>
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections as HC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from handstats import hands  # noqa: E402
from handtrack import moving_square  # noqa: E402

LINKS = [(c.start, c.end) for c in HC.HAND_CONNECTIONS]
COL = [(0, 160, 255), (255, 200, 0)]  # MediaPipe's Left orange, Right blue


def main(times: str, d: str, out: str) -> None:
    info = json.load(open(times))
    os.makedirs(out, exist_ok=True)
    for n in sorted(int(k) for k in info):
        z, i = np.load(os.path.join(d, f"sample_{n}.npz")), info[str(n)]
        F, P, _ = hands(z)
        t, (t0, t1) = z["t"], i["window"]
        turns = np.array([m[1] for m in i["moves"] if m[0][0] not in "xyz"])
        mid = np.abs(t[:, None] - turns[None]).min(1)
        ins = (t >= t0) & (t <= t1)
        pick = []
        for name, sel in (("settled", ins & (mid > 0.12)), ("midturn", ins & (mid <= 0.06))):
            k = np.nonzero(sel)[0]
            pick += [(int(k[int((q + 0.5) / 5 * len(k))]), name) for q in range(5)]
        x, y, s = moving_square(i["video"], int(z["first"]), int(z["first"]) + len(t))
        cap = cv2.VideoCapture(i["video"])
        tiles = []
        for k, name in sorted(pick):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(z["first"]) + k)
            ok, f = cap.read()
            for h in (0, 1):
                if F[k, h]:
                    p = P[k, h].astype(int)
                    for a, b in LINKS:
                        cv2.line(f, tuple(map(int, p[a])), tuple(map(int, p[b])), COL[h], 3, cv2.LINE_AA)
                    for q in p:
                        cv2.circle(f, tuple(map(int, q)), 5, (255, 255, 255), -1, cv2.LINE_AA)
            f = f[y:y + s, x:x + s]
            f = cv2.resize(f, (720, 720), interpolation=cv2.INTER_AREA)
            txt = f"sample {n}  {t[k]:.2f}s  {name}  " + ("both hands" if F[k].all() else "one hand" if F[k].any() else "no hand")
            cv2.rectangle(f, (0, 0), (720, 34), (0, 0, 0), -1)
            cv2.putText(f, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(out, f"sample_{n:02d}_{t[k]:06.2f}s_{name}.png"), f)
            tiles.append(cv2.resize(f, (300, 300), interpolation=cv2.INTER_AREA))
        cv2.imwrite(os.path.join(out, f"sheet_{n:02d}.jpg"), np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]))


if __name__ == "__main__":
    main(*sys.argv[1:4])

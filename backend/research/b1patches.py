"""B1: every sticker patch of the 50 spot-check frames as CubeCheck saw it, to count "covered" by eye.
    .venv/Scripts/python research/b1patches.py <times.json> <dir> <spot50 dir> <out dir>"""
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

times, d, spot, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
info = json.load(open(times))
FACE = {"U": (2, 3, 6, 1), "R": (6, 3, 4, 5), "F": (1, 6, 5, 0)}
to = np.float32([[0, 0], [71, 0], [71, 71], [0, 71]])
cov, col = [], []
for p in sorted(glob.glob(spot + "/sample_*.png")):
    s, k = map(int, re.match(r"sample_(\d+)_(\d+)", os.path.basename(p)).groups())
    z = np.load(f"{d}/cubecheck/sample_{s}.npz")
    cap = cv2.VideoCapture(info[str(s)]["video"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(z["i"][k]))
    f = cap.read()[1]
    for fi, q in enumerate(FACE.values()):
        if not z["face"][k][fi]:
            continue
        w = cv2.warpPerspective(f, cv2.getPerspectiveTransform(z["corners"][k][list(q)].astype(np.float32), to), (72, 72), borderMode=cv2.BORDER_REPLICATE)
        for j in range(9):
            y, x = divmod(j, 3)
            c = cv2.resize(w[24 * y:24 * y + 24, 24 * x:24 * x + 24], (62, 62), interpolation=cv2.INTER_CUBIC)
            c = cv2.copyMakeBorder(c, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
            (cov if z["probs"][k][fi * 9 + j].argmax() == 6 else col).append(c)
for name, L in (("covered", cov), ("colour", col)):
    n = 20
    print(name, len(L))
    for pg in range(0, len(L), n * 12):
        P = L[pg:pg + n * 12]
        P += [np.zeros_like(P[0])] * (-len(P) % n)
        rows = []
        for r in range(0, len(P), n):
            lab = np.zeros((64, 60, 3), np.uint8)
            cv2.putText(lab, str(pg + r), (2, 40), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
            rows.append(np.hstack([lab] + P[r:r + n]))
        cv2.imwrite(f"{out}/{name}_{pg // (n * 12)}.png", np.vstack(rows))

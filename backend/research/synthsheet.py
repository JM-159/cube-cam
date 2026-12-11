"""Contact sheet of a synthetic clip with its labels drawn on (each visible sticker's middle, in
its labelled colour), to check that labels and pictures agree.

    .venv/Scripts/python research/synthsheet.py <clip.mp4> [out.jpg]
"""

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cubecam.tracking.synth import BASE  # noqa: E402

path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else path.replace(".mp4", "_sheet.jpg")
lab = np.load(path.replace(".mp4", ".npz"))
meta = json.load(open(path.replace(".mp4", ".json")))
frames = []
cap = cv2.VideoCapture(path)
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
n = len(frames)
moving = np.nonzero(lab["move"][:n] >= 0)[0]
pick = list(np.linspace(0, n - 1, 6).astype(int)) + list(moving[np.linspace(0, len(moving) - 1, 6).astype(int)])
tiles = []
for fi in pick:
    f = frames[fi].copy()
    for i in np.nonzero(lab["visible"][fi])[0]:
        x, y = lab["xy"][fi, i].astype(float)
        col = BASE[lab["state"][fi, i].decode()][::-1]
        cv2.circle(f, (int(x), int(y)), 5, (0, 0, 0), -1)
        cv2.circle(f, (int(x), int(y)), 3, col, -1)
    m = int(lab["move"][fi])
    txt = f"f{fi} " + (f"{meta['moves'][m]['move']} {float(lab['frac'][fi]):.2f}" if m >= 0 else "-")
    cv2.putText(f, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(f, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    tiles.append(cv2.resize(f, (400, round(f.shape[0] * 400 / f.shape[1]))))
h = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(out, np.vstack(rows))
print(out)

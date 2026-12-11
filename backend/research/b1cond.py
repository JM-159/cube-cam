"""B1: CubeCheck's stickers by condition (blur, hands, light, angle, size).  One pass over the videos.

    .venv/Scripts/python research/b1cond.py <times.json> <dir> <hands dir with sample_<n>.npz>

Per frame a cube was read in: sharpness (variance of the Laplacian of the cube resized to 160 px), light (median
brightness V), saturation, size (px), thinnest usable face over the longest edge, share read "covered", and the
hand points (MediaPipe, stage A1) inside the cube's outline.  Saves <dir>/cond.npz.
"""
import json
import sys

import cv2
import numpy as np

times, d, hd = sys.argv[1:4]
info = json.load(open(times))
FACE = {"U": (2, 3, 6, 1), "R": (6, 3, 4, 5), "F": (1, 6, 5, 0)}
out = {k: [] for k in ("sample", "frame", "sharp", "light", "sat", "size", "thin", "covered", "nfaces")}
for s in range(3, 14):
    z = {k: v for k, v in np.load(f"{d}/cubecheck/sample_{s}.npz").items()}
    t0, t1 = info[str(s)]["window"]
    cap = cv2.VideoCapture(info[str(s)]["video"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(z["i"][0]))
    for k in range(len(z["i"])):
        ok, f = cap.read()
        if not ok:
            break
        if not z["found"][k] or not t0 <= z["t"][k] <= t1:
            continue
        c = z["corners"][k]
        x0, y0 = np.clip(c.min(0).astype(int), 0, None)
        x1, y1 = c.max(0).astype(int)
        g = f[y0:y1, x0:x1]
        if g.size == 0:
            continue
        g = cv2.resize(g, (160, 160), interpolation=cv2.INTER_AREA)
        mask = np.zeros((160, 160), np.uint8)
        p = ((c[:6] - [x0, y0]) * 160 / [max(x1 - x0, 1), max(y1 - y0, 1)]).astype(np.int32)
        cv2.fillPoly(mask, [p], 255)
        h = cv2.cvtColor(g, cv2.COLOR_BGR2HSV)[mask > 0]
        if not len(h):
            continue
        edge = max(np.linalg.norm(c[a] - c[b]) for q in FACE.values() for a, b in zip(q, q[1:] + q[:1]))
        th = []
        for fi, q in enumerate(FACE.values()):
            if z["face"][k][fi]:
                v = c[list(q)]
                area = .5 * abs(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))
                th.append(area / np.linalg.norm(np.roll(v, -1, 0) - v, axis=1).max() / edge)
        fm = np.repeat(z["face"][k], 9)
        vals = (s, k, cv2.Laplacian(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var(), np.median(h[:, 2]), np.median(h[:, 1]),
                float((c.max(0) - c.min(0)).max()), min(th), float((z["probs"][k].argmax(1)[fm] == 6).mean()), int(z["face"][k].sum()))
        for n, v in zip(out, vals):
            out[n].append(v)
    print(s, flush=True)
np.savez(f"{d}/cond.npz", **{k: np.array(v) for k, v in out.items()})

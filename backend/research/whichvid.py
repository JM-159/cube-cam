import sys, glob, os, cv2, numpy as np
sys.path.insert(0, sys.argv[1])
from cases import CASES
import cubecam.tracking.detect as D
from cubecam.vision.video import Observation
from cubecam.vision.tracker import colour_costs, _rotations, LETTERS
from cubecam.cube.model import Cube, SOLVED_COLORS
from cubecam.cube.notation import parse
scr = {f"sample {n}": c["scramble"] for n, c in CASES.items()}
scr["sample 2 (scramble given)"] = "U B' L2 D2 L2 F D2 U2 F2 L2 D2 U' B2 L' U' B' F2 D' R D'"
scr["old sample 4"] = "B L F2 L2 B2 R2 U' L2 D2 B2 U' F2 B R2 D' L D F R' D"
states = {k: np.array([LETTERS.index(ch) for ch in Cube(SOLVED_COLORS).move(parse(v)).s]) for k, v in scr.items()}
_, R, _ = _rotations()
for p in sorted(glob.glob("D:/Claude/Cube Cam/Sample Video/*")):
    cap = cv2.VideoCapture(p); fps = cap.get(5)
    obs, hint = [], None
    for t in np.arange(0.3, 5.0, 0.2):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = cap.read()
        if not ok: break
        f = cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA)
        faces, hint = D.read_faces(f, hint)
        if faces:
            obs.append(Observation(float(t), *faces.get("F", (["#808080"] * 9, [False] * 9)), faces=faces))
    if not obs:
        print(os.path.basename(p), "no cube found"); continue
    views = colour_costs(obs, False, None, merge=False)
    score = {k: 0 for k in states}; seen_total = 0
    for v in views:
        idx = [i for i, ch in enumerate(v.labels) if ch != "?"]
        if len(idx) < 6: continue
        lab = np.array([LETTERS.index(v.labels[i]) for i in idx]); seen_total += len(idx)
        for k, S in states.items():
            score[k] += max((S[R[:, idx]] == lab).sum(axis=1))
    best = sorted(score.items(), key=lambda kv: -kv[1])
    print(f"{os.path.basename(p):<14} best: {best[0][0]} {best[0][1] / max(1, seen_total):.0%}  next: {best[1][0]} {best[1][1] / max(1, seen_total):.0%}  ({seen_total} stickers)", flush=True)

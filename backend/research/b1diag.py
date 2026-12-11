"""B1: where CubeCheck's stickers go wrong.  .venv/Scripts/python research/b1diag.py <times.json> <dir> [samples...]

Every frame's stickers against the state and hold (of the three states round that moment x 24 holds) that fit
them best, as in b1score.py, on each method's own alignment.  Saves <dir>/diag.npz: one row per sticker read.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from b1score import CLS, LETTERS, TO_LETTER, observations  # noqa: E402
from harness import CASES, MID_TURN, truth_states  # noqa: E402

from cubecam.vision.align import align  # noqa: E402
from cubecam.vision.tracker import _rotations  # noqa: E402

times, d = sys.argv[1], sys.argv[2]
info = json.load(open(times))
_, R, _ = _rotations()
rows = []
for s in [int(x) for x in sys.argv[3:]] or range(3, 14):
    i, c = info[str(s)], CASES[s]
    t0, t1 = i["window"]
    st, _, _ = truth_states(s)
    S = [np.array([LETTERS.index(ch) for ch in x.s]) for x in st]
    turns = np.array([m[1] for m in i["moves"] if m[0][0] not in "xyz"])
    z = {k: v for k, v in np.load(f"{d}/cubecheck/sample_{s}.npz").items()}
    for w in ("app", "cc"):
        t, num, obs, lab = observations(w, d, s)
        al = align(c["scramble"], " ".join(x for _, x in c["steps"]), obs, len(i["motion"]) / i["motion_fps"], i["motion"], i["motion_fps"])
        starts, ks = np.array([p[0] for p in al.path]), np.array([p[2] for p in al.path])
        for fr, q in enumerate(num):
            if q < 0 or not t0 <= t[fr] <= t1:
                continue
            idx = [k for k, ch in enumerate(lab[q]) if ch != "?"]
            if len(idx) < 3:
                continue
            x = np.array([LETTERS.index(lab[q][k]) for k in idx])
            p = np.searchsorted(starts, t[fr] + 1e-6, side="right") - 1
            k = int(ks[p]) if p >= 0 else 0
            best = min(((int((v != x).sum()), v) for kk in range(max(0, k - 1), min(len(S), k + 2)) for v in [S[kk][r][idx] for r in R] if True), key=lambda a: a[0])[1]
            mid = np.abs(t[fr] - turns).min() < MID_TURN
            for k_, a, b in zip(idx, x, best):
                conf = float(z["probs"][fr][k_].max()) if w == "cc" and k_ < 27 else np.nan
                rows.append((s, w == "cc", fr, k_, a, b, mid, conf))
    print(s, flush=True)
np.save(f"{d}/diag.npy", np.array(rows, float))

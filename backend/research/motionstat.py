"""How much the cube's picture changes in the bins where a turn happens (typed moves placed by hmm.truth_path) and in others."""
import sys, os, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from hmmeval import *
import numpy as np
cmo = pickle.load(open("D:/Claude/Cube Cam/Sample Video/scans/cube_motion.pkl", "rb"))
tj = json.load(open("D:/Claude/Cube Cam/Sample Video/scans/hands/2026-12-10/times.json"))
for k, v in tj.items(): cmo.setdefault(int(k), {"motion": v["motion"], "fps": v["motion_fps"]})
T, O = [], []
for n in [n for n in range(3, 15) if n in cmo]:
    c = CASES[n]; par = H.Par(temp=.15); st = Cube().move(parse(c["scramble"])).s
    A, seen, ok, times = H.evidence(H.load(n, DIR), st, WIN[str(n)], par)
    _, when, _, states = H.truth_path(A, ok, c, par)
    cm = cmo[n]; m, f = np.asarray(cm["motion"], float), cm["fps"]
    b = np.array([m[int(t * f): int((t + par.bin) * f) + 1].mean() if int(t * f) < len(m) else 0 for t in times])
    b = np.maximum(b, np.maximum(np.r_[b[1:], 0], np.r_[0, b[:-1]]))      # with its neighbours
    rk = np.full(len(b), np.nan); use = np.nonzero(ok)[0]; rk[use] = np.argsort(np.argsort(b[use])) / len(use)
    w = np.zeros(len(b), bool); w[when] = True
    T += list(rk[w & ok]); O += list(rk[~w & ok])
    print(n, "turn bins", int(w.sum()), "median rank at turns", np.nanmedian(rk[w]).round(2), "gaps between turns (bins)", np.percentile(np.diff(sorted(when)), [5, 25, 50, 75, 95]), flush=True)
h1, e = np.histogram(T, 10, (0, 1)); h0, _ = np.histogram(O, 10, (0, 1))
print("chance of a turn by motion decile", (h1 / (h1 + h0)).round(3), "overall", round(len(T) / (len(T) + len(O)), 3))
print("log ratio", np.log(((h1 + 1) / h1.sum()) / ((h0 + 1) / h0.sum())).round(2))

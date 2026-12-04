# What the readings around a failure say, against the true cube states (from the typed moves).
import sys, pickle, numpy as np
sys.path.insert(0, sys.argv[1]); sp = sys.argv[1]
from cases import CASES
import cubecam.vision.joint as J
from cubecam.vision.align import align
from cubecam.vision.tracker import LETTERS, _rotations
from cubecam.cube.model import Cube, SOLVED_COLORS
from cubecam.cube.notation import parse
n, t_lo, t_hi = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
c = CASES[n]; sol = " ".join(m for _, m in c["steps"]); mv = parse(sol)
scan = pickle.load(open(f"{sp}/scan_{n}_1080p.pkl", "rb"))
a = align(c["scramble"], sol, scan.observations, scan.duration, scan.motion, scan.fps)
start = Cube(SOLVED_COLORS).move(parse(c["scramble"]))
# the tracker works in the cube's own frame: undo the person's rotations
from cubecam.cube.rotations import ROTATION_MOVES
states = [start]
for m in mv:
    states.append(states[-1].move([m]))
S = [np.array([LETTERS.index(ch) for ch in s.s]) for s in states]
turns = np.cumsum([0] + [1 if m[0] not in "xyz" else 0 for m in mv])
def k_at(t):
    ks = [k for t0, _, k in a.path if t0 <= t + 1e-6]
    return ks[-1] if ks else 0
_, R, _ = _rotations()
views, mats = J._views(start.s, scan.observations)
for vi, v in enumerate(views):
    if not (t_lo <= v.t0 <= t_hi): continue
    idx = [i for i, ch in enumerate(v.labels) if ch != "?"]
    lab = np.array([LETTERS.index(v.labels[i]) for i in idx])
    k = k_at(v.t0)
    def fit(kk):
        if kk < 0 or kk >= len(S): return None
        w = (S[kk][R[:, idx]] != lab).sum(axis=1)
        return int(w.min())
    fits = {d: fit(k + d) for d in (-2, -1, 0, 1, 2)}
    faces = "".join(sorted({"URFDLB"[i // 9] for i in idx}))
    print(f"view {vi:3d} t={v.t0:6.2f}-{v.t1:6.2f} frames {v.frames} seen {len(idx):2d} on {faces:<4} | truth turn {turns[k]:2d} ({mv[k-1] if k else '-':>3}) | wrong vs truth k-2..k+2: {[fits[d] for d in (-2,-1,0,1,2)]}")

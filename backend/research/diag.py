# Replays joint._search and reports where the true cube state (from the typed moves) leaves the beam.
import sys, pickle, numpy as np
sys.path.insert(0, sys.argv[1]); sp = sys.argv[1]
from cases import CASES
import cubecam.vision.joint as J
from cubecam.vision.align import align
from cubecam.cube.model import Cube, SOLVED_COLORS, FACES
from cubecam.cube.notation import parse
from cubecam.cube.rotations import orientations
from cubecam.vision.tracker import LETTERS, NCELL, _sequences, _rotations, _front_table
ROTS = list(orientations().values())
def canon_str(s): c = Cube(s); return min((c.move(r) if r else c).relative() for r in ROTS)
n = int(sys.argv[2])
import os
PER = int(os.environ.get("PER", "6")); BEAMN = int(os.environ.get("BEAMN", "60")); MOT = os.environ.get("MOT", "0") == "1"
BASE, STILL = float(os.environ.get("BASE", "0.3")), float(os.environ.get("STILL", "1.5"))
c = CASES[n]; sol = " ".join(m for _, m in c["steps"]); mv = parse(sol)
scan = pickle.load(open(f"{sp}/scan_{n}_1080p.pkl", "rb"))
a = align(c["scramble"], sol, scan.observations, scan.duration, scan.motion, scan.fps)
start = Cube(SOLVED_COLORS).move(parse(c["scramble"]))
states = [start]
for m in mv: states.append(states[-1].move([m]))
truth = [canon_str(s.s) for s in states]
turns = np.cumsum([0] + [1 if m[0] not in "xyz" else 0 for m in mv])
path = a.path  # (t0, t1, k)
def k_at(t):
    ks = [k for t0, _, k in path if t0 <= t + 1e-6]
    return ks[-1] if ks else 0
views, mats = J._views(start.s, scan.observations)
FRAMEW = float(os.environ.get("FRAMEW", "1"))  # weight of a reading seen in one frame only
for v in views:
    if v.frames == 1: v.weight = v.weight * FRAMEW
mot = np.clip(np.asarray(scan.motion, float) - np.mean(np.sort(scan.motion)[: max(3, len(scan.motion) // 5)]), 0, None)
cum = np.concatenate([[0.0], np.cumsum(mot)])
at = lambda t: cum[int(np.clip(round(t * scan.fps), 0, len(mot)))]
per_turn = (at(views[-1].t0) - at(views[0].t0)) / max(1, int(turns[-1]))
POIS = float(os.environ.get("POIS", "0"))  # >0: charge for turn counts far from what the motion says
from math import lgamma, log
def count_cost(t_from, t_to, lens):
    """cost of each sequence's number of turns, given the motion between the two readings"""
    E = max(0.05, (at(t_to) - at(t_from)) / per_turn)
    table = np.array([POIS * (E - d * log(E) + lgamma(d + 1)) for d in range(6)])
    return table[np.asarray(lens).astype(int)]
def move_cost(t_from, t_to):
    if not MOT: return J.MOVE_COST
    return BASE + STILL * float(np.exp(-(at(t_to) - at(t_from)) / per_turn))
from cubecam.tracking.faces3d import CANON
seqs, P, _ = _sequences(); _, R, _ = _rotations(); H = J._hold_faces()
canon = np.array([CANON[f] for f in FACES]); rows = np.arange(NCELL)[None, :]
st0 = np.array([LETTERS.index(ch) for ch in start.s], np.int8)
nodes = [J.FNode(None, st0, 0.0, 0, None, (), 0.0, 0.0, 1.0)]
last_t = 0.0; reported = False
for vi, (s, M) in enumerate(zip(views, mats)):
    dirs_now = None if M is None else (np.asarray(M) @ canon.T).T
    held_c = [hk * 9 + 4 for hk in range(6) if s.weight[hk * 9 + 4] > 0]
    seen = s.weight > 0
    cand = []
    for nd_ in nodes:
        hc = np.zeros(len(R))
        for ri in range(len(R)):
            for ci in held_c: hc[ri] += 1.5 * s.cost[ci, nd_.state[R[ri][ci]]]
        if dirs_now is not None and nd_.dirs is not None:
            gap = max(0.0, s.t0 - last_t); wgt = J.TURN_WEIGHT / (1.0 + gap / 0.25)
            hc += np.minimum(wgt * (1 - (dirs_now[H] * nd_.dirs[None, :, :]).sum(axis=2)).sum(axis=1), J.TURN_CAP)
        elif nd_.dirs is None:
            for ri in range(len(R)): hc[ri] += 0.5 * float((s.cost[np.arange(54), nd_.state[R[ri]]] * seen).sum())
        mc = move_cost(last_t, s.t0)
        outs = []; bph = []
        for ri in range(len(R)):
            cc = np.zeros_like(s.cost); cc[R[ri]] = s.cost * s.weight[:, None]
            Pf, idx_sub, lens = _front_table(3)
            cst = np.minimum(cc[rows, nd_.state[Pf]].sum(axis=1), J.VIEW_CAP) + (count_cost(last_t, s.t0, lens) if POIS else mc * lens) + hc[ri]
            top = np.argpartition(cst, min(PER, len(cst) - 1))[:PER]
            for k in top: outs.append((float(cst[k]), ri, int(idx_sub[k])))
            bph.append((float(cst[top].min() - hc[ri]), ri, cc))
        bph.sort(key=lambda x: x[0])
        for resid, ri, cc in bph[:J.HOLD_CHOICES]:
            if resid <= 1.5: continue
            Pf, idx_sub, lens = _front_table(4)
            cst = np.minimum(cc[rows, nd_.state[Pf]].sum(axis=1), J.VIEW_CAP) + (count_cost(last_t, s.t0, lens) if POIS else mc * lens) + hc[ri]
            top = np.argpartition(cst, min(PER, len(cst) - 1))[:PER]
            for k in top: outs.append((float(cst[k]), ri, int(idx_sub[k])))
        outs.sort()
        for j, (cv, ri, k) in enumerate(outs[:PER]):
            ndirs = nd_.dirs if dirs_now is None else dirs_now[H[ri]]
            cand.append(J.FNode(nd_, nd_.state[P[k]], nd_.cost + cv, ri, ndirs, seqs[k], last_t, s.t0, 0.0, nd_.prev))
    if not cand: continue
    cand.sort(key=lambda x: x.cost); keep = []; keys = set()
    for cn in cand:
        key = cn.state.tobytes()
        if key in keys: continue
        keys.add(key); keep.append(cn)
        if len(keep) >= BEAMN: break
    kt = k_at(s.t0)
    want = {truth[k] for k in range(max(0, kt - 1), min(len(truth), kt + 2))}
    bstates = [canon_str("".join(LETTERS[i] for i in cn.state)) for cn in keep]
    gen = [canon_str("".join(LETTERS[i] for i in cn.state)) for cn in cand]
    if not any(b in want for b in bstates) and not reported:
        reported = True
        rank_gen = next((i for i, g in enumerate(gen) if g in want), None)
        prev_in = any(canon_str("".join(LETTERS[i] for i in p.state)) in {truth[k] for k in range(max(0, kt - 5), kt + 2)} for p in nodes)
        print(f"[PER={PER} BEAM={BEAMN} MOT={MOT} FRAMEW={FRAMEW} POIS={POIS}] ", end="")
        print(f"sample {n}: true state leaves the beam at view {vi} (t={s.t0:.2f}s), true turn {turns[kt]} ({mv[kt-1] if kt else '-'}), {int(seen.sum())} stickers seen")
        print(f"  truth was in the beam before: {prev_in}; true state generated this step: {rank_gen is not None} (rank {rank_gen} of {len(cand)})")
        print(f"  best kept costs: {[round(x.cost, 2) for x in keep[:3]]}, moves {[x.moves for x in keep[:3]]}")
        if rank_gen is not None: print(f"  true candidate cost {cand[rank_gen].cost:.2f} via moves {cand[rank_gen].moves}")
        # previous few views: truth kept?
        break
    nodes = keep; last_t = s.t1
print(f"  (reached view {vi} of {len(views)}; never lost: {not reported})")

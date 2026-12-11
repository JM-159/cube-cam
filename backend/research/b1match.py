"""B1: CubeCheck with a confidence bar, against the app's reader with and without one, on both alignments.

    .venv/Scripts/python research/b1match.py <times.json> <dir> [samples...]

The hold and state are fitted on the stickers that pass the bar only (as they would be in use).  The app's own
confidence = how much further the second-best colour is than the best.  "bar from others": for each solve, the bar
is the one at which the OTHER solves' error equals a target, never looking at the solve itself.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from b1score import observations  # noqa: E402
from harness import CASES, MID_TURN, truth_states  # noqa: E402

from cubecam.vision.align import align  # noqa: E402
from cubecam.vision.tracker import LETTERS, _rotations, colour_costs_picked  # noqa: E402

times, d = sys.argv[1], sys.argv[2]
info = json.load(open(times))
_, R, _ = _rotations()
samples = [int(x) for x in sys.argv[3:]] or list(range(3, 14))
BARS = {"cc": [0, .5, .7, .8, .85, .9, .92, .94, .95, .96], "app": None}
out = {}
app_conf, store = {}, {}
for s in samples:
    i, c = info[str(s)], CASES[s]
    t0, t1 = i["window"]
    st, _, _ = truth_states(s)
    S = [np.array([LETTERS.index(ch) for ch in x.s]) for x in st]
    z = {k: v for k, v in np.load(f"{d}/cubecheck/sample_{s}.npz").items()}
    turns = np.array([m[1] for m in i["moves"] if m[0][0] not in "xyz"])
    conf, dat, al = {}, {}, {}
    for w in ("app", "cc"):
        t, num, obs, lab = dat[w] = observations(w, d, s)
        if w == "cc":
            conf[w] = [z["probs"][f].max(1).tolist() + [0] * 27 for f, q in enumerate(num) if q >= 0]
        else:
            seen = colour_costs_picked(obs, False, st[0].s, merge=False)
            conf[w] = [(lambda o: (o[:, 1] - o[:, 0]).tolist())(np.sort(v.cost, 1)) for v in seen]
        a = align(c["scramble"], " ".join(x for _, x in c["steps"]), obs, len(i["motion"]) / i["motion_fps"], i["motion"], i["motion_fps"])
        al[w] = (np.array([p[0] for p in a.path]), np.array([p[2] for p in a.path]))
    store[s] = (S, dat, conf, al, turns, t0, t1)
    app_conf[s] = np.concatenate([[v for v, ch in zip(cf, lb) if ch != "?"] for cf, lb in zip(conf["app"], dat["app"][3])])
allc = np.concatenate(list(app_conf.values()))
BARS["app"] = [0] + [float(np.quantile(allc, q)) for q in (.2, .35, .5, .65, .8)]


def run(s, w, clock, bar):
    """[settled, mid] x [frames, readings, stickers, wrong, luck-wrong]"""
    S, dat, conf, al, turns, t0, t1 = store[s]
    t, num, _, lab = dat[w]
    starts, ks = al[clock]
    r = np.zeros((2, 5), int)
    for f, q in enumerate(num):
        if not t0 <= t[f] <= t1:
            continue
        m = int(np.abs(t[f] - turns).min() < MID_TURN)
        r[m, 0] += 1
        if q < 0:
            continue
        idx = [k for k, ch in enumerate(lab[q]) if ch != "?" and conf[w][q][k] >= bar]
        if len(idx) < 3:
            continue
        x = np.array([LETTERS.index(lab[q][k]) for k in idx])
        p = np.searchsorted(starts, t[f] + 1e-6, side="right") - 1
        k = int(ks[p]) if p >= 0 else 0
        RR = R[:, idx]
        e = [min(int((S[v][RR] != x).sum(1).min()) for v in range(max(0, kk - 1), min(len(S), kk + 2))) for kk in (k, (k + len(S) // 2) % len(S))]
        r[m] += [0, 1, len(idx), *e]
    return r


res = {}
for s in samples:
    for w in ("app", "cc"):
        for clock in ("app", "cc"):
            for b in BARS[w]:
                res[s, w, clock, b] = run(s, w, clock, b)
    print("done", s, flush=True)
np.save(f"{d}/match.npy", np.array([res, BARS], dtype=object), allow_pickle=True)
pc = lambda a, b: f"{a / max(b, 1):6.1%}"  # noqa: E731
for clock in ("app", "cc"):
    print("\n== alignment from", clock)
    for w in ("app", "cc"):
        for b in BARS[w]:
            T = sum(res[s, w, clock, b] for s in samples)
            A = T.sum(0)
            print(f"{w:3s} bar {b:5.2f}: read {pc(A[1], A[0])} stickers/frame {A[2] / A[0]:5.2f} per reading {A[2] / max(A[1], 1):5.2f} err {pc(A[3], A[2])} (luck {pc(A[4], A[2])})"
                  + " ".join(f"| {nm} read {pc(x[1], x[0])} st/fr {x[2] / x[0]:5.2f} err {pc(x[3], x[2])} (luck {pc(x[4], x[2])})" for nm, x in zip(("settled", "mid"), T)))
print("\nper solve, app's alignment: app (no bar) vs CubeCheck at 0.9 / 0.95   read | stickers per frame | error settled, mid")
for s in samples:
    o = f"{s:2d}"
    for w, b in (("app", 0), ("cc", .9), ("cc", .95)):
        r = res[s, w, "app", b]
        A = r.sum(0)
        o += f" || {w} {b}: {pc(A[1], A[0])} {A[2] / A[0]:5.2f} {pc(r[0, 3], r[0, 2])} {pc(r[1, 3], r[1, 2])}"
    print(o)
for target in (.10,):
    tot = np.zeros((2, 5), int)
    for s in samples:
        oth = [x for x in samples if x != s]
        ok = [b for b in BARS["cc"] if (lambda T: T[3] / T[2])(sum(res[x, "cc", "app", b] for x in oth).sum(0)) <= target]
        b = min(ok) if ok else max(BARS["cc"])
        tot += res[s, "cc", "app", b]
        print("bar for", s, b)
    print("bar from others", target, tot.tolist(), [pc(x[3], x[2]) for x in tot], [f"{x[2] / x[0]:.2f}" for x in tot], [pc(x[1], x[0]) for x in tot])

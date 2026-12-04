"""Forward-only decoder diagnostic: the turn at which the true cube state (typed moves, own frame)
first leaves the beam. Variants switch one thing at a time.

    .venv/Scripts/python research/decdiag.py
"""
import json, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, "D:/Claude/Cube Cam/Sample Video/scans")
from cases import CASES
import decoder, faceeval, colourpick
from cubecam.vision import joint as J
from cubecam.vision import tracker as T
from cubecam.cube.model import Cube, SOLVED_COLORS
from cubecam.cube.notation import parse
from cubecam.vision.tracker import LETTERS
from cubecam.cube.rotations import orientations

SC = "D:/Claude/Cube Cam/Sample Video/scans"
ROTS = [""] + [r for r in orientations().values() if r]


def own_states(scramble, moves):
    cube = Cube().move(parse(scramble))
    def up(c):
        for r in ROTS:
            cc = c.move(r.split()) if r else c
            if all(cc.s[i * 9 + 4] == SOLVED_COLORS[i * 9 + 4] for i in range(6)):
                return np.array([LETTERS.index(ch) for ch in cc.s], np.int8)
    out = [up(cube)]
    for m in moves:
        cube = cube.move([m]); out.append(up(cube))
    return out


def lost_at(n, scan, beam, cube_motion=None, marks=True):
    c = CASES[n]; mv = parse(" ".join(m for _, m in c["steps"]))
    st = own_states(c["scramble"], mv)
    turns = np.cumsum([0] + [1 if m[0] not in "xyz" else 0 for m in mv])
    t0, t1 = json.load(open(f"{SC}/windows.json"))[str(n)]
    obs = [o for o in scan.observations if t0 - 1.5 <= o.t <= t1 + 0.5]
    d = decoder.Decoder(Cube().move(parse(c["scramble"])).s, obs, scan.motion, scan.fps, beam=beam, cube_motion=cube_motion,
                        solve=(t0, t1) if marks else None)
    path, _ = faceeval.reference(n)
    nodes = [decoder.Node(None, d.start, 0.0, 0, None, 0, None, -1)]
    t_prev = d.views[0].t0
    for vi in range(len(d.views)):
        nodes = d.step(nodes, vi, t_prev, False) or nodes
        t_prev = d.views[vi].t0
        tt = d.views[vi].t0
        ks = [k for p0, k in path if p0 <= tt + 1e-6]; k = ks[-1] if ks else 0
        want = {st[j].tobytes() for j in range(max(0, k - 2), min(len(st), k + 3))}
        if not any(x.state.tobytes() in want for x in nodes):
            return int(turns[k]), int(turns[-1]), round(tt, 2)
    return int(turns[-1]), int(turns[-1]), None


if __name__ == "__main__":
    run = f"{SC}/runs/2026-12-04_0925_faces-merge-split"
    import glob as _g
    TM = (sorted(_g.glob(f"{SC}/runs/*tonemap+faces+colourpick")) or [run])[-1]
    cm = pickle.load(open(f"{SC}/cube_motion.pkl", "rb"))
    orig = T.colour_costs
    variants = [
        ("new faces + colour pick + cube motion, no marks", "new", True, True, 3, False),
        ("new faces + colour pick + cube motion + marks", "new", True, True, 3, True),
        ("tone-mapped + new faces + colour pick + cube motion + marks", "tm", True, True, 3, True),
    ]
    for name, src, pick, cmot, mx, marks in variants:
        J.colour_costs = colourpick.colour_costs_auto if pick else orig
        decoder.MAX_STEP = mx
        res = []
        t = time.time()
        for n in (3, 4, 7, 8):
            src_path = {"new": f"{run}/scan_{n}.pkl", "app": f"{SC}/scan_{n}_1080p.pkl", "tm": f"{TM}/scan_{n}.pkl"}[src]
            if not os.path.exists(src_path):
                continue
            scan = pickle.load(open(src_path, "rb"))
            res.append((n,) + lost_at(n, scan, 100, cm[n]["motion"] if cmot else None, marks))
        print(f"{name}: " + ", ".join(f"s{n} lost at turn {k}/{tot}" for n, k, tot, _ in res) + f" ({time.time()-t:.0f}s)", flush=True)

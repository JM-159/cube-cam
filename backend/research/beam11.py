"""Why a solve is misread: the answers of the normal and wide searches on one sample's readings, with the cost of the
typed solve under the same model (cheaper than the answer found = the search lost it, dearer = the readings mislead).

    .venv/Scripts/python research/beam11.py <sample> <video or saved readings .pkl> [readings to save .pkl]
"""
import os
import pickle
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hmm  # noqa: E402
from cases import CASES  # noqa: E402
from decoder import edit_distance, normalise, own_frame_turns  # noqa: E402

from cubecam.cube.model import SOLVED_COLORS, Cube  # noqa: E402
from cubecam.cube.notation import parse  # noqa: E402
from cubecam.cube.rotations import orientations  # noqa: E402
from cubecam.tracking import cubecheck, detect  # noqa: E402
from cubecam.vision import wholesolve as W  # noqa: E402
from cubecam.vision.video import scan_video  # noqa: E402


def read(path, win):
    cc = cubecheck.scan(path, lambda p: None, *win)
    return cc, scan_video(path, lambda p: None, method="model", start=win[0], end=win[1], every=True)


def setup(n):
    c = CASES[n]
    s = Cube(SOLVED_COLORS).move(parse(c["scramble"]))
    up = next(r for r in orientations().values() if s.move(r.split()).s[4::9] == SOLVED_COLORS[4::9])
    return c, s.move(up.split()).s


def wrong(c, moves):
    a = normalise([t for _, m, *_ in moves for t in m])
    return edit_distance(a, normalise(own_frame_turns(c["scramble"], parse(" ".join(m for _, m in c["steps"])))))


if __name__ == "__main__":
    import json

    n, src = int(sys.argv[1]), sys.argv[2]
    c, start = setup(n)
    win = json.load(open(f"{hmm.SCANS}/runs/2026-12-17_fast-copies/times.json"))[str(n)]["window"]
    if src.endswith(".pkl"):
        (cc, motion, looks), own = pickle.load(open(src, "rb"))
    else:
        (cc, motion, looks), own = read(src, win)
        pickle.dump(((cc, motion, looks), own), open(sys.argv[3], "wb"))
    for what, ls in (("CubeCheck", looks), ("both", looks + W.own_looks(own.observations, start, W.OWN_WEIGHT))):
        par = W.Par()
        ev = W.gather(ls, cc.fps, tuple(win), par, motion)
        cost, when, *_ = hmm.truth_path(ev, c, par)
        for beam in (4000, W.WIDE):
            f = W.find(start, ev, replace(par, beam=beam))
            print(what, beam, "typed cost %.1f" % cost, "nothing found" if f is None else "found cost %.1f, %d wrong, %.4f sure, least at %.1f s" % (f.cost * len(ev.logs) * par.bin, wrong(c, f.moves), f.sure, f.weak), flush=True)

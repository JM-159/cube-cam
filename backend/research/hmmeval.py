"""Score hmm.py on the samples.  .venv/Scripts/python research/hmmeval.py "<par=value,...>" [samples]"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import hmm as H
from cases import CASES
from decoder import edit_distance, normalise, own_frame_turns
from cubecam.cube.model import Cube
from cubecam.cube.notation import parse
DIR = "D:/Claude/Cube Cam/Sample Video/scans/cubecheck/2026-12-17"
WIN = json.load(open("D:/Claude/Cube Cam/Sample Video/scans/windows.json"))

MOT = H.motions()
LOO = json.load(open(os.path.join(HERE, 'usual_loo.json'))) if os.path.exists(os.path.join(HERE, 'usual_loo.json')) else {}
MEAN = [-0.81, -0.15, 0.29, 1.26, -0.15, 1.03]


def usual(n):
    """W.USUAL learnt without solve n; left and right the same (which is which depends on the camera's side)."""
    u = list(LOO.get(str(n), MEAN)); u[1] = u[4] = (u[1] + u[4]) / 2
    H.W.USUAL = dict(zip('URFDLB', u))


def motion(n, data=None):
    return MOT[n]["motion"] if n in MOT else None


def turns(ms):
    return normalise([t for _, m in ms for t in m])

def one(n, par, data=None, verbose=True, win=None):
    usual(n); c = CASES[n]; st = Cube().move(parse(c["scramble"])).s
    ev = H.evidence(data or H.load(n, DIR), st, win or WIN[str(n)], par, motion(n, data))
    t = time.time(); r = H.decode(ev, st, par); dt = time.time() - t
    a = turns(r["moves"]); b = normalise(own_frame_turns(c["scramble"], parse(" ".join(m for _, m in c["steps"]))))
    e = edit_distance(a, b); tc = H.truth_path(ev, c, par)[0]
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    if verbose: print(f"{n:>3}: wrong {e:>2}/{len(b)}  joined {r['joined']!s:5}  first wrong {first:>2}  conf {r['conf']:.2f}  cost {r['cost']:7.1f}  typed {tc:7.1f}  {'SEARCH' if tc < r['cost'] - .01 else ''}  {dt:.0f}s", flush=True)
    return e, len(b), r, tc

if __name__ == "__main__":
    par = H.Par(**{k: type(getattr(H.Par, k))(float(v)) for k, v in (x.split("=") for x in sys.argv[1].split(",") if x)})
    S = [int(x) for x in sys.argv[2:]] or [n for n in range(3, 15) if os.path.exists(f"{DIR}/cubecheck/sample_{n}.npz")]
    print(par); R = [one(n, par) for n in S]
    w, t = sum(r[0] for r in R), sum(r[1] for r in R); print(f"all {w}/{t} = {w/t:.1%}, perfect {sum(r[0]==0 for r in R)}/{len(R)}")

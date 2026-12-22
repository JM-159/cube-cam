"""hmm.py under several settings and damaged readings.  hmmstress.py <out.json> <tests,..> <par sets;..> [samples]
tests: clean, black (0.4 s of every 2.5 s hidden), half (every other frame), nomarks (no start/end marks)"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from hmmeval import *
import numpy as np

def damage(data, test, seed):
    z, rec = data; z = dict(z); rec = None if rec is None else [dict(r) for r in rec]
    rng = np.random.default_rng(seed); t = z["t"]
    if test == "black":
        off = rng.uniform(0, 2.5); bad = ((t - t[0] + off) % 2.5) < 0.4
        z["found"] = z["found"] & ~bad
        for r, x in zip(rec or [], bad):
            if x: r["faces"] = None
    if test == "half":
        k = slice(0, None, 2)
        for q in ("i", "t", "found", "score", "corners", "face", "probs"): z[q] = z[q][k]
        z["fps"] = np.array(float(z["fps"]) / 2); rec = rec and rec[k]
    return z, rec

if __name__ == "__main__":
    out, tests, sets = sys.argv[1:4]
    S = [int(x) for x in sys.argv[4:]] or list(range(3, 15))
    res = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["set"], r["test"], r["n"]) for r in res}
    for test in tests.split(","):
        for ps in sets.split(";"):
            par = H.Par(**{k: type(getattr(H.Par, k))(float(v)) for k, v in (x.split("=") for x in ps.split(",") if x)})
            print(f"== {test} | {ps}", flush=True); tot = [0, 0, 0]
            for n in S:
                if (ps, test, n) in done: continue
                win = (-1, 1e9) if test == "nomarks" else None
                e, N, r, tc = one(n, par, damage(H.load(n, DIR), test, n), True, win)
                tot = [tot[0] + e, tot[1] + N, tot[2] + (e == 0)]
                res.append({"set": ps, "test": test, "n": n, "wrong": e, "turns": N, "conf": r["conf"], "per": r.get("per"), "cost": r["cost"], "typed": tc,
                            "joined": r["joined"], "moves": [[round(b, 2), *m] for b, m in r["moves"]]})
                json.dump(res, open(out, "w"))
            print(f"== {test} | {ps}: {tot[0]}/{tot[1]} wrong, {tot[2]} perfect", flush=True)

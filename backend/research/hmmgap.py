"""How often the search gets solves right when the cube is hidden for longer: the samples' saved readings (both readers)
with stretches blacked out.  hmmgap.py <out.json> "<par=value,..;..>" <black seconds,..> [samples]
black 0: as filmed.  x: hidden for x s of every 4 s (the place differs per solve).  fast11: the fast copy of 11.
known=: places for the algorithms of the app's library and of the other solves (never of this one).
ALGS=lib in the environment: the library only, as for someone new whose own algorithms aren't in it."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from hmmeval import *
import numpy as np, pickle, torch
W = H.W
from cubecam.algs.library import default_library
from cubecam.vision import endings
def algs(n):
    """The app's library and what the other solves did: never this solve's own."""
    out = endings.from_library(default_library())
    if os.environ.get("ALGS") == "lib": return out
    for k, c in CASES.items():
        if k != n: out = out + endings.from_solve(c["scramble"], " ".join(m for _, m in c["steps"]))
    return out
def black(data, x, seed):
    z, rec = data; z = dict(z); t = z["t"]
    if x:
        off = np.random.default_rng(seed).uniform(0, 4); bad = ((t - t[0] + off) % 4) < x
        z["found"] = z["found"] & ~bad
        rec = [{**r, "faces": None} if b else r for r, b in zip(rec, bad)]
    return z, rec
def evidence(n, x, par):
    c = CASES[n]; st = Cube().move(parse(c["scramble"])).s
    if x != "fast11": return H.evidence(black(H.load(n, DIR), x, n), st, WIN[str(n)], par, motion(n))
    from beam11 import setup
    win = json.load(open(f"{H.SCANS}/runs/2026-12-17_fast-copies/times.json"))["11"]["window"]
    (cc, mo, looks), own = pickle.load(open(f"{H.SCANS}/runs/2026-12-17_fast-copies/read_11.pkl", "rb"))
    return W.gather(looks + W.own_looks(own.observations, setup(11)[1]), cc.fps, tuple(win), par, mo)
if __name__ == "__main__":
    out, sets, blacks = sys.argv[1:4]; S = [int(x) for x in sys.argv[4:]] or list(range(3, 15))
    res = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["set"], str(r["black"]), r["n"]) for r in res}
    for x in [b if b == "fast11" else float(b) for b in blacks.split(",")]:
        for ps in sets.split(";"):
            par = H.Par(app=0.5, **{k: type(getattr(H.Par, k))(float(v)) for k, v in (q.split("=") for q in ps.split(",") if q)})
            for n in [11] if x == "fast11" else S:
                if (ps, str(x), n) in done: continue
                usual(n); c = CASES[n]; ev = evidence(n, x, par)
                from beam11 import setup, wrong
                _, start = setup(n); t = time.time(); torch.cuda.reset_peak_memory_stats()
                f = W.find(start, ev, par, algs=algs(n) if par.known else None); dt = time.time() - t
                tc = H.truth_path(ev, c, par)[0]; cost = f.cost * len(ev.logs) * par.bin if f else None
                r = {"set": ps, "black": x, "n": n, "found": f is not None, "wrong": wrong(c, f.moves) if f else None, "sure": f and round(f.sure, 4), "weak": f and round(f.weak, 2),
                     "cost": cost, "typed": tc, "secs": round(dt), "gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                print(r, "SEARCH" if f is None or tc < cost - .01 else "", flush=True); res.append(r); json.dump(res, open(out, "w"))
    print("\nblack  settings: right | nothing found | wrong (of these: over 85% sure)")
    for x in dict.fromkeys(str(r["black"]) for r in res):
        for ps in dict.fromkeys(r["set"] for r in res):
            q = [r for r in res if str(r["black"]) == x and r["set"] == ps]; bad = [r for r in q if r["wrong"]]
            if q: print(x, ps or "as now", ":", sum(r["wrong"] == 0 for r in q), "|", sum(not r["found"] for r in q), "|", len(bad), f"({sum(r['sure'] > .85 for r in bad)})", " secs", round(np.mean([r["secs"] for r in q])))

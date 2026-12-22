"""hmm.py on the unused videos (extravids.py), no start/end marks.  hmmextra.py "<par>" [numbers]"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from hmmeval import *
S16 = ("R D2 R U F2 D2 B' R D2 R U2 L U2 B2 L' B2 D B2", "x2 D L x U x' D' R U y U' y R U' R' U y' R' U R U y' L' U L U U' y R' U R U' R' U' R y' R U R' U y' R' U' R U' U U L x U l' x' y' d' L' x' F R F' U R U' R' U' R U R D R' U' R D' R' U2 R' U' U2")
EX = {101: S16, 104: S16, 102: (CASES[7]["scramble"], None), 103: ("B L F2 L2 B2 R2 U' L2 D2 B2 U' F2 B R2 D' L D F R' D", None),
      105: (CASES[14]["scramble"], " ".join(m for _, m in CASES[14]["steps"]))}
if __name__ == "__main__":
    par = H.Par(**{k: type(getattr(H.Par, k))(float(v)) for k, v in (x.split("=") for x in sys.argv[1].split(",") if x)})
    for n in [int(x) for x in sys.argv[2:]] or EX:
        if not os.path.exists(f"{DIR}/cubecheck/sample_{n}.npz"): continue
        usual(n); scr, sol = EX[n]; st = Cube().move(parse(scr)).s
        if sol: print(n, "typed solves:", Cube().move(parse(scr)).move(parse(sol)).is_solved())
        ev = H.evidence(H.load(n, DIR), st, None, par)
        r = H.decode(ev, st, par); a = turns(r["moves"])
        b = normalise(own_frame_turns(scr, parse(sol))) if sol else None
        print(n, "joined", r["joined"], "conf", round(r["conf"], 3), "turns", len(a), "cost/s", round(r["cost"] / len(ev.logs) / par.bin, 1), "first/last", [round(r["moves"][k][0], 2) for k in (0, -1)] if a else None,
              "wrong", edit_distance(a, b) if b else "?", "of", len(b) if b else "?", flush=True)
        print("   found", " ".join(a)); print("   typed", " ".join(b) if b else "-", flush=True)

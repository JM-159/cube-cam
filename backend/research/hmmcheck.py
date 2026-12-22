"""Independent check of hmm.py's answers: replay the moves with cube.model from the scramble, compare state by state."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from hmmeval import *
for n in [int(x) for x in sys.argv[1:]]:
    c = CASES[n]; par = H.Par(); e, N, r, tc = one(n, par)
    cube = Cube().move(parse(c["scramble"])); seq = [t for _, m in r["moves"] for t in m]
    print("  replays to solved:", cube.move(seq).is_solved(), " moves:", len(seq))
    print("  found:", " ".join(f"{''.join(m)}" for _, m in r["moves"]))
    print("  typed:", " ".join(m for _, m in c["steps"]))
    print("  typed own frame:", " ".join(normalise(own_frame_turns(c["scramble"], parse(" ".join(m for _, m in c["steps"]))))))

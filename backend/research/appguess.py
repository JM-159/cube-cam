"""The app's own guess (vision.jobs.guessed_result) on every sample, scored against the typed moves.

    .venv/Scripts/python research/appguess.py <times.json> <out.json> [samples...]
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from cases import CASES  # noqa: E402
from decoder import edit_distance, normalise, own_frame_turns  # noqa: E402

from cubecam.cube.model import Cube  # noqa: E402
from cubecam.cube.notation import parse  # noqa: E402
from cubecam.vision import jobs  # noqa: E402

info, res = json.load(open(sys.argv[1])), {}
for n in [int(x) for x in sys.argv[3:]] or sorted(CASES):
    c = CASES[n]
    job = jobs.Job("x", c["scramble"], start=info[str(n)]["window"][0], end=info[str(n)]["window"][1])
    t = time.time()
    r = jobs.guessed_result(job, info[str(n)]["video"])
    secs = time.time() - t
    mv = [m["move"] for m in r["moves"]]
    a = normalise(own_frame_turns(c["scramble"], mv))
    b = normalise(own_frame_turns(c["scramble"], parse(" ".join(m for _, m in c["steps"]))))
    res[n] = {"wrong": edit_distance(a, b), "turns": len(b), "solved": r["solved"], "seconds": round(secs), "warnings": r["warnings"],
              "replays": Cube().move(parse(c["scramble"])).move(mv).is_solved(), "moves": " ".join(mv)}
    print(n, {k: v for k, v in res[n].items() if k != "moves"}, flush=True)
    json.dump(res, open(sys.argv[2], "w"), indent=1)
w, t = sum(v["wrong"] for v in res.values()), sum(v["turns"] for v in res.values())
print(f"all: {w}/{t} = {w / t:.1%}")

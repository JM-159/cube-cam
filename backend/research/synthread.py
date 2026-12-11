"""Run the app's reader on whole-solve synthetic clips and score it with the true moves, as for the
real samples (typed-moves fit, readings, misread share), to see how close the clips look to real
video for the app.   .venv/Scripts/python research/synthread.py <clip.mp4> [...]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from newsample import timed  # noqa: E402
from cubecam.vision.video import scan_video  # noqa: E402

for path in sys.argv[1:]:
    meta = json.load(open(path.replace(".mp4", ".json")))
    sol = " ".join(m["move"] for m in meta["moves"])
    scan = scan_video(path, method="model")
    res = timed(meta["scramble"], sol, scan)
    turns = [m for m in res["moves"] if m["move"][0] not in "xyz"]
    print(json.dumps({"clip": os.path.basename(path), "readings": len(scan.observations), "solved": res["solved"],
                      "read_right": res.get("read_right"), "seen": sum(1 for m in turns if m["seen"]),
                      "turns": len(turns), "disagreements": len(res["disagreements"]) if isinstance(res["disagreements"], list) else res["disagreements"]}), flush=True)

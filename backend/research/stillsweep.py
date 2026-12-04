"""Sweep detect.STILL_AREA (the motion-map cut-off of the cube finder) on a few samples: readings,
stickers per reading, read-right of the typed moves, turns confirmed."""
import glob, json, sys, time
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import cubecam.tracking.detect as D
from cubecam.vision.video import scan_video
from newsample import timed
from cases import CASES
win = json.load(open("D:/Claude/Cube Cam/Sample Video/scans/windows.json"))
for thr in [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0.3,0.2,0.12,0.06").split(",")]:
    D.STILL_GROUP = thr
    for n in (7, 6, 9):
        c = CASES[n]; sol = "\n".join(f"{m} // {k}" for k, m in c["steps"])
        p = glob.glob(f"D:/Claude/Cube Cam/Sample Video/1080p_app/sample-{n}_*.mp4")[0]
        t0, t1 = win[str(n)]
        sc = scan_video(p, method="model", start=t0, end=t1)
        res = timed(c["scramble"], sol, sc, t0, t1)
        turns = [m for m in res["moves"] if m["move"][0] not in "xyz"]
        kept = [sum(sum(v[1]) for v in o.faces.values()) for o in sc.observations]
        print(f"STILL_GROUP {thr}: sample {n} readings {len(sc.observations)} kept/reading {np.mean(kept):.2f} sum kept {sum(kept)} read_right {res['read_right']} seen {sum(m['seen'] for m in turns)}/{len(turns)}", flush=True)

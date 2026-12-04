# Read each sample's marked solve with a model and measure the readings against the typed moves.
# usage: evalmodel.py MODEL_FILE [3,4,5,6,7,8]
import sys, glob, pickle, os, time, numpy as np
S = "D:/Claude/Cube Cam/Sample Video/scans"; sys.path.insert(0, S)
from cases import CASES
import cubecam.tracking.detect as D
from cubecam.vision.video import scan_video
from cubecam.vision.align import align
model = sys.argv[1]; nums = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "3,4,5,6,7,8").split(",")]
D.MODEL_PATH = f"data/models/{model}"; D._model.cache_clear()
for n in nums:
    c = CASES[n]; sol = " ".join(m for _, m in c["steps"])
    base = pickle.load(open(f"{S}/scan_{n}_1080p.pkl", "rb"))
    a0 = align(c["scramble"], sol, base.observations, base.duration, base.motion, base.fps)
    t0, t1 = a0.start - 0.2, a0.end + 0.2   # the solve, as someone would mark it
    path = glob.glob(f"D:/Claude/Cube Cam/Sample Video/1080p/sample-{n}_*.mp4")[0]
    cache = f"{S}/scan_{n}_marked_{os.path.splitext(model)[0]}.pkl"
    t = time.time()
    if os.path.exists(cache): scan = pickle.load(open(cache, "rb"))
    else:
        scan = scan_video(path, method="model", start=t0, end=t1); pickle.dump(scan, open(cache, "wb"))
    a = align(c["scramble"], sol, scan.observations, scan.duration, scan.motion, scan.fps)
    obs = [o for o in scan.observations if t0 <= o.t <= t1]
    sz = [sum(sum(s) for _, s in o.faces.values()) for o in obs]
    tag = "held out" if n == 7 else "trained on"
    print(f"{model} sample {n} ({tag}): {len(obs)} readings, {np.median(sz) if sz else 0:.0f} stickers each (9+ in {np.mean(np.array(sz) >= 9):.0%}), fit {a.read_right:.1%}, moves seen {sum(m.confidence is not None for m in a.moves)}/{len(a.moves)}, flags {len(a.disagreements)} ({time.time()-t:.0f}s)", flush=True)

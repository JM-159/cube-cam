# Checked training labels (verified.py) from the 1080p copies of the given samples.
# usage: mklabels.py OUT.npz MODEL_FILE 3,4,5,6,8
import sys, glob, pickle, time, numpy as np
S = "D:/Claude/Cube Cam/Sample Video/scans"; sys.path.insert(0, S)
from cases import CASES
import cubecam.tracking.detect as D
out, model, nums = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
D.MODEL_PATH = f"data/models/{model}"; D._model.cache_clear()
from cubecam.tracking.verified import video_labels
labels = []
for n in nums:
    c = CASES[n]; t = time.time()
    path = glob.glob(f"D:/Claude/Cube Cam/Sample Video/1080p/sample-{n}_*.mp4")[0]
    scan = pickle.load(open(f"{S}/scan_{n}_1080p.pkl", "rb"))
    labels += video_labels(path, c["scramble"], " ".join(m for _, m in c["steps"]), scan=scan)
    print(f"  ({time.time()-t:.0f}s)", flush=True)
np.savez_compressed(out, crops=np.array([c for c, *_ in labels]),
    pts=np.array([p for _, p, _, _ in labels] + [None], dtype=object)[:-1],
    nrms=np.array([q for _, _, q, _ in labels] + [None], dtype=object)[:-1],
    boxes=np.array([b for *_, b in labels]))
print("saved", len(labels), "frames to", out)

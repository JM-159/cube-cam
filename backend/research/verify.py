# full read (at 1080p) of candidate videos and timing of the typed moves of a sample on each
import sys, time, pickle, cv2
sys.path.insert(0, sys.argv[1]); sp = sys.argv[1]
from cases import CASES
import cubecam.vision.video as V
from cubecam.vision.align import align

class Small:
    def __init__(self, cap): self.cap = cap
    def read(self):
        ok, f = self.cap.read()
        return (ok, cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA) if ok else f)
    def get(self, k):
        v = self.cap.get(k)
        return {3: 1920.0, 4: 1080.0}.get(k, v)
    def __getattr__(self, n): return getattr(self.cap, n)
_orig = V._open
V._open = lambda p: Small(_orig(p))
for vid, n in (("IMG_6078", 7), ("IMG_6079", 7), ("IMG_6073", 4), ("IMG_6070", 4)):
    t = time.time()
    scan = V.scan_video(f"D:/Claude/Cube Cam/Sample Video/{vid}.MOV", method="model")
    pickle.dump(scan, open(f"{sp}/scan_{vid}.pkl", "wb"))
    c = CASES[n]
    a = align(c["scramble"], " ".join(m for _, m in c["steps"]), scan.observations, scan.duration, scan.motion, scan.fps)
    print(f"{vid} vs sample {n}: read in {time.time()-t:.0f}s, {a.readings} readings, {a.read_right:.1%} fit, {sum(m.confidence is not None for m in a.moves)}/{len(a.moves)} moves seen, {len(a.disagreements)} flags", flush=True)

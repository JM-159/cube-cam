# Would telling Cube Cam where the cube is (a dot) help? Re-read a sample with the search area fixed
# on the cube, versus following it from frame to frame as now.
import sys, glob, pickle, time, numpy as np, cv2
S = "D:/Claude/Cube Cam/Sample Video/scans"; sys.path.insert(0, S)
from cases import CASES
import cubecam.tracking.detect as D
from cubecam.vision.video import scan_video
from cubecam.vision.align import align
n = int(sys.argv[1]); c = CASES[n]; sol = " ".join(m for _, m in c["steps"])
path = glob.glob(f"D:/Claude/Cube Cam/Sample Video/1080p/sample-{n}_*.mp4")[0]
base = pickle.load(open(f"{S}/scan_{n}_1080p.pkl", "rb"))
a0 = align(c["scramble"], sol, base.observations, base.duration, base.motion, base.fps)
t0, t1 = a0.start, a0.end
# where the cube is: whole-frame search on frames through the solve, the middle of what it finds
cap = cv2.VideoCapture(path); hints = []
for t in np.linspace(t0, t1, 40):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = cap.read()
    if ok:
        xy, nn, s, h = D.find_stickers(f, None)
        if h is not None and len(xy) >= 5: hints.append(h)
cap.release()
H = tuple(np.median(np.array(hints), axis=0)); H = (H[0], H[1], H[2] * 1.3)  # a bit roomier, as a dot + box would be
print(f"sample {n}: cube at x={H[0]:.0f} y={H[1]:.0f}, box {H[2]:.0f}px (from {len(hints)} frames)")
orig = D.read_faces
D.read_faces = lambda frame, hint=None, with_rotation=False: orig(frame, H, with_rotation)
t = time.time()
scan = scan_video(path, method="model", start=t0, end=t1)
a = align(c["scramble"], sol, scan.observations, scan.duration, scan.motion, scan.fps)
def stats(sc, aa):
    obs = [o for o in sc.observations if t0 <= o.t <= t1]
    sz = [sum(sum(s) for _, s in o.faces.values()) for o in obs]
    return len(obs), float(np.median(sz)) if sz else 0, aa.read_right, sum(m.confidence is not None for m in aa.moves), len(aa.moves)
for name, st in (("following (now)", stats(base, a0)), ("fixed on the cube", stats(scan, a))):
    print(f"  {name:<18} readings in solve {st[0]:4d}, stickers per reading {st[1]:.0f}, fit {st[2]:.1%}, moves seen {st[3]}/{st[4]}")
print(f"  ({time.time()-t:.0f}s)")

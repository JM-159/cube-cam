"""Where the searches lose the typed cube, on the app's own readings.  lost.py <sample> "<par>;<par>" """
import sys, os, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from hmmeval import *
import numpy as np, torch, time
from cubecam.tracking import cubecheck
from cubecam.vision.video import scan_video
W = H.W; R = "D:/Claude/Cube Cam/Sample Video/scans/runs/2026-12-17_app-guess-frames"
n = int(sys.argv[1]); info = json.load(open(f"{R}/times.json"))[str(n)]; c = CASES[n]; st = Cube().move(parse(c["scramble"])).s; p = f"{R}/read_{n}.pkl"
if not os.path.exists(p):
    cc = cubecheck.scan(info["video"], None, *info["window"]); own = scan_video(info["video"], None, method="model", start=info["window"][0], end=info["window"][1], every=True)
    pickle.dump((cc, own), open(p, "wb"))
(scan, mot, looks), own = pickle.load(open(p, "rb")); more = W.own_looks(own.observations, st)
L = lambda x: np.array([W.LETTERS.index(q) for q in x], np.int8)
for ps in sys.argv[2].split(";"):
    kw = {k: type(getattr(H.Par, k))(float(v)) for k, v in (x.split("=") for x in ps.split(",") if x)}
    for nm, lk in (("cc", looks), ("both", looks + more)):
        par = H.Par(**kw); ev = W.gather(lk, scan.fps, tuple(info["window"]), par, mot); t = time.time()
        tc, when, _, states = H.truth_path(ev, c, par); S, _, _ = H.typed_states(c); s = W.Search(ev, par)
        with torch.no_grad():
            fw, bw = s.run(L(st)), s.run(L(W.SOLVED_COLORS), True); out = []
            for beam in (fw, bw):
                v = []
                for b in range(s.n):
                    i = np.nonzero((W.unpack(beam[b][0]).numpy() == S[states[b]]).all(1))[0]; a = beam[b][1]
                    v.append(int((a < a[i[0]]).sum()) if len(i) else -1)
                out.append(np.array(v))
        f = W.find(st, ev, par)
        lf = [b for b in range(s.n) if out[0][b] < 0]; lb = [b for b in range(s.n) if out[1][b] < 0]
        res = None if f is None else (edit_distance(turns([(0, m) for _, m, _, _ in f.moves]), normalise(own_frame_turns(c["scramble"], parse(" ".join(m for _, m in c["steps"]))))), round(f.sure, 3))
        print(ps, nm, "wrong/sure", res, "| forward loses at", round(float(ev.times[lf[0]]), 2) if lf else None, "backward loses at", round(float(ev.times[lb[-1]]), 2) if lb else None, f"| {time.time()-t:.0f}s", flush=True)
        print("   fw rank every 1 s", out[0][::20].tolist(), "\n   bw rank", out[1][::20].tolist(), flush=True)

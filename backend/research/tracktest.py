import sys, os, glob, time, pickle
sys.path.insert(0, sys.argv[1]); sp = sys.argv[1]
from cases import CASES
from cubecam.vision.video import scan_video
from cubecam.vision.align import align
from cubecam.vision.joint import track_joint
from cubecam.cube.model import Cube, SOLVED_COLORS
from cubecam.cube.notation import parse
from cubecam.cube.rotations import orientations
from cubecam.analysis.phases import split
ROTS = [r for r in orientations().values()]
def canon(c):
    return min((c.move(r) if r else c).relative() for r in ROTS)
nums = [int(x) for x in sys.argv[2].split(",")]
for n in nums:
    c = CASES[n]
    path = glob.glob(f"D:/Claude/Cube Cam/Sample Video/1080p/sample-{n}_*.mp4")[0]
    pk = f"{sp}/scan_{n}_1080p.pkl"
    t = time.time()
    if os.path.exists(pk): scan = pickle.load(open(pk, "rb"))
    else:
        scan = scan_video(path, method="model"); pickle.dump(scan, open(pk, "wb"))
    ts = time.time() - t
    sol = " ".join(m for _, m in c["steps"])
    a = align(c["scramble"], sol, scan.observations, scan.duration, scan.motion, scan.fps)
    print(f"sample {n}: read {ts:.0f}s, typed moves: {a.readings} readings, {a.read_right:.1%} fit, {sum(m.confidence is not None for m in a.moves)}/{len(a.moves)} seen", flush=True)
    # truth states (any hold)
    start = Cube(SOLVED_COLORS).move(parse(c["scramble"]))
    mv = parse(sol); states = [start]
    for m in mv: states.append(states[-1].move([m]))
    truth = [canon(s) for s in states]
    turns_idx = [i for i, m in enumerate(mv) if m[0] not in "xyz"]
    ph = split(start, mv)
    def phase_of(k):
        for s in ph.segments:
            if s.start < k <= s.end: return s.title
        return "?"
    t = time.time()
    tr = track_joint(start.s, scan.observations)
    tc = Cube(start.s); got = [canon(tc)]
    for m in tr.moves:
        tc = tc.move([m.move]); got.append(canon(tc))
    # how far the tracked states follow the true solve, in order
    k = 0; j = 0
    while j < len(got):
        nxt = [i for i in range(k + 1, len(truth)) if truth[i] == got[j]]
        if nxt: k = nxt[0]
        j += 1
    turns_done = sum(1 for i in turns_idx if i < k)
    print(f"   tracked in {time.time()-t:.0f}s: {len([m for m in tr.moves if m.move[0] not in 'xyz'])} turns, solved={tr.solved}; follows your solve to turn {turns_done} of {len(turns_idx)} ({phase_of(k)})", flush=True)

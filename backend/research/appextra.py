"""The app's own guess on IMG_6285 with no marks, and on sample 13 with another scramble (must not be sure)."""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from hmmextra import *
from cubecam.vision import jobs
fixed = "x2 D L x U x' D' R U y U' y R U' R' y U y' R' U R U y' L' U L U U' y R' U R U' R' U' R y' R U R' U y' R' U' R U' U U L x U l' x' y' d' L' x' F R F' U R U' R' U' R U R D R' U' R D' R' U2 R' U' U2"
A = "D:/Claude/Cube Cam/Sample Video/1080p_app/"
for name, vid, scr, sol in (("6285 no marks", "extra-101.mp4", S16[0], fixed), ("13 wrong scramble", "sample-13_IMG_6210.mp4", CASES[12]["scramble"], None)):
    t = time.time(); job = jobs.Job("x", scr) if sol else jobs.Job("x", scr, start=3.95, end=16.72)
    r = jobs.guessed_result(job, A + vid); mv = [m["move"] for m in r["moves"]]
    w = edit_distance(normalise(own_frame_turns(scr, mv)), normalise(own_frame_turns(scr, parse(sol)))) if sol else None
    print(name, "solved", r["solved"], "sure", r.get("sure"), "wrong", w, f"{time.time()-t:.0f}s", r["warnings"], "\n  ", " ".join(mv), flush=True)

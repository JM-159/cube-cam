"""IMG_6288: a solve never used before, with the moves its owner typed over the app's guess (history, 17 Dec 2026).
fresh6288.py copy        makes the app's copy
fresh6288.py run <out>   the app's own guess on it, scored against the typed moves"""
import json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from cubecam.cube.model import Cube
from cubecam.cube.notation import parse
from cubecam.vision import jobs
SV = "D:/Claude/Cube Cam/Sample Video"; DST = f"{SV}/1080p_app/extra-106.mp4"
SCR = "F U B' R' L' B' R2 D L2 U2 D2 B' U2 F' R2 F R2 F U2 R D"
SOL = "x2 y' F U M' U x' d' U' R2 U R' U' R U y U' y' R U R' U2 y' R U R' U' R U U' U R' d' y' R U R' y' U' y L' U U L U' L' U L y2 U' R U' R' U' R U' R' U R U R' U' f R U l' x' y' d' f' U R U R' U R U' U' R' U R' U' F' R U R' U' R' F R2 U' R' U' R U R' U R U'"
if __name__ == "__main__":
    if sys.argv[1] == "copy":
        tmp = f"{SV}/1080p_app/tmp106.MOV"; shutil.copy2(f"{SV}/IMG_6288.MOV", tmp)
        up = jobs.Upload("research", tmp); jobs._make_preview(up); assert up.status == "ready", up.error
        os.replace(up.preview, DST)
        if os.path.exists(tmp): os.remove(tmp)
        print("copied", os.path.getsize(DST)); raise SystemExit
    from cubecam import history
    saved = history.recent  # this solve is saved in the history: its own algorithms must not help the search
    history.recent = lambda limit=200: [x for x in saved(limit) if x[0].split() != SCR.split()]
    print("saved solves used:", len(history.recent()), "of", len(saved()))
    from decoder import edit_distance, normalise, own_frame_turns
    print("typed moves solve it:", Cube().move(parse(SCR)).move(parse(SOL)).is_solved())
    job = jobs.Job("x", SCR); t = time.time(); r = jobs.guessed_result(job, DST)
    a, b = normalise(own_frame_turns(SCR, [m["move"] for m in r["moves"]])), normalise(own_frame_turns(SCR, parse(SOL)))
    res = {"wrong": edit_distance(a, b), "turns": len(b), "solved": r["solved"], "sure": r.get("sure"), "secs": round(time.time() - t), "warnings": r["warnings"], "found": " ".join(a), "typed": " ".join(b)}
    print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[2], "w"), indent=1)

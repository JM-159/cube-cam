"""Put a new sample through the app as an upload would go: the app's copy (HDR tone mapped), a read of
the whole video, the typed moves timed from it, then a second read of only the solve (marked from the
timed moves, as the person would mark it), and the coach's analysis with those times.

    .venv/Scripts/python research/newsample.py 9
Writes Sample Video/scans/runs/<date>_<time>_sample<n>/ (summary.json, scan pickles).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pickle
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from cases import CASES  # noqa: E402

from cubecam.analysis.coach import analyze  # noqa: E402
from cubecam.vision import jobs  # noqa: E402
from cubecam.vision.video import scan_video  # noqa: E402

SV = "D:/Claude/Cube Cam/Sample Video"


def app_copy(n: int) -> str:
    orig = CASES[n]["video"]
    img = os.path.splitext(os.path.basename(orig))[0]
    dst = f"{SV}/1080p_app/sample-{n}_{img}.mp4"
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f"{SV}/1080p_app/{img}{os.path.splitext(orig)[1]}"
    shutil.copy2(orig, tmp)
    up = jobs.Upload("research", tmp)
    jobs._make_preview(up)
    if up.status != "ready":
        raise SystemExit(up.error)
    os.replace(up.preview if up.preview != tmp else tmp, dst)
    if os.path.exists(tmp):
        os.remove(tmp)
    return dst


def timed(scramble: str, solution: str, scan, start=None, end=None) -> dict:
    job = jobs.Job("research", scramble, solution, start=start, end=end)
    job.scan = scan
    return jobs.timed_result(job)


def main(n: int) -> None:
    c = CASES[n]
    sol = "\n".join(f"{m} // {k}" for k, m in c["steps"])
    out = os.path.join(SV, "scans", "runs", dt.datetime.now().strftime("%Y-%m-%d_%H%M") + f"_sample{n}")
    os.makedirs(out)
    t = time.time()
    path = app_copy(n)
    print(f"copy: {path} ({time.time() - t:.0f}s, hdr={jobs._hdr_transfer(c['video'])})", flush=True)
    summary = {"sample": n, "copy": path}
    for label, marks in (("whole", None), ("marked", "from_whole")):
        t = time.time()
        if marks:
            first, last = summary["whole"]["first_turn"], summary["whole"]["last_turn"]
            start, end = round(first - 0.2, 2), round(last + 0.2, 2)
        else:
            start = end = None
        scan = scan_video(path, method="model", start=start, end=end)
        read_s = time.time() - t
        res = timed(c["scramble"], sol, scan, start, end)
        turns = [m for m in res["moves"] if m["move"][0] not in "xyz"]
        seen = sum(1 for m in turns if m["seen"])
        summary[label] = {
            "start": start, "end": end, "read_s": round(read_s, 1), "readings": len(scan.observations),
            "solved": res["solved"], "read_right": res.get("read_right"), "turns": len(turns), "seen": seen,
            "first_turn": turns[0]["t"] if turns else None, "last_turn": turns[-1]["t"] if turns else None,
            "disagreements": res["disagreements"], "last_layer": res["last_layer"], "warnings": res["warnings"],
        }
        pickle.dump(scan, open(os.path.join(out, f"scan_{label}.pkl"), "wb"))
        print(label, json.dumps({k: v for k, v in summary[label].items() if k != "last_layer"}, default=str), flush=True)
        print("   last layer:", json.dumps(res["last_layer"], default=str), flush=True)
        summary[label]["moves"] = [(m["move"], m["t"]) for m in res["moves"]]
    # the coach, with the times from the marked read
    moves = summary["marked"]["moves"]
    timed_text = " ".join(f"{m}@{t:.2f}" if t is not None else m for m, t in moves)
    total = round(summary["marked"]["last_turn"] - summary["marked"]["first_turn"], 2)
    rep = analyze(c["scramble"], timed_text, total)
    summary["analysis"] = rep
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print("written to", out)


if __name__ == "__main__":
    main(int(sys.argv[1]))

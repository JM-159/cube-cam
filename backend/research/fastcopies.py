"""Copies of the samples shrunk on the graphics card before the colours are done: 3x faster, but sample 11 is read
worse on them (NOTES.md, "Faster uploads").  Kept as a second, slightly different reading of the same solves:

    .venv/Scripts/python research/fastcopies.py <old times.json> <new times.json> <folder for the copies>
    .venv/Scripts/python research/appguess.py <new times.json> <results.json>
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from cases import CASES  # noqa: E402

from cubecam.vision import jobs  # noqa: E402

info = json.load(open(sys.argv[1]))
for n, c in sorted(CASES.items()):
    if not os.path.exists(c["video"]):
        print(n, "original not here:", c["video"], flush=True)
        continue
    copy, dur, pic = jobs._needs_copy(c["video"])
    if not copy:
        print(n, "needs no copy", flush=True)
        continue
    out = os.path.join(sys.argv[3], f"sample-{n}.mp4")
    t = time.time()
    ten = "p010le" if pic.hdr else "nv12"
    size = "w='min(1920,iw)':h=-2" if pic.turn % 180 == 0 else "w=-2:h='min(1920,ih)'"
    vf = f"scale_cuda={size}:interp_algo=bicubic:format={ten},hwdownload,format={ten}{jobs.TURNS[pic.turn]},"
    vf += jobs._to_sdr(pic.hdr) if pic.hdr else "format=yuv420p"
    jobs._convert(c["video"], out, [(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], vf)], ["-preset", "veryfast", "-crf", "23"])
    print(n, f"{dur:.0f} s of video, copied in {time.time() - t:.0f} s", pic, flush=True)
    info[str(n)]["video"] = os.path.abspath(out)
json.dump(info, open(sys.argv[2], "w"), indent=1)

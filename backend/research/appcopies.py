"""Make the copies the app itself would make of samples 3-8 (jobs._make_preview: HDR tone mapped,
at most 1920 wide), from the iPhone originals, into Sample Video/1080p_app.  The originals are
copied first (the app deletes what it converts), so they stay untouched.

    .venv/Scripts/python research/appcopies.py
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from cubecam.vision import jobs  # noqa: E402

SV = "D:/Claude/Cube Cam/Sample Video"
OUT = f"{SV}/1080p_app"

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for p in sorted(glob.glob(f"{SV}/1080p/sample-*_IMG_*.mp4")):
        name = os.path.basename(p)
        n = name.split("_")[0]
        if "take" in n:
            continue
        img = name.split("_", 1)[1].replace(".mp4", "")
        orig = f"{SV}/{img}.MOV"
        dst = f"{OUT}/{name}"
        if os.path.exists(dst) or not os.path.exists(orig):
            print("skip", name, "(done)" if os.path.exists(dst) else "(no original)")
            continue
        t = time.time()
        tmp = f"{OUT}/{img}.MOV"
        shutil.copy2(orig, tmp)
        up = jobs.Upload("research", tmp)
        jobs._make_preview(up)
        if up.status != "ready":
            print(name, "FAILED", up.error)
            continue
        if up.preview != tmp:
            os.replace(up.preview, dst)
        else:  # no conversion needed
            os.replace(tmp, dst)
        print(f"{name}: hdr={jobs._hdr_transfer(orig)} {time.time() - t:.0f}s", flush=True)

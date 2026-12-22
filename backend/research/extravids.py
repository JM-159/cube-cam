"""Unused videos as fresh tests: the app's copy, then CubeCheck on every frame (no marks).  extravids.py -> 1080p_app/extra-*.mp4 + times.json"""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import cv2
from cubecam.vision import jobs
SV = "D:/Claude/Cube Cam/Sample Video"
VID = {101: f"{SV}/IMG_6285.MOV", 102: f"{SV}/IMG_6078.MOV", 103: f"{SV}/IMG_6070.MOV",
       104: f"{SV}/WhatsApp Video 2026-12-16 at 9.10.00 PM.mp4", 105: f"{SV}/WhatsApp Video 2026-12-17 at 12.23.59 PM.mp4"}
out, info = sys.argv[1], {}
for n, p in VID.items():
    dst = f"{SV}/1080p_app/extra-{n}.mp4"
    if not os.path.exists(dst):
        tmp = f"{SV}/1080p_app/tmp{n}{os.path.splitext(p)[1]}"; shutil.copy2(p, tmp)
        up = jobs.Upload("research", tmp); jobs._make_preview(up); assert up.status == "ready", up.error
        os.replace(up.preview, dst)
        if os.path.exists(tmp): os.remove(tmp)
    v = cv2.VideoCapture(dst); d = v.get(7) / v.get(5)
    info[str(n)] = {"video": dst, "window": [1.5, d - 0.4]}; print(n, dst, round(d, 1), flush=True)
json.dump(info, open(out, "w"))

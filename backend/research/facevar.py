# Which part of faces_h adds wrong stickers? Evaluate with parts switched off.
import os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import faces_h
from faceeval import evaluate, show
data = pickle.load(open("D:/Claude/Cube Cam/Sample Video/scans/detections_stickers.pkl", "rb"))
for name, flags in [("no small anchors", dict(USE_SMALL=False)),
                    ("no homography", dict(USE_HOMOGRAPHY=False)),
                    ("no window", dict(USE_WINDOW=False)),
                    ("lattice only (none of the three)", dict(USE_SMALL=False, USE_HOMOGRAPHY=False, USE_WINDOW=False))]:
    for k in ("USE_SMALL", "USE_HOMOGRAPHY", "USE_WINDOW"):
        setattr(faces_h, k, flags.get(k, True))
    show(name, evaluate(faces_h.assemble, data))

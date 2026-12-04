import os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import faces_h
from faceeval import evaluate, show
data = pickle.load(open("D:/Claude/Cube Cam/Sample Video/scans/detections_stickers.pkl", "rb"))
for name, flags in [("merge + split + small anchors", {}),
                    ("merge + split, no small anchors", dict(USE_SMALL=False)),
                    ("merge only", dict(USE_SPLIT=False, USE_SMALL=False)),
                    ("split only", dict(USE_MERGE=False, USE_SMALL=False))]:
    for k in ("USE_SMALL", "USE_SPLIT", "USE_MERGE"):
        setattr(faces_h, k, flags.get(k, True))
    show(name, evaluate(faces_h.assemble, data))

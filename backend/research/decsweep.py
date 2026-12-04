"""Decoder settings sweep on samples 7 and 8 (beam 300): one setting changed at a time."""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import decoder
RUN = [r for r in sorted(glob.glob("D:/Claude/Cube Cam/Sample Video/scans/runs/*tonemap+faces+colourpick")) if "speed" not in r][-1]
base = {k: getattr(decoder, k) for k in ("VIEW_CAP", "MOVE_COST", "HOLDS", "SINGLE_FRAME", "PER_PARENT", "CANCEL")}
variants = [("VIEW_CAP", 2.0), ("VIEW_CAP", 5.0), ("MOVE_COST", 0.6), ("MOVE_COST", 1.6), ("HOLDS", 6), ("SINGLE_FRAME", 0.3), ("SINGLE_FRAME", 1.0), ("PER_PARENT", 16)]
for k, v in variants:
    for kk, vv in base.items(): setattr(decoder, kk, vv)
    setattr(decoder, k, v)
    print(f"== {k} = {v}", flush=True)
    decoder.evaluate([8, 7], scans_dir=RUN, beam=300, save=False)

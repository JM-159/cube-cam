"""Pack synthetic clips for training the turn model: only the 128x128 cube crops and the per-frame
move labels (no full frames, nothing real).  Makes <out>/crops/*.mp4, <out>/labels.json and the
Kaggle dataset description (private).

    .venv/Scripts/python research/synthpack.py "<synth set folder>" "<out folder>" [kaggle-user/dataset-slug]
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "kaggle"))

from cubecam.cube.model import split_move  # noqa: E402
from train_turns import CLASSES  # noqa: E402

POWER = {1: "", 3: "'", 2: "2"}


def token(move: str) -> int:
    base, power = split_move(move)
    return CLASSES.index(base + POWER[power])


def main(src: str, out: str, slug: str | None) -> None:
    os.makedirs(os.path.join(out, "crops"), exist_ok=True)
    labels = {}
    for jp in sorted(glob.glob(os.path.join(src, "clip_*.json"))):
        name = os.path.basename(jp)[:-5]
        crop = os.path.join(src, name + "_crop.mp4")
        npz = os.path.join(src, name + ".npz")
        if not (os.path.exists(crop) and os.path.exists(npz)):
            continue
        meta = json.load(open(jp))
        if not meta["solved"]:
            continue
        mv = np.load(npz)["move"]
        toks = [token(m["move"]) for m in meta["moves"]]
        labels[name] = {"fps": meta["fps"], "y": [toks[i] if i >= 0 else 0 for i in mv.tolist()]}
        dst = os.path.join(out, "crops", name + "_crop.mp4")
        if not os.path.exists(dst):
            shutil.copy2(crop, dst)
    json.dump(labels, open(os.path.join(out, "labels.json"), "w"))
    if slug:
        json.dump({"title": "cubecam synthetic turns", "id": slug, "licenses": [{"name": "other"}]},
                  open(os.path.join(out, "dataset-metadata.json"), "w"), indent=1)
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(out, "crops", "*.mp4")))
    print(f"{len(labels)} clips, {size / 1e6:.0f} MB of crops -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)

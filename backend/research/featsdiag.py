"""Where does the sticker-readings turn model (train_feats.py) go wrong on the real samples: when turns
happen, or which turn?  Truth timing: the typed moves placed in time by the app (align on the cached
readings scan_<n>_1080p.pkl); a move covers +-0.07 s around its time.

    .venv/Scripts/python research/featsdiag.py <feats.pt> <real feats folder> [--mirror]
"""

from __future__ import annotations

import collections
import glob
import json
import os
import pickle
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "kaggle"))

from cases import CASES  # noqa: E402
from cubecam.cube.model import split_move  # noqa: E402
from cubecam.vision.align import align  # noqa: E402
from harness import SCANS  # noqa: E402
from train_feats import CLASSES, FeatNet, behind, load, raster  # noqa: E402

POWER = {1: "", 3: "'", 2: "2"}


def truth_frames(n: int, T: int, t0: float, fps: float) -> np.ndarray:
    c = CASES[n]
    scan = pickle.load(open(f"{SCANS}/scan_{n}_1080p.pkl", "rb"))
    a = align(c["scramble"], " ".join(m for _, m in c["steps"]), scan.observations, scan.duration, scan.motion, scan.fps)
    y = np.zeros(T, int)
    for m in a.moves:
        base, p = split_move(m.move)
        k = CLASSES.index(base + POWER[p])
        i0, i1 = int(round((m.t - 0.07 - t0) * fps)), int(round((m.t + 0.07 - t0) * fps)) + 1
        y[max(0, i0):max(0, min(T, i1))] = k
    return y


def main(weights: str, real: str, mirror: bool, back: bool) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(weights, map_location=dev)
    model = FeatNet(dim=ck.get("dim", 192), ch=ck.get("ch", 96)).to(dev).eval()
    model.load_state_dict(ck["model"])
    tot = collections.Counter()
    conf = collections.Counter()
    for p in sorted(glob.glob(os.path.join(real, "sample_*.npz")), key=lambda p: int(p.split("_")[-1][:-4])):
        n = int(p.split("_")[-1][:-4])
        if not os.path.exists(f"{SCANS}/scan_{n}_1080p.pkl"):
            continue
        c = load(p, mirror)
        d = np.load(p)
        T = len(c["per"])
        with torch.no_grad():
            x = torch.from_numpy(raster(c, 0, T, False, ck.get("motion", True)))[None].to(dev)
            prob = torch.softmax(model(x)[-1][0], 0).cpu().numpy()
        if back:  # rename the model's classes as seen from the other side
            perm = [CLASSES.index(behind(c)) for c in CLASSES]
            prob2 = np.zeros_like(prob)
            for i, j in enumerate(perm):
                prob2[j] = prob[i]
            prob = prob2
        pred = prob.argmax(0)
        y = truth_frames(n, T, float(d["t0"]), float(d["fps"]))
        turn, pturn = y > 0, pred > 0
        s = {"frames": T, "truth_turn_frames": int(turn.sum()), "pred_turn_frames": int(pturn.sum()),
             "turn_found": round(float((pturn & turn).sum() / max(turn.sum(), 1)), 3),
             "still_right": round(float((~pturn & ~turn).sum() / max((~turn).sum(), 1)), 3),
             "class_right_when_both_turn": round(float((pred == y)[turn & pturn].mean()), 3),
             "base_right_when_both_turn": round(float(np.mean([CLASSES[a].rstrip("'2") == CLASSES[b].rstrip("'2")
                                                              for a, b in zip(pred[turn & pturn], y[turn & pturn])])), 3),
             # with the true timing given: the best turn class at each true turn frame
             "class_right_given_timing": round(float((prob[1:].argmax(0) + 1 == y)[turn].mean()), 3)}
        print(n, json.dumps(s), flush=True)
        for k, v in s.items():
            tot[k] += v * (T if k not in ("frames", "truth_turn_frames", "pred_turn_frames") else 1)
        tot["n"] += T
        for a, b in zip(y[turn], prob[1:].argmax(0)[turn] + 1):
            conf[(CLASSES[a].rstrip("'2"), CLASSES[b].rstrip("'2"))] += 1
    print("weighted", {k: round(v / tot["n"], 3) for k, v in tot.items() if k not in ("n", "frames", "truth_turn_frames", "pred_turn_frames")})
    rows = collections.defaultdict(collections.Counter)
    for (a, b), v in conf.items():
        rows[a][b] += v
    print("truth base -> model's best base given the timing (top 4):")
    for a, cnt in sorted(rows.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {a:3s} {sum(cnt.values()):4d}: " + ", ".join(f"{b} {v}" for b, v in cnt.most_common(4)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--mirror" in sys.argv, "--behind" in sys.argv)

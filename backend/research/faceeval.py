"""Compare face builders offline on the saved detections (detcache.py).

    .venv/Scripts/python research/faceeval.py cubecam.tracking.faces3d:assemble faces_h:assemble

Per sample and overall: stickers kept per frame, frames with >= 10 detections that give no reading,
faces per reading, and the sticker error rate of the readings (typed moves as the reference; a
sticker is right if it fits the cube just before, at or just after that moment, in the best hold),
for settled and mid-turn frames (within 0.12 s of a typed move).
"""

from __future__ import annotations

import importlib
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from harness import CASES, SCANS, SAMPLES, truth_states  # noqa: E402

from cubecam.cube.notation import parse  # noqa: E402
from cubecam.vision.align import align  # noqa: E402
from cubecam.vision.faces import _hex  # noqa: E402
from cubecam.vision.tracker import LETTERS, _rotations, colour_costs  # noqa: E402
from cubecam.vision.video import Observation  # noqa: E402

MID_TURN = 0.12
_TRUTH: dict = {}


def reference(n: int):
    """Typed moves lined up with the full-video readings: (k at time t, typed move times)."""
    if n not in _TRUTH:
        c = CASES[n]
        scan = pickle.load(open(f"{SCANS}/scan_{n}_1080p.pkl", "rb"))
        a = align(c["scramble"], " ".join(m for _, m in c["steps"]), scan.observations, scan.duration, scan.motion, scan.fps)
        path = [(t0, k) for t0, _, k in a.path]
        mt = np.array([m.t for m in a.moves if m.move[0] not in "xyz"])
        _TRUTH[n] = (path, mt)
    return _TRUTH[n]


def readings(frames, fn) -> list[tuple[float, dict]]:
    """(time, {face: (9 colours, 9 seen)}) for every frame that gives a reading."""
    out = []
    for fr in frames:
        xy = fr["xy"]
        if len(xy) < 3:
            continue
        faces, _ = fn(xy, fr["n"], fr["s"], size=tuple(fr["size"]))
        read = {}
        for name, fs in faces.items():
            cols, seen = [], []
            for k in range(9):
                if fs.seen[k]:
                    j = int(np.argmin(np.hypot(*(xy - fs.xy[k]).T)))
                    ok = fr["glare"][j] < 0.3 and not fr["skin"][j]
                    cols.append(_hex(tuple(fr["rgb"][j])))
                    seen.append(bool(ok))
                else:
                    cols.append("#808080")
                    seen.append(False)
            read[name] = (cols, seen)
        if read:
            out.append((fr["t"], read))
    return out


def evaluate(fn, data, samples=SAMPLES) -> dict:
    _, R, _ = _rotations()
    res = {}
    for n in samples:
        d = data[n]
        t = time.time()
        frames = d["frames"]
        rd = readings(frames, fn)
        dt_ = time.time() - t
        t0, t1 = d["window"]
        by_t = {tt: r for tt, r in rd}
        kept, lost, many = [], 0, 0
        for fr in frames:
            r = by_t.get(fr["t"])
            k = sum(sum(s) for _, s in r.values()) if r else 0
            kept.append(k)
            if len(fr["xy"]) >= 10:
                many += 1
                lost += k == 0
        st, mv, _ = truth_states(n)
        S = [np.array([LETTERS.index(ch) for ch in s.s]) for s in st]
        obs = [Observation(tt, *r.get("F", (["#808080"] * 9, [False] * 9)), faces=r) for tt, r in rd]
        views = colour_costs(obs, False, st[0].s, merge=False) if obs else []
        path, mt = reference(n)
        settled, mid, sizes, nfaces = [], [], [], []
        for (tt, r), v in zip(rd, views):
            if not (t0 <= tt <= t1):
                continue
            idx = [i for i, ch in enumerate(v.labels) if ch != "?"]
            if not idx:
                continue
            sizes.append(len(idx))
            nfaces.append(len(r))
            lab = np.array([LETTERS.index(v.labels[i]) for i in idx])
            ks = [k for p0, k in path if p0 <= tt + 1e-6]
            k = ks[-1] if ks else 0
            best = min(int((S[kk][R[:, idx]] != lab).sum(axis=1).min()) for kk in range(max(0, k - 1), min(len(S), k + 2)))
            near = len(mt) and float(np.min(np.abs(mt - tt))) < MID_TURN
            (mid if near else settled).append(best / len(idx))
        res[n] = {
            "kept": round(float(np.mean(kept)), 2),
            "lost10": round(lost / max(1, many), 3),
            "readings": len(sizes),
            "stickers": round(float(np.mean(sizes)), 2) if sizes else 0,
            "faces": round(float(np.mean(nfaces)), 2) if nfaces else 0,
            "err_settled": round(float(np.mean(settled)), 3) if settled else None,
            "err_mid": round(float(np.mean(mid)), 3) if mid else None,
            "ms_per_frame": round(1000 * dt_ / max(1, len(frames)), 2),
        }
    return res


def load(name: str):
    mod, fn = name.split(":")
    return getattr(importlib.import_module(mod), fn)


def show(name: str, res: dict) -> None:
    keys = ["kept", "lost10", "readings", "stickers", "faces", "err_settled", "err_mid", "ms_per_frame"]
    print(f"\n{name}")
    print("sample " + " ".join(f"{k:>12}" for k in keys))
    for n, r in res.items():
        print(f"{n:>6} " + " ".join(f"{str(r[k]):>12}" for k in keys))
    mean = {k: np.mean([r[k] for r in res.values() if r[k] is not None]) for k in keys}
    print("  mean " + " ".join(f"{mean[k]:>12.3f}" for k in keys))


if __name__ == "__main__":
    data = pickle.load(open(os.path.join(SCANS, "detections_stickers.pkl"), "rb"))
    for name in sys.argv[1:]:
        show(name, evaluate(load(name), data))

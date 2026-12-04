"""Step 1 of BRIEF-video-decoding.md: run the video pipeline on all 6 samples and write a metrics table.

    cd backend
    .venv/Scripts/python research/harness.py --tag baseline            # fast: no tracker (~15 min)
    .venv/Scripts/python research/harness.py --tag baseline --full     # + tracker (~2 h)

Each run goes to a new folder "Sample Video/scans/runs/<date>_<time>_<tag>/" (metrics.json,
metrics.md, per-sample readings). Earlier runs are never overwritten.

Options for later steps: --assemble module:function swaps the face builder (default: the app's),
--model picks the sticker model file in data/models.

Metrics per sample (solve window = the solve as marked: typed moves' first to last turn, +-0.2 s):
- detected: stickers the model finds per read frame (mean); kept: stickers in the reading (mean)
- lost10: share of read frames with >= 10 detections that give no reading
- stickers/faces per reading (mean)
- err_settled / err_midturn: share of a reading's stickers that fit none of the cube states just
  before, at or after that moment (typed moves as the reference); mid-turn = within 0.12 s of a
  typed move's time, settled otherwise
- follows: turn at which the tracker (vision/joint.py) first leaves the true solve (--full only)
- read_s / track_s: runtime
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import importlib
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
SCANS = "D:/Claude/Cube Cam/Sample Video/scans"
VIDEOS = "D:/Claude/Cube Cam/Sample Video/1080p"
sys.path.insert(0, SCANS)

from cases import CASES  # noqa: E402  (scrambles and typed moves of samples 3-8)

import cubecam.tracking.detect as D  # noqa: E402
from cubecam.cube.model import SOLVED_COLORS, Cube  # noqa: E402
from cubecam.cube.notation import parse  # noqa: E402
from cubecam.vision.align import align  # noqa: E402
from cubecam.vision.tracker import LETTERS, _rotations, colour_costs  # noqa: E402
from cubecam.vision.video import scan_video  # noqa: E402

SAMPLES = (3, 4, 5, 6, 7, 8)
MID_TURN = 0.12


def windows() -> dict[int, tuple[float, float]]:
    """The solve of each sample, fixed once (from the typed moves on the full-video readings)."""
    p = os.path.join(SCANS, "windows.json")
    if os.path.exists(p):
        return {int(k): tuple(v) for k, v in json.load(open(p)).items()}
    out = {}
    for n in SAMPLES:
        c = CASES[n]
        scan = pickle.load(open(f"{SCANS}/scan_{n}_1080p.pkl", "rb"))
        a = align(c["scramble"], " ".join(m for _, m in c["steps"]), scan.observations, scan.duration, scan.motion, scan.fps)
        out[n] = (round(a.start - 0.2, 3), round(a.end + 0.2, 3))
    json.dump(out, open(p, "w"), indent=1)
    return out


class Recorder:
    """Counts, for every frame the reader looks at, stickers detected / faces built / kept."""

    def __init__(self):
        self.rows: list[tuple[int, int, int]] = []
        self._orig_find = D.find_stickers
        self._orig_read = D.read_faces
        self._last = 0

    def __enter__(self):
        rec = self

        def find(frame, hint=None, motion=None):
            out = rec._orig_find(frame, hint, motion)
            rec._last = len(out[0])
            return out

        def read(frame, hint=None, with_rotation=False, motion=None):
            rec._last = 0
            out = rec._orig_read(frame, hint, with_rotation, motion)
            faces = out[0]
            kept = sum(sum(s) for _, s in faces.values())
            rec.rows.append((rec._last, len(faces), kept))
            return out

        D.find_stickers, D.read_faces = find, read
        return self

    def __exit__(self, *a):
        D.find_stickers, D.read_faces = self._orig_find, self._orig_read


def truth_states(n: int):
    c = CASES[n]
    mv = parse(" ".join(m for _, m in c["steps"]))
    st = [Cube(SOLVED_COLORS).move(parse(c["scramble"]))]
    for m in mv:
        st.append(st[-1].move([m]))
    turns = np.cumsum([0] + [1 if m[0] not in "xyz" else 0 for m in mv])
    return st, mv, turns


def reading_errors(n: int, scan, a) -> tuple[list[float], list[float]]:
    """Per reading: share of its stickers that fit none of the states k-1..k+1 (best hold)."""
    st, mv, _ = truth_states(n)
    S = [np.array([LETTERS.index(ch) for ch in s.s]) for s in st]
    _, R, _ = _rotations()
    views = colour_costs(scan.observations, False, st[0].s, merge=False)
    move_t = np.array([m.t for m in a.moves if m.move[0] not in "xyz"])
    path = a.path or []
    settled, mid = [], []
    for o, v in zip(scan.observations, views):
        idx = [i for i, ch in enumerate(v.labels) if ch != "?"]
        if len(idx) < 3:
            continue
        lab = np.array([LETTERS.index(v.labels[i]) for i in idx])
        ks = [k for t0, _, k in path if t0 <= o.t + 1e-6]
        k = ks[-1] if ks else 0
        best = min(int((S[kk][R[:, idx]] != lab).sum(axis=1).min()) for kk in range(max(0, k - 1), min(len(S), k + 2)))
        e = best / len(idx)
        near = len(move_t) and float(np.min(np.abs(move_t - o.t))) < MID_TURN
        (mid if near else settled).append(e)
    return settled, mid


def follows(n: int, scan) -> tuple[int, int, float]:
    """Turn at which the tracker first leaves the true solve (vision/joint.py)."""
    from cubecam.cube.rotations import orientations
    from cubecam.vision.joint import track_joint

    rots = list(orientations().values())

    def canon(c):
        return min((c.move(r) if r else c).relative() for r in rots)

    st, mv, turns = truth_states(n)
    truth = [canon(s) for s in st]
    t = time.time()
    tr = track_joint(st[0].s, scan.observations)
    tc = Cube(st[0].s)
    got = [canon(tc)]
    for m in tr.moves:
        tc = tc.move([m.move])
        got.append(canon(tc))
    k = 0
    for g in got:
        nxt = [i for i in range(k + 1, len(truth)) if truth[i] == g]
        if nxt:
            k = nxt[0]
    return int(turns[k]), int(turns[-1]), time.time() - t


def run(tag: str, full: bool, model: str | None, assemble_fn: str | None, samples, videos: str = VIDEOS, colour_pick: bool = False, speed: bool = False) -> str:
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    out_dir = os.path.join(SCANS, "runs", f"{stamp}_{tag}")
    os.makedirs(out_dir, exist_ok=False)
    if model:
        D.MODEL_PATH = os.path.join(os.path.dirname(HERE), "data", "models", model)
        D._model.cache_clear()
    if assemble_fn:
        mod, fn = assemble_fn.split(":")
        D.assemble = getattr(importlib.import_module(mod), fn)
    if colour_pick:  # step 3: per video, the colour references that fit the inspection best
        import colourpick
        import cubecam.vision.align as AL
        import cubecam.vision.joint as JT
        globals()["colour_costs"] = colourpick.colour_costs_auto
        AL.colour_costs = colourpick.colour_costs_auto
        JT.colour_costs = colourpick.colour_costs_auto
    scan_fn = scan_video
    if speed:  # step 4: faster sticker detection (same output) + decode only the marked part
        import fastdetect
        import fastscan
        fastdetect.install()
        scan_fn = fastscan.scan_video
    win = windows()
    res = {}
    for n in samples:
        c = CASES[n]
        path = glob.glob(f"{videos}/sample-{n}_*.mp4")[0]
        t0, t1 = win[n]
        t = time.time()
        with Recorder() as rec:
            scan = scan_fn(path, method="model", start=t0, end=t1)
        read_s = time.time() - t
        pickle.dump(scan, open(os.path.join(out_dir, f"scan_{n}.pkl"), "wb"))
        sol = " ".join(m for _, m in c["steps"])
        a = align(c["scramble"], sol, scan.observations, scan.duration, scan.motion, scan.fps)
        rows = np.array(rec.rows) if rec.rows else np.zeros((0, 3))
        obs = [o for o in scan.observations if t0 <= o.t <= t1]
        per = [sum(sum(s) for _, s in o.faces.values()) for o in obs]
        nf = [len(o.faces) for o in obs]
        settled, mid = reading_errors(n, scan, a)
        many = rows[:, 0] >= 10 if len(rows) else np.zeros(0, bool)
        r = {
            "frames_read": int(len(rows)),
            "detected": round(float(rows[:, 0].mean()), 2) if len(rows) else 0,
            "kept": round(float(rows[:, 2].mean()), 2) if len(rows) else 0,
            "lost10": round(float((rows[many, 2] == 0).mean()), 3) if many.any() else None,
            "readings": len(obs),
            "stickers_per_reading": round(float(np.mean(per)), 2) if per else 0,
            "faces_per_reading": round(float(np.mean(nf)), 2) if nf else 0,
            "err_settled": round(float(np.mean(settled)), 3) if settled else None,
            "err_midturn": round(float(np.mean(mid)), 3) if mid else None,
            "n_settled": len(settled),
            "n_midturn": len(mid),
            "fit_typed": a.read_right,
            "moves_seen": sum(m.confidence is not None for m in a.moves),
            "moves": len(a.moves),
            "read_s": round(read_s, 1),
        }
        if full:
            f, total, ts = follows(n, scan)
            r.update({"follows": f, "turns": total, "track_s": round(ts, 1)})
        res[n] = r
        print(n, r, flush=True)
        json.dump({"tag": tag, "full": full, "model": model or "stickers.pt", "assemble": assemble_fn or "app", "videos": videos, "colour_pick": colour_pick, "speed": speed, "samples": res},
                  open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
    write_table(out_dir, res, tag, full)
    return out_dir


def write_table(out_dir: str, res: dict, tag: str, full: bool) -> None:
    cols = ["detected", "kept", "lost10", "stickers_per_reading", "faces_per_reading", "readings", "err_settled",
            "err_midturn", "fit_typed", "moves_seen", "read_s"] + (["follows", "track_s"] if full else [])
    lines = [f"# Metrics: {tag}", "", "| sample | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for n, r in res.items():
        cells = []
        for k in cols:
            v = r.get(k)
            if k == "moves_seen":
                v = f"{r['moves_seen']}/{r['moves']}"
            elif k == "follows" and v is not None:
                v = f"{v}/{r['turns']}"
            cells.append("" if v is None else str(v))
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    # overall: means of the per-sample values
    allc = []
    for k in cols:
        vals = [r.get(k) for r in res.values() if isinstance(r.get(k), (int, float))]
        allc.append(f"{np.mean(vals):.3g}" if vals and k not in ("moves_seen", "follows") else "")
    lines.append("| **mean** | " + " | ".join(allc) + " |")
    open(os.path.join(out_dir, "metrics.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("written to", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--full", action="store_true", help="also run the tracker (slow)")
    ap.add_argument("--model")
    ap.add_argument("--assemble", help="module:function to use instead of the app's face builder")
    ap.add_argument("--samples", default=",".join(map(str, SAMPLES)))
    ap.add_argument("--videos", default=VIDEOS, help="folder with sample-<n>_*.mp4 copies")
    ap.add_argument("--colour-pick", action="store_true", help="step 3: pick colour references per video")
    ap.add_argument("--speed", action="store_true", help="step 4: faster detection + decode only the marked part")
    ap.add_argument("--no-motion-map", action="store_true", help="the cube finder without the motion map (as before 2026-12-04 15:00)")
    a = ap.parse_args()
    if a.no_motion_map:
        import cubecam.vision.video as _V
        _V.motion_map = lambda *args, **kw: None
    run(a.tag, a.full, a.model, a.assemble, [int(x) for x in a.samples.split(",")], a.videos, a.colour_pick, a.speed)

"""Step 3.1: settled-frame gating and voting, measured on the saved detections.

A frame is settled when the cube's own motion (cubemotion.py) at it and the next frame is below
a percentile of the solve's motion. Settled frames in a row form a window; a window's reading is
the per-sticker majority of its frames. Error = share of a reading's stickers that fit none of
the cube states just before, at or after (typed moves as the reference; best hold).

    .venv/Scripts/python research/gateeval.py
"""

from __future__ import annotations

import os
import pickle
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from faceeval import readings, reference  # noqa: E402
from harness import SCANS, SAMPLES, truth_states  # noqa: E402

import faces_h  # noqa: E402
from cubecam.vision.tracker import LETTERS, _rotations, colour_costs  # noqa: E402
from cubecam.vision.video import Observation  # noqa: E402


def errors_of(labels_list, times, n, S, R):
    path, _ = reference(n)
    out = []
    for lab_s, t in zip(labels_list, times):
        idx = [i for i, ch in enumerate(lab_s) if ch != "?"]
        if len(idx) < 3:
            continue
        lab = np.array([LETTERS.index(lab_s[i]) for i in idx])
        ks = [k for p0, k in path if p0 <= t + 1e-6]
        k = ks[-1] if ks else 0
        best = min(int((S[kk][R[:, idx]] != lab).sum(axis=1).min()) for kk in range(max(0, k - 1), min(len(S), k + 2)))
        out.append(best / len(idx))
    return out


def main(fn=faces_h.assemble):
    det = pickle.load(open(os.path.join(SCANS, "detections_stickers.pkl"), "rb"))
    cm = pickle.load(open(os.path.join(SCANS, "cube_motion.pkl"), "rb"))
    _, R, _ = _rotations()
    rows = []
    for pct in (None, 50, 35, 20):
        agg = Counter()
        for n in SAMPLES:
            d = det[n]
            st, _, _ = truth_states(n)
            S = [np.array([LETTERS.index(ch) for ch in s.s]) for s in st]
            fps = d["fps"]
            t0, t1 = d["window"]
            rd = [(t, r) for t, r in readings(d["frames"], fn) if t0 <= t <= t1]
            obs = [Observation(t, *r.get("F", (["#808080"] * 9, [False] * 9)), faces=r) for t, r in rd]
            views = colour_costs(obs, False, st[0].s, merge=False)
            m = cm[n]["motion"]
            seg = m[int(t0 * fps): int(t1 * fps)]
            if pct is None:
                keep = [True] * len(rd)
            else:
                thr = np.percentile(seg, pct)
                keep = []
                for t, _ in rd:
                    i = int(round(t * fps))
                    keep.append(m[i] <= thr and m[min(i + 1, len(m) - 1)] <= thr)
            labs = [v.labels for v, k in zip(views, keep) if k]
            tms = [t for (t, _), k in zip(rd, keep) if k]
            e = errors_of(labs, tms, n, S, R)
            # windows: settled frames no more than 2 frames apart; majority per sticker
            wins, cur = [], []
            for (t, _), v, k in zip(rd, views, keep):
                if not k:
                    continue
                if cur and t - cur[-1][0] > 2.5 / fps:
                    wins.append(cur)
                    cur = []
                cur.append((t, v.labels))
            if cur:
                wins.append(cur)
            vl, vt = [], []
            for w in wins:
                lab = []
                for i in range(54):
                    c = Counter(x[1][i] for x in w if x[1][i] != "?")
                    lab.append(c.most_common(1)[0][0] if c else "?")
                vl.append("".join(lab))
                vt.append(float(np.mean([x[0] for x in w])))
            ev = errors_of(vl, vt, n, S, R)
            # coverage: typed turns with a (voted) reading between them and the next turn
            _, mt = reference(n)
            cov = sum(1 for a, b in zip(mt, list(mt[1:]) + [t1]) if any(a < x < b for x in vt))
            agg["readings"] += len(e)
            agg["err_sum"] += sum(e)
            agg["windows"] += len(ev)
            agg["verr_sum"] += sum(ev)
            agg["covered"] += cov
            agg["turns"] += len(mt)
        rows.append((pct, agg))
        print(f"gate {'none' if pct is None else f'<= {pct}th pct'}: readings {agg['readings']}, error {agg['err_sum']/max(1,agg['readings']):.3f} | "
              f"windows {agg['windows']}, voted error {agg['verr_sum']/max(1,agg['windows']):.3f} | turns followed by a window {agg['covered']}/{agg['turns']}", flush=True)
    return rows


if __name__ == "__main__":
    main()

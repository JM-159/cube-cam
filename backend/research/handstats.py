"""Stage A1 of PROMPT-hand-tracking.md: the measurements on handtrack.py's output.

    .venv-hands/Scripts/python research/handstats.py <times.json> <dir with sample_<n>.npz> <out.json>

Frames: those of the marked solve. Settled / mid-turn, two ways:
- by motion (the existing signal): the cube crop's motion above the solve's 35th percentile, as the
  decoder has it (decoder.CUBE_MOVE_PCT) = mid-turn. By construction 65% of the frames.
- by turn: within 0.12 s of a typed turn's time (harness.MID_TURN).
Hands: two detections whose middles are closer than half a hand are one hand found twice (the better
score is kept).  Left/right by MediaPipe's own label; if both carry the same label the lower score
takes the other one.
Flicks: peaks of fingertip speed (hand sizes per second; the fastest of the 10 fingertips, in the
picture, smoothed over ~50 ms; nothing across frames where the hand was lost), at least 80 ms apart.
For a range of heights: typed turns with a flick within 150 ms, and the same with the flicks shifted
round the solve by a random amount (chance).  The turn times are the app's estimate, partly placed by
the picture's motion - not ground truth.  The cube crop's own motion peaks are put through the same
test: hands are only worth it for timing if they beat what the app has already.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

TIPS = [4, 8, 12, 16, 20]
PALM = [0, 5, 9, 13, 17]
MID_TURN, MOVE_PCT, NEAR, GAP = 0.12, 35, 0.150, 0.08
RNG = np.random.default_rng(0)


def hands(d) -> tuple[np.ndarray, np.ndarray, int]:
    """(found T x 2, xy T x 2 x 21 x 2) with slot 0 = MediaPipe's Left, 1 = Right; and how many doubles."""
    found, xy, side, score = d["found"].copy(), d["xy"], d["side"], d["score"]
    T = len(found)
    F, P = np.zeros((T, 2), bool), np.full((T, 2, 21, 2), np.nan)
    dup = 0
    for k in range(T):
        idx = [s for s in (0, 1) if found[k, s]]
        if len(idx) == 2:
            c = [xy[k, s][PALM].mean(0) for s in idx]
            size = max(np.ptp(xy[k, s], axis=0).max() for s in idx)
            if np.linalg.norm(c[0] - c[1]) < 0.5 * size:
                dup += 1
                idx = [max(idx, key=lambda s: score[k, s])]
        idx.sort(key=lambda s: -score[k, s])
        for s in idx:
            h = 0 if side[k, s] == "Left" else 1
            if F[k, h]:
                h = 1 - h
            F[k, h], P[k, h] = True, xy[k, s]
    return F, P, dup


def longest(gone: np.ndarray) -> int:
    best = run = 0
    for g in gone:
        run = run + 1 if g else 0
        best = max(best, run)
    return best


def tip_speed(F, P, fps) -> np.ndarray:
    """Fastest fingertip per frame, hand sizes per second (nan where no hand is followed)."""
    size = np.nanmedian(np.linalg.norm(P[:, :, 9] - P[:, :, 0], axis=-1))   # wrist to middle knuckle
    tips = P[:, :, TIPS]
    v = np.full(len(F), np.nan)
    s = np.linalg.norm(np.diff(tips, axis=0), axis=-1) / size * fps
    # a jump of the whole hand by more than its size in one frame is a mix-up, not a movement
    jump = np.linalg.norm(np.diff(P[:, :, 0], axis=0), axis=-1) > size
    s[jump] = np.nan
    ok = ~np.isnan(s).all(axis=(1, 2))
    if not ok.any():
        return v
    v[1:][ok] = np.nanmax(s[ok].reshape(ok.sum(), -1), axis=1)
    w = max(1, int(round(0.05 * fps)))
    good = ~np.isnan(v)
    num = np.convolve(np.where(good, v, 0), np.ones(w), "same")
    den = np.convolve(good.astype(float), np.ones(w), "same")
    return np.where(good & (den > 0), num / np.maximum(den, 1), np.nan)


def peaks(v, t, height) -> np.ndarray:
    x = np.where(np.isnan(v), -1, v)
    cand = [k for k in range(1, len(x) - 1) if x[k] >= height and x[k] >= x[k - 1] and x[k] > x[k + 1]]
    out: list[int] = []
    for k in sorted(cand, key=lambda k: -x[k]):
        if all(abs(t[k] - t[j]) >= GAP for j in out):
            out.append(k)
    return np.array(sorted(t[k] for k in out))


def match(turns, fl) -> int:
    """Turns with a flick of their own within NEAR (each flick used once, in time order)."""
    i = n = 0
    for a in turns:
        while i < len(fl) and fl[i] < a - NEAR:
            i += 1
        if i < len(fl) and fl[i] <= a + NEAR:
            n, i = n + 1, i + 1
    return n


def near(a, b) -> np.ndarray:
    return np.zeros(len(a), bool) if len(b) == 0 else np.abs(a[:, None] - b[None]).min(1) <= NEAR


def flicktest(turns, fl, t0, t1) -> dict:
    sh = []
    for _ in range(200):
        s = np.sort((fl - t0 + RNG.uniform(1, t1 - t0 - 1)) % (t1 - t0) + t0)
        sh.append((near(turns, s).sum(), match(turns, s)))
    sh = np.mean(sh, axis=0)
    return {"turns": len(turns), "flicks": len(fl), "hit": int(near(turns, fl).sum()), "hit_chance": float(sh[0]),
            "own": match(turns, fl), "own_chance": float(sh[1]), "flicks_without_turn": int((~near(fl, turns)).sum())}


def main(times: str, d: str, out: str) -> None:
    info = json.load(open(times))
    res, flick = {}, {}
    for n in sorted(int(k) for k in info):
        p = os.path.join(d, f"sample_{n}.npz")
        if not os.path.exists(p):
            continue
        z, i = np.load(p), info[str(n)]
        t0, t1 = i["window"]
        fps = float(z["fps"])
        F, P, dup = hands(z)
        t = z["t"]
        use = (t >= t0) & (t <= t1)
        F, P, t = F[use], P[use], t[use]
        turn_all = [(m[1], m[2] is not None) for m in i["moves"] if m[0][0] not in "xyz"]
        turns = np.array(sorted(a for a, _ in turn_all))
        seen = np.array(sorted(a for a, s in turn_all if s))
        m = np.array(i["motion"])[np.clip((t * i["motion_fps"]).round().astype(int), 0, len(i["motion"]) - 1)]
        moving = m > np.percentile(m, MOVE_PCT)
        mid = np.abs(t[:, None] - turns[None]).min(1) <= MID_TURN
        f = lambda sel: [round(float(x), 3) for x in (F[sel, 0].mean(), F[sel, 1].mean(), F[sel].all(1).mean(), F[sel].any(1).mean())]  # noqa: E731
        res[n] = {"frames": len(t), "dup": dup, "all": f(slice(None)),
                  "motion_settled": f(~moving), "motion_mid": f(moving), "turn_settled": f(~mid), "turn_mid": f(mid),
                  "n": {"motion_settled": int((~moving).sum()), "motion_mid": int(moving.sum()), "turn_settled": int((~mid).sum()), "turn_mid": int(mid.sum())},
                  "longest_s": [round(longest(x) / fps, 2) for x in (~F[:, 0], ~F[:, 1], ~F.any(1), ~F.all(1))],
                  "longest_frames": [longest(x) for x in (~F[:, 0], ~F[:, 1], ~F.any(1), ~F.all(1))]}
        v = tip_speed(F, P, fps)
        flick[n] = {}
        for name, sig in (("hands", v), ("cube motion", m)):
            for q in (50, 70, 85):
                fl = peaks(sig, t, np.nanpercentile(sig, q)) if not np.isnan(sig).all() else np.array([])
                flick[n][f"{name}>{q}"] = {"all": flicktest(turns, fl, t0, t1), "seen": flicktest(seen, fl, t0, t1)}
    tot = {}
    for k in ("motion_settled", "motion_mid", "turn_settled", "turn_mid"):
        w = np.array([r["n"][k] for r in res.values()])
        tot[k] = (np.array([r[k] for r in res.values()]) * w[:, None]).sum(0) / w.sum()
    tot["all"] = np.average([r["all"] for r in res.values()], axis=0, weights=[r["frames"] for r in res.values()])
    print("share of frames: L / R / both / any")
    for n, r in res.items():
        print(f"{n:>3} all {r['all']}  motion: settled {r['motion_settled']} mid {r['motion_mid']}  turn: settled {r['turn_settled']} mid {r['turn_mid']}"
              f"  lost longest s L/R/neither found/not both {r['longest_s']} dup {r['dup']}")
    for k, x in tot.items():
        print(f"  {k}: {[round(float(y), 3) for y in x]}")
    for key in next(iter(flick.values())):
        for which in ("all", "seen"):
            a = {f: sum(x[key][which][f] for x in flick.values()) for f in ("turns", "flicks", "hit", "hit_chance", "own", "own_chance", "flicks_without_turn")}
            print(f"  {key:15s} {which:4s}: turns {a['turns']}, flicks {a['flicks']}, near one {a['hit'] / a['turns']:.1%} (chance {a['hit_chance'] / a['turns']:.1%}),"
                  f" own flick {a['own'] / a['turns']:.1%} (chance {a['own_chance'] / a['turns']:.1%}), flicks without a turn {a['flicks_without_turn']}")
    json.dump({"coverage": res, "total": {k: [round(float(y), 3) for y in x] for k, x in tot.items()}, "flicks": flick}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])

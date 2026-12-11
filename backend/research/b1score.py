"""Stage B1 of PROMPT-hand-tracking.md: CubeCheck (cubecheckrun.py) against the app's reader (b1app.py), on
the same frames of the marked solves.

    .venv/Scripts/python research/b1score.py <times.json> <dir with app/ and cubecheck/> [samples...]

Metrics as in harness.py: a reading = three or more stickers; its error = the share of its stickers that fit
none of the cube states just before, at or after that moment (typed moves, the best of 24 holds).  Mid-turn =
within 0.12 s of a typed turn, settled otherwise ("turn"); also by the cube crop's motion above the solve's
35th percentile ("motion").  Where the cube is in the solve at each moment comes from lining the typed moves
up with readings (cubecam.vision.align): with the app's own readings ("app clock"), which favours the app, and
with CubeCheck's ("cc clock"), which favours CubeCheck.  `wrong`: the same error against a state half a solve
away = what luck and the free choice of hold give with that many stickers.
"""

from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from harness import CASES, MID_TURN, truth_states  # noqa: E402

from cubecam.vision.align import align  # noqa: E402
from cubecam.vision.colors import PROTOTYPES  # noqa: E402
from cubecam.vision.tracker import LETTERS, _rotations, colour_costs_picked  # noqa: E402
from cubecam.vision.video import Observation  # noqa: E402

CLS = "URFDLBx"
TO_LETTER = {"U": "W", "R": "R", "F": "G", "D": "Y", "L": "O", "B": "B"}
HEX = {c: "#%02x%02x%02x" % tuple(int(v) for v in PROTOTYPES[c]) for c in LETTERS}
GREY = "#808080"


def cc_letters(z, k: int) -> list[str]:
    """27 letters (faces U, R, F), '?' = covered or the face not usable."""
    if not z["found"][k]:
        return ["?"] * 27
    a = z["probs"][k].argmax(1)
    return ["?" if a[j] == 6 or not z["face"][k][j // 9] else TO_LETTER[CLS[a[j]]] for j in range(27)]


def observations(which: str, d: str, n: int, duration=None):
    """(times of every frame, reading number per frame or -1, observations, labels 54 per reading, detections)"""
    start = truth_states(n)[0][0].s
    if which == "app":
        rec = pickle.load(open(f"{d}/app/sample_{n}.pkl", "rb"))
        t = np.array([r["t"] for r in rec])
        num, obs = np.full(len(t), -1), []
        for j, r in enumerate(rec):
            if r["faces"]:
                num[j] = len(obs)
                f = r["faces"].get("F", ([GREY] * 9, [False] * 9))
                obs.append(Observation(round(r["t"], 3), f[0], f[1], faces=r["faces"], rotation=r["rotation"], odd=r["odd"]))
        return t, num, obs, [v.labels for v in colour_costs_picked(obs, False, start, merge=False)]
    z = {k: v for k, v in np.load(f"{d}/cubecheck/sample_{n}.npz").items()}
    t = z["t"]
    num, obs, lab = np.full(len(t), -1), [], []
    for j in range(len(t)):
        s = cc_letters(z, j)
        if sum(x != "?" for x in s) < 3:
            continue
        num[j] = len(obs)
        faces = {f: ([HEX.get(x, GREY) for x in s[b:b + 9]], [x != "?" for x in s[b:b + 9]]) for f, b in (("U", 0), ("R", 9), ("F", 18)) if any(x != "?" for x in s[b:b + 9])}
        f = faces.get("F", ([GREY] * 9, [False] * 9))
        obs.append(Observation(round(float(t[j]), 3), f[0], f[1], faces=faces))
        lab.append("".join(s) + "?" * 27)
    return t, num, obs, lab


def errors(labels, times, path, S, R, shift=0) -> tuple[np.ndarray, np.ndarray]:
    """Per reading: stickers read, and how many fit none of the states around that moment."""
    starts = np.array([p[0] for p in path])
    ks = np.array([p[2] for p in path])
    n, bad = np.zeros(len(labels), int), np.zeros(len(labels), int)
    for j, (lab, t) in enumerate(zip(labels, times)):
        idx = [i for i, ch in enumerate(lab) if ch != "?"]
        n[j] = len(idx)
        if len(idx) < 3:
            continue
        x = np.array([LETTERS.index(lab[i]) for i in idx])
        p = np.searchsorted(starts, t + 1e-6, side="right") - 1
        k = int(ks[p]) if p >= 0 else 0
        k = (k + shift) % len(S)
        bad[j] = min(int((S[q][R[:, idx]] != x).sum(1).min()) for q in range(max(0, k - 1), min(len(S), k + 2)))
    return n, bad


def main(times: str, d: str, samples: list[int]) -> None:
    info = json.load(open(times))
    _, R, _ = _rotations()
    res = {}
    for s in samples:
        i = info[str(s)]
        t0, t1 = i["window"]
        c = CASES[s]
        st, mv, _ = truth_states(s)
        S = [np.array([LETTERS.index(ch) for ch in x.s]) for x in st]
        turns = np.array([m[1] for m in i["moves"] if m[0][0] not in "xyz"])
        data = {w: observations(w, d, s) for w in ("app", "cc")}
        assert np.allclose(data["app"][0], data["cc"][0]), "not the same frames"
        t = data["app"][0]
        use = (t >= t0) & (t <= t1)
        mid = np.abs(t[:, None] - turns[None]).min(1) < MID_TURN
        m = np.array(i["motion"])[np.clip((t * i["motion_fps"]).round().astype(int), 0, len(i["motion"]) - 1)]
        moving = m > np.percentile(m[use], 35)
        det = np.array([r["detected"] for r in pickle.load(open(f"{d}/app/sample_{s}.pkl", "rb"))])
        al = {}
        for w in ("app", "cc"):
            o = data[w][2]
            fps = i["motion_fps"]
            al[w] = align(c["scramble"], " ".join(x for _, x in c["steps"]), o, len(i["motion"]) / fps, i["motion"], fps) if len(o) > 5 else None
        r = {"frames": int(use.sum()), "moves": len(mv)}
        rows = {}
        for w in ("app", "cc"):
            _, num, obs, lab = data[w]
            kept = np.array([sum(ch != "?" for ch in lab[q]) if q >= 0 else 0 for q in num])
            has = kept >= 3
            q = {"read": has, "kept": kept}
            for clock in ("app", "cc"):
                if al[clock] is None or not al[clock].path:
                    continue
                n_, b = errors(lab, [x.t for x in obs], al[clock].path, S, R)
                _, bw = errors(lab, [x.t for x in obs], al[clock].path, S, R, shift=len(S) // 2)
                q["bad_" + clock] = np.array([b[x] if x >= 0 else 0 for x in num])
                q["wrong_" + clock] = np.array([bw[x] if x >= 0 else 0 for x in num])
            rows[w] = q
            r[w] = {"fit_typed": round(al[w].read_right, 3) if al[w] else None, "moves_seen": sum(x.confidence is not None for x in al[w].moves) if al[w] else 0}
        both = rows["app"]["read"] & rows["cc"]["read"]
        for name, sel in (("all", use), ("turn settled", use & ~mid), ("turn mid", use & mid), ("motion settled", use & ~moving), ("motion mid", use & moving)):
            for w in ("app", "cc"):
                q = rows[w]
                has = q["read"] & sel
                x = {"frames": int(sel.sum()), "readings": int(has.sum()), "stickers": int(q["kept"][has].sum()),
                     "det10": int((sel & (det >= 10)).sum()), "det10_read": int((has & (det >= 10)).sum()), "both": int((both & sel).sum())}
                for clock in ("app", "cc"):
                    if "bad_" + clock in q:
                        x["bad_" + clock] = int(q["bad_" + clock][has].sum())
                        x["wrong_" + clock] = int(q["wrong_" + clock][has].sum())
                        e = q["bad_" + clock][has] / q["kept"][has]
                        x["perreading_" + clock] = float(e.sum())
                        bs = both & sel
                        x["both_bad_" + clock], x["both_stickers"] = int(q["bad_" + clock][bs].sum()), int(q["kept"][bs].sum())
                r[w][name] = x
        res[s] = r
        print(s, "app fit", r["app"]["fit_typed"], "seen", r["app"]["moves_seen"], "| cc fit", r["cc"]["fit_typed"], "seen", r["cc"]["moves_seen"], "of", len(mv), flush=True)
    json.dump(res, open(f"{d}/scores.json", "w"), indent=1)
    table(res)


def table(res: dict) -> None:
    def add(w, name):
        out: dict = {}
        for r in res.values():
            for k, v in r[w][name].items():
                out[k] = out.get(k, 0) + v
        return out
    f = lambda a, b: f"{a / b:6.1%}" if b else "   -  "  # noqa: E731
    for name in ("all", "turn settled", "turn mid", "motion settled", "motion mid"):
        print("==", name)
        for w in ("app", "cc"):
            for label, x in [(str(s), r[w][name]) for s, r in res.items()] + [("TOTAL", add(w, name))] if name != "all" else [(str(s), r[w][name]) for s, r in res.items()] + [("TOTAL", add(w, name))]:
                if name.startswith("motion") and label != "TOTAL":
                    continue
                print(f"  {w:3s} {label:>5s}: frames {x['frames']:5d} read {f(x['readings'], x['frames'])} of >=10 det {f(x['det10_read'], x['det10'])}"
                      f" stickers/reading {x['stickers'] / max(x['readings'], 1):5.2f} /frame {x['stickers'] / max(x['frames'], 1):5.2f}"
                      f" | err app clock {f(x.get('bad_app', 0), x['stickers'])} (luck {f(x.get('wrong_app', 0), x['stickers'])}) cc clock {f(x.get('bad_cc', 0), x['stickers'])}"
                      f" | per reading app clock {f(x.get('perreading_app', 0), x['readings'])} cc {f(x.get('perreading_cc', 0), x['readings'])}"
                      f" | both read {x['both']}: {f(x.get('both_bad_app', 0), x.get('both_stickers', 0))} / {f(x.get('both_bad_cc', 0), x.get('both_stickers', 0))}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]] or list(range(3, 14)))

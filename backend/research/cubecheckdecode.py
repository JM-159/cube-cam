"""CubeCheck's sticker readings (cubecheckrun.py) in the whole-solve decoder, against the app's readings.

    .venv/Scripts/python research/cubecheckdecode.py <variant> <out dir> <samples> [probs dir] [bonus]

Variants (fixed before looking at any result):
  scan    the readings the decoder has used so far (the app's scan of the marked solve)
  app     the app's reader on every frame (b1app.py), the fullest reading in each 0.1 s
  cc      CubeCheck, stickers it is >= 0.9 sure of, the fullest reading in each 0.1 s
  ccbox   as cc, but only where its corners make a cube (miss < 0.15): keeps out the flat-on views it gets wrong
  mix     ccbox; the app's reading in the 0.1 s stretches without one
The hold's direction comes from CubeCheck's corners (no perspective).  Everything else as decoder_mae.py (beam 300);
with a probs dir, VideoMAE's turn guesses as well.  Reads only saved readings, no video.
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

import colourpick  # noqa: E402
import decoder as DEC  # noqa: E402
import decoder_mae as DM  # noqa: E402
from cubecam.cube.model import Cube  # noqa: E402
from cubecam.cube.notation import parse  # noqa: E402
from cubecam.cube.model import FACES  # noqa: E402
from cubecam.tracking.faces3d import _ROTS, CANON  # noqa: E402
from cubecam.vision.tracker import LETTERS, Seen, _rotations  # noqa: E402
from cubecam.vision.video import Observation  # noqa: E402

B1 = f"{DM.SCANS}/cubecheck/2026-12-10"
BAR, BOX, BIN = 0.9, 0.15, 0.1
CLS, TO = "URFDLB", {"U": "W", "R": "R", "F": "G", "D": "Y", "L": "O", "B": "B"}


def box_miss(p: np.ndarray) -> float:
    """How far the corners are from three edges of a box (worst corner / longest edge)."""
    C = p[6]
    a, b, v = p[1] - C, p[3] - C, p[5] - C
    m = max(np.linalg.norm(p[2] - (C + a + b)), np.linalg.norm(p[4] - (C + b + v)), np.linalg.norm(p[0] - (C + a + v)))
    return m / max(np.linalg.norm(x) for x in (a, b, v))


def hold_matrix(p: np.ndarray) -> list[list[float]]:
    """Cube -> camera (x right, y down, z away), from the seven corners without perspective."""
    C = p[6]
    right = (p[3] - p[2]) + (C - p[1]) + (p[5] - p[0])
    down = (p[5] - C) + (p[0] - p[1]) + (p[4] - p[3])
    away = (p[3] - C) + (p[4] - p[5]) + (p[2] - p[1])
    u, _, vt = np.linalg.svd(np.stack([right, down, away], 1), full_matrices=False)
    m = u @ vt
    return np.vstack([m, np.cross(m[0], m[1])]).tolist()


def app_names(labels: str, m: list) -> tuple[str, list]:
    """CubeCheck calls its three faces U, R, F whatever the view; name them as the app does, by which way they
    point (U up, F to the camera, R right), so hold and VideoMAE's turns mean the same for both readers."""
    M = np.array(m)
    Q = max(_ROTS, key=lambda q: np.trace(M @ q))
    of = {g: next(f for f in FACES if np.allclose(CANON[f], Q @ CANON[g])) for g in FACES}  # new name -> CubeCheck's
    for perm in _rotations()[1]:
        if all(FACES[perm[FACES.index(g) * 9 + 4] // 9] == of[g] for g in FACES):
            return "".join(labels[i] for i in perm), (M @ Q).tolist()
    raise ValueError("no such turn")


def seen_from(labels: str) -> Seen:
    cost = np.ones((54, 6))
    for i, ch in enumerate(labels):
        if ch != "?":
            cost[i, LETTERS.index(ch)] = 0
    return Seen(0, 0, cost, np.array([ch != "?" for ch in labels], float), labels)


def fullest(items):
    """The (t, labels, rotation, odd) with the most stickers in each stretch of BIN seconds."""
    best = {}
    for it in items:
        k, n = int(it[0] / BIN), sum(c != "?" for c in it[1])
        if n >= 3 and (k not in best or n > best[k][0]):
            best[k] = (n, it)
    return {k: v[1] for k, v in best.items()}


def app_readings(n: int, start: str, win) -> dict:
    rec = [r for r in pickle.load(open(f"{B1}/app/sample_{n}.pkl", "rb")) if r["faces"] and win[0] - 1.5 <= r["t"] <= win[1] + .5]
    grey = (["#808080"] * 9, [False] * 9)
    obs = [Observation(r["t"], *r["faces"].get("F", grey), faces=r["faces"], rotation=r["rotation"], odd=r["odd"]) for r in rec]
    seen = colourpick.colour_costs_auto(obs, False, start, merge=False)
    return fullest([(o.t, v.labels, o.rotation, o.odd) for o, v in zip(obs, seen)])


def cc_readings(n: int, win, box: bool) -> dict:
    z = {k: v for k, v in np.load(f"{B1}/cubecheck/sample_{n}.npz").items()}
    out = []
    for j, t in enumerate(z["t"]):
        if not z["found"][j] or not win[0] - 1.5 <= t <= win[1] + .5 or (box and box_miss(z["corners"][j]) >= BOX):
            continue
        a, p = z["probs"][j].argmax(1), z["probs"][j].max(1)
        lab = "".join("?" if a[k] == 6 or p[k] < BAR or not z["face"][j][k // 9] else TO[CLS[a[k]]] for k in range(27))
        out.append((float(t), *app_names(lab + "?" * 27, hold_matrix(z["corners"][j])), 0))
    return fullest(out)


def readings(variant: str, n: int, start: str, win):
    r = {}
    if variant in ("app", "mix"):
        r.update(app_readings(n, start, win))
    if variant != "app":
        r.update(cc_readings(n, win, variant != "cc"))
    obs, seen = [], []
    for k in sorted(r):
        t, lab, rot, odd = r[k]
        o = Observation(t, [], [], rotation=rot, odd=odd)
        o.labels = lab
        obs.append(o)
    return obs


def labelled(observations, mirror=False, start=None, merge=True):
    out = []
    for o in observations:
        s = seen_from(o.labels)
        s.t0 = s.t1 = o.t
        out.append(s)
    return out


def decode(variant, n, probs_dir, bonus, beam=300):
    case, scan, obs, win, cm = DM._inputs(n)
    start = Cube().move(parse(case["scramble"]))
    DEC.J.colour_costs = colourpick.colour_costs_auto
    if variant != "scan":
        obs = readings(variant, n, start.s, win)
        DEC.J.colour_costs = labelled
    guesses = DM.guessed_turns(os.path.join(probs_dir, f"sample_{n}.npz")) if probs_dir else []
    dec = DM.MaeDecoder(start.s, obs, scan.motion, scan.fps, beam=beam, cube_motion=cm, solve=win, guesses=guesses, bonus=bonus)
    n_st = [sum(c != "?" for c in v.labels) for v in dec.views]
    r = dec.decode()
    return {**DM.score(r["moves"], start, case), "joined": r["joined"], "views": r["views"], "stickers_per_view": round(float(np.mean(n_st)), 1),
            "runtime_s": r["runtime_s"], "moves": " ".join(r["moves"])}


if __name__ == "__main__":
    variant, dst = sys.argv[1:3]
    probs, bonus = (sys.argv[4], float(sys.argv[5])) if len(sys.argv) > 5 else (None, 0.0)
    os.makedirs(dst, exist_ok=True)
    name = variant + ("-mae" + os.path.basename(probs.rstrip("/")) if probs else "")
    res = {}
    for n in [int(x) for x in sys.argv[3].split(",")]:
        res[n] = decode(variant, n, probs, bonus)
        print(name, n, {k: v for k, v in res[n].items() if k != "moves"}, flush=True)
        json.dump(res, open(os.path.join(dst, f"{name}.json"), "w"), indent=1)

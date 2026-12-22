"""cubecam.vision.wholesolve on saved readings (cubecheckrun.py, b1app.py), and the typed moves under the same model:
``truth_path`` tells search failures (typed moves cheaper than those found) from reading failures."""

from __future__ import annotations

import json
import os
import pickle
import sys
from dataclasses import dataclass, replace  # noqa: F401

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from cubecam.cube.model import SOLVED_COLORS, Cube  # noqa: E402
from cubecam.cube.notation import parse  # noqa: E402
from cubecam.cube.rotations import orientations  # noqa: E402
from cubecam.tracking import cubecheck as CCK  # noqa: E402
from cubecam.vision import wholesolve as W  # noqa: E402
from cubecam.vision.tracker import LETTERS, colour_costs_picked  # noqa: E402
from cubecam.vision.video import Observation  # noqa: E402

SCANS = "D:/Claude/Cube Cam/Sample Video/scans"


@dataclass
class Par(W.Par):
    app: float = 0.0        # weight of the app's own reader next to CubeCheck (0 = not used)


def motions() -> dict:
    out = pickle.load(open(f"{SCANS}/cube_motion.pkl", "rb"))
    for k, v in json.load(open(f"{SCANS}/hands/2026-12-10/times.json")).items():
        out.setdefault(int(k), {"motion": v["motion"], "fps": v["motion_fps"]})
    return out


def load(n: int, d: str):
    z = {k: v for k, v in np.load(f"{d}/cubecheck/sample_{n}.npz").items()}
    p = f"{d}/app/sample_{n}.pkl"
    return z, (pickle.load(open(p, "rb")) if os.path.exists(p) else None)


def evidence(data, start: str, win, par: Par, motion=None) -> W.Evidence:
    z, rec = data
    W.OWN_WEIGHT = par.app or W.OWN_WEIGHT
    looks = [CCK.look(float(t), z["corners"][j], z["face"][j], z["probs"][j]) for j, t in enumerate(z["t"]) if z["found"][j]]
    if rec is not None and par.app > 0:
        grey = (["#808080"] * 9, [False] * 9)
        rec = [r for r in rec if r["faces"] and r["rotation"] is not None]
        obs = [Observation(r["t"], *r["faces"].get("F", grey), faces=r["faces"], rotation=r["rotation"], odd=r["odd"]) for r in rec]
        looks += [W.from_costs(o.t, np.array(o.rotation), s.cost, s.weight, par) for o, s in zip(obs, colour_costs_picked(obs, False, start, merge=False))]
    return W.gather(looks, float(z["fps"]), win, par, motion)


def decode(ev: W.Evidence, start: str, par: Par, device=None) -> dict:
    f = W.find(start, ev, par, device=device)
    if f is None:
        return {"joined": False, "cost": float("inf"), "moves": [], "per": [], "conf": 0.0}
    return {"joined": True, "cost": f.cost * len(ev.logs) * par.bin, "moves": [(t, m) for t, m, _, _ in f.moves], "holds": [h for _, _, h, _ in f.moves],
            "per": [c for *_, c in f.moves], "conf": f.sure, "found": f}


def typed_states(case):
    """Own-frame cubes along the typed solve (one per typed turn or slice; rotations change nothing)."""
    _, perms, *_ = W.tables()
    rots = [r.split() for r in orientations().values()]

    def up(c):
        for r in rots:
            x = c.move(r)
            if x.s[4::9] == SOLVED_COLORS[4::9]:
                return np.array([LETTERS.index(ch) for ch in x.s], np.int8)

    c = Cube().move(parse(case["scramble"]))
    S, M, at = [up(c)], [], []
    for i, m in enumerate(parse(" ".join(x for _, x in case["steps"]))):
        c = c.move([m])
        u = up(c)
        if (u == S[-1]).all():
            continue
        M.append(next(k for k in range(27) if (S[-1][perms[k]] == u).all()))
        S.append(u), at.append(i)
    return np.array(S), M, at


def truth_path(ev: W.Evidence, case, par: Par, device=None):
    """Cheapest way that makes exactly the typed moves: (cost, step of each move, hold per step, cube per step)."""
    s = W.Search(ev, par, device)
    D = s.dev
    S, M, _ = typed_states(case)
    St, mv, K = torch.tensor(S, device=D), torch.tensor(M, device=D), len(S)
    a = torch.full((K, 24), float("inf"), device=D)
    a[0] = 0
    hist = []
    for b in range(s.n):
        mn = a.min(1, keepdim=True)
        h = torch.minimum(a, mn.values + par.hold)
        frm = torch.where(a <= mn.values + par.hold, torch.arange(24, device=D)[None].expand(K, 24), mn.indices.expand(K, 24))
        new, src = h.clone(), torch.zeros(K, 24, dtype=torch.long, device=D)
        if ev.ok[b]:
            base = s.cost(b)[mv]
            c1, c2 = h[:-1] + base, torch.gather(h[:-1], 1, s.tr[mv]) + base + s.extra[mv][:, None]
            c = torch.minimum(c1, c2)
            sel = c < new[1:]
            src[1:] = torch.where(sel, torch.where(c1 <= c2, 1, 2), 0)
            new[1:] = torch.where(sel, c, new[1:])
        a = new + s.ev(b, St)
        hist.append((frm, src))
    k, r = K - 1, int(a[K - 1].argmin())
    cost = float(a[K - 1, r])
    when, holds, states = [0] * (K - 1), [0] * s.n, [0] * s.n
    for b in range(s.n - 1, -1, -1):
        holds[b], states[b] = r, k
        frm, src = hist[b]
        x = int(src[k, r])
        if x:
            when[k - 1] = b
            if x == 2:
                r = int(s.tr[M[k - 1], r])
            k -= 1
        r = int(frm[k, r])
    return cost, when, holds, states

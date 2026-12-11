"""The whole-solve decoder (decoder.py) with VideoMAE's turn guesses as a move prior.

VideoMAE (train_videomae.py) reads the cube crop and says, per frame, which turn is happening, in the
solver's own notation (R, U', M, Rw, x ...) - it can't keep the cube consistent and outputs too many
turns. The decoder keeps the cube consistent with the sticker readings but has no idea which turn is
likely. Here each decoder hypothesis between two readings gets cheaper for every turn VideoMAE also
saw in that time:

- VideoMAE's frames -> turns: runs of the same most-likely class, at least MIN_LEN frames, placed at
  the run's middle; each turn becomes the face turns the decoder uses (M -> R L', Rw -> L, x -> none).
- the time between two readings (from one reading's start to the next one's) holds the guessed turns
  whose middle falls in it; every guessed turn falls in exactly one such stretch.
- the guesses are in the solver's frame, the decoder's turns in the cube's own frame; the hold the
  decoder is trying (which cube face points where) and a fixed solver->camera turn (FRAME, found on
  sample 3 by `calibrate`) map one onto the other.
- per stretch: a decoded turn on the same face and in the same direction as a guess costs BONUS less,
  on the same face but in another direction BONUS / 2 less (each guess used once); and the stretch may
  hold as many turns as VideoMAE saw there (up to MAX_STEP) even if the timing rule allowed fewer.

    .venv/Scripts/python research/decoder_mae.py calibrate <probs dir>
    .venv/Scripts/python research/decoder_mae.py run <probs dir> <tag> <samples> [bonus] [beam]
       (probs dir: from maeprobs.py; bonus 0 = the plain decoder on the same readings)
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import decoder as DEC  # noqa: E402
from cubecam.cube.model import FACES, SOLVED_COLORS, Cube  # noqa: E402
from cubecam.cube.notation import invert, parse  # noqa: E402
from decoder import Decoder, Node, _undoes, edit_distance, normalise, own_frame_turns  # noqa: E402

SV = "D:/Claude/Cube Cam/Sample Video"
SCANS = f"{SV}/scans"
REAL = f"{SV}/synth/real_crops"
MIN_LEN = 2          # frames a run must last to count as a turn (evalturns uses max(2, fps/30))
BONUS = 0.6
SUFFIX = ["", "'", "2"]
# solver's frame -> the decoder's held frame: (rotation applied to the faces, mirrored left/right)
FRAME: tuple[str, bool] = ("y2", False)  # calibrate on sample 3: y2 28, mirror 35, none 40

WIDE = {"Rw": "L", "Lw": "R", "Uw": "D", "Dw": "U", "Fw": "B", "Bw": "F"}
SLICE = {"M": ("R", "L'"), "E": ("U", "D'"), "S": ("F'", "B")}


def face_turns(move: str) -> list[str]:
    """One move in the solver's notation -> the face turns it is in the cube's frame (rotations: none)."""
    base = move.rstrip("'2")
    suf = move[len(base):]
    if base in ("r", "l", "u", "d", "f", "b"):
        base = base.upper() + "w"
    if base in ("x", "y", "z"):
        return []
    if base in WIDE:
        return [WIDE[base] + suf]
    if base in SLICE:
        out = []
        for t in SLICE[base]:
            q = {"": 1, "'": 3}[t[1:]] * {"": 1, "'": 3, "2": 2}[suf] % 4
            out.append(t[0] + {1: "", 2: "2", 3: "'"}[q])
        return out
    if base in FACES:
        return [move]
    raise ValueError(move)


def frame_map(rot: str, mirror: bool):
    """A function: face turn in the solver's frame -> face turn in the held frame."""
    c = Cube(SOLVED_COLORS).move(rot.split()) if rot else Cube(SOLVED_COLORS)
    centre = [c.s[i * 9 + 4] for i in range(6)]
    to = {FACES[[SOLVED_COLORS[j * 9 + 4] for j in range(6)].index(centre[i])]: FACES[i] for i in range(6)}

    def f(t: str) -> str:
        face, suf = t[0], t[1:]
        if mirror:
            face = {"R": "L", "L": "R"}.get(face, face)
            suf = {"": "'", "'": "", "2": "2"}[suf]
        return to[face] + suf
    return f


def guessed_turns(npz: str) -> list[tuple[float, str]]:
    """(time, class) per run of one most-likely class lasting MIN_LEN frames or more."""
    d = np.load(npz)
    cls = list(d["classes"])
    am = d["probs"].argmax(1)
    out, i = [], 0
    while i < len(am):
        j = i
        while j < len(am) and am[j] == am[i]:
            j += 1
        if am[i] != 0 and j - i >= MIN_LEN:
            out.append((float(d["t_start"]) + (i + j - 1) / 2 / float(d["fps"]), str(cls[am[i]])))
        i = j
    return out


class MaeDecoder(Decoder):
    def __init__(self, *a, guesses=(), bonus=BONUS, frame=FRAME, **k):
        super().__init__(*a, **k)
        self.bonus = bonus
        fm = frame_map(*frame)
        V = len(self.views)
        bounds = [v.t0 for v in self.views]
        self.cells = np.zeros((V + 1, 18))         # guessed face turns (held frame) per stretch
        for t, c in guesses:
            cell = int(np.searchsorted(bounds, t, side="left"))  # stretch ending at reading `cell`
            for ft in face_turns(c):
                h = fm(ft)
                self.cells[cell, FACES.index(h[0]) * 3 + SUFFIX.index(h[1:])] += 1
        # per sequence: its face turns as counts, as done forward and as the backward pass undoes them
        self.Cf = np.zeros((len(self.seqs), 18))
        self.Cb = np.zeros((len(self.seqs), 18))
        for k, s in enumerate(self.seqs):
            for m in s:
                self.Cf[k, FACES.index(m[0]) * 3 + SUFFIX.index(m[1:])] += 1
            for m in invert(list(s)):
                self.Cb[k, FACES.index(m[0]) * 3 + SUFFIX.index(m[1:])] += 1

    def _prior(self, cell: np.ndarray, ri: int, idx_sub, backward: bool) -> np.ndarray:
        """Bonus per hypothesis (negative cost) for its turns that match the guesses, hold ri."""
        if self.bonus == 0 or not cell.any():
            return 0.0
        # guesses into the cube's own frame: cube face f shows as held face H[ri, f]
        g = cell.reshape(6, 3)[self.H[ri]]                   # 6 x 3, cube-frame faces
        C = (self.Cb if backward else self.Cf)[idx_sub].reshape(-1, 6, 3)
        exact = np.minimum(C, g[None]).sum(axis=(1, 2))
        face = np.minimum(C.sum(2), g.sum(1)[None]).sum(1)
        return -self.bonus * (exact + face) / 2

    def step(self, nodes, vi, t_prev, backward):
        s, M = self.views[vi], self.mats[vi]
        dirs_now = None if M is None else (np.asarray(M) @ self.canon.T).T
        cell = self.cells[vi + 1] if backward else self.cells[vi]
        L = self.max_turns(*(sorted((t_prev, s.t0)))) if nodes[0].dirs is not None else DEC.MAX_STEP
        if self.bonus and self.solve is not None and self.solve[0] < s.t0 < self.solve[1] + 0.5:
            L = max(L, min(int(cell.sum()), DEC.MAX_STEP))
        Pf, idx_sub, lens = self.tables[L]
        rows = np.arange(DEC.NCELL)[None, :]
        gap = abs(s.t0 - t_prev)
        cand = []
        for n in nodes:
            hc = self._hold_costs(n, s, dirs_now, gap)
            for ri in np.argsort(hc)[:DEC.HOLDS]:
                cc = np.zeros_like(s.cost)
                cc[self.R[ri]] = s.cost * s.weight[:, None]
                c = np.minimum(cc[rows, n.state[Pf]].sum(axis=1), DEC.VIEW_CAP) + DEC.MOVE_COST * lens + hc[ri]
                c = c + self._prior(cell, int(ri), idx_sub, backward)
                if n.last is not None and len(idx_sub) > 1:
                    nb = self.last_move if backward else self.first_move
                    undo = np.array([nb[k] is not None and nb[k][0] == n.last[0] and _undoes(nb[k], n.last) for k in idx_sub])
                    c = c + DEC.CANCEL * undo
                top = np.argpartition(c, min(DEC.PER_PARENT, len(c) - 1))[:DEC.PER_PARENT]
                for k in top:
                    cand.append((n.cost + float(c[k]), n, int(ri), int(idx_sub[k])))
        cand.sort(key=lambda x: x[0])
        out, keys = [], set()
        for cost, n, ri, k in cand:
            st = n.state[self.P[k]]
            key = st.tobytes()
            if key in keys:
                continue
            keys.add(key)
            nd = n.dirs if dirs_now is None else dirs_now[self.H[ri]]
            seq = self.seqs[k]
            last = (seq[0] if backward else seq[-1]) if seq else n.last
            out.append(Node(n, st, cost, ri, nd, k, last, vi))
            if len(out) >= self.beam:
                break
        return out


def _inputs(n: int):
    sys.path.insert(0, SCANS)
    from cases import CASES
    p = f"{SCANS}/scan_{n}_1080p.pkl"
    if not os.path.exists(p):
        p = f"{REAL}/scan_{n}.pkl"
    scan = pickle.load(open(p, "rb"))
    t0, t1 = json.load(open(f"{SCANS}/windows.json"))[str(n)]
    obs = [o for o in scan.observations if t0 - 1.5 <= o.t <= t1 + 0.5]
    cmo = pickle.load(open(f"{SCANS}/cube_motion.pkl", "rb"))
    return CASES[n], scan, obs, (t0, t1), (cmo[n]["motion"] if n in cmo else None)


def decode(n: int, probs_dir: str | None, bonus: float, beam: int, frame=FRAME):
    import colourpick
    DEC.J.colour_costs = colourpick.colour_costs_auto
    c, scan, obs, win, cm = _inputs(n)
    start = Cube().move(parse(c["scramble"]))
    guesses = guessed_turns(os.path.join(probs_dir, f"sample_{n}.npz")) if probs_dir else []
    dec = MaeDecoder(start.s, obs, scan.motion, scan.fps, beam=beam, cube_motion=cm, solve=win,
                     guesses=guesses, bonus=bonus, frame=frame)
    return dec, dec.decode(), start, c


def score(got: list[str], start: Cube, case) -> dict:
    replay = "?" not in got and Cube(start.s).move(got).is_solved()
    got = [m for m in got if m != "?"]
    typed = own_frame_turns(case["scramble"], parse(" ".join(m for _, m in case["steps"])))
    a, b = normalise(got), normalise(typed)
    ed = edit_distance(a, b)
    return {"replays_solved": replay, "turns": len(a), "typed_turns": len(b), "edit_distance": ed,
            "error": round(ed / len(b), 3), "agreement": round(1 - ed / max(len(a), len(b), 1), 3),
            "diverges_at_turn": next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))}


def calibrate(probs_dir: str) -> None:
    """Which fixed turn (and mirror) takes the solver's frame to the decoder's held frame: decode
    sample 3 without the prior (it decodes right), map its turns into the held frame with the holds
    it chose, and compare with the typed moves in the solver's frame under each of the 48 candidates."""
    from cubecam.cube.rotations import orientations
    dec, r, start, c = decode(3, None, 0.0, 300)
    print("plain decode of 3:", score(r["moves"], start, c), flush=True)
    fw = dec.run_dir(False)
    best = min(fw[-1], key=lambda x: x.cost)
    held, chain = [], []
    while best is not None and best.parent is not None:
        chain.append(best)
        best = best.parent
    for x in reversed(chain):
        held += [FACES[dec.H[x.hold, FACES.index(m[0])]] + m[1:] for m in dec.seqs[x.seq]]
    typed = [t for m in parse(" ".join(m for _, m in c["steps"])) for t in face_turns(m)]
    res = []
    for rot in [""] + [r for r in orientations().values() if r]:
        for mir in (False, True):
            fm = frame_map(rot, mir)
            res.append((edit_distance(normalise(held), normalise([fm(t) for t in typed])), rot, mir))
    res.sort()
    print("forward-only held-frame turns:", len(held), "typed face turns:", len(typed))
    for e, rot, mir in res[:6]:
        print(f"  rotation '{rot}' mirror {mir}: edit distance {e}")


def run(probs_dir: str, tag: str, samples: list[int], bonus: float, beam: int) -> None:
    out = os.path.join(SCANS, "runs", dt.datetime.now().strftime("%Y-%m-%d_%H%M") + f"_decoder-mae-{tag}")
    os.makedirs(out, exist_ok=True)
    res = {"probs": probs_dir, "bonus": bonus, "beam": beam, "frame": FRAME, "min_len": MIN_LEN, "samples": {}}
    for n in samples:
        dec, r, start, c = decode(n, probs_dir if bonus else None, bonus, beam)
        sc = score(r["moves"], start, c)
        sc.update({"joined": r["joined"], "runtime_s": r["runtime_s"], "views": r["views"],
                   "guessed_turns": int(dec.cells.sum()), "moves": " ".join(r["moves"])})
        res["samples"][n] = sc
        print(n, {k: v for k, v in sc.items() if k != "moves"}, flush=True)
        json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    e = sum(v["edit_distance"] for v in res["samples"].values())
    t = sum(v["typed_turns"] for v in res["samples"].values())
    res["error"] = round(e / max(t, 1), 3)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    print("overall error", res["error"], "->", out)


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate(sys.argv[2])
    else:
        run(sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")],
            float(sys.argv[5]) if len(sys.argv) > 5 else BONUS, int(sys.argv[6]) if len(sys.argv) > 6 else 300)

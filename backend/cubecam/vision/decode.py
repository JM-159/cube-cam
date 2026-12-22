"""Guess a whole solve from the video: the moves that take the scrambled cube to the solved one
and fit the sticker readings best.

Two searches run through the readings, forwards from the scramble and backwards from solved, each
keeping the BEAM most likely cubes after every reading; the moves are found where the two meet.
Then they replay from the scramble to solved, which makes wrong moves unlikely but not impossible.
When they never meet, the moves before and after the place where they come closest are returned,
with the gap marked.

The search through every frame (wholesolve.py) comes first; this one is for when that finds nothing.

Between two readings 0 to MAX_STEP turns are tried (none when the cube's picture didn't change).
The cube is followed in its own frame: how it is held is guessed alongside and only matters for
writing the moves the way the person did them (``write``).  Tested in backend/research/NOTES.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..cube.model import FACES, SOLVED_COLORS, Cube
from ..cube.notation import invert
from ..cube.rotations import FACE_MOVES, combine_rotations, conjugate, orientations
from . import joint as J
from .tracker import LETTERS, NCELL, Seen, _front_table, _presolve_fit, _rotations, _sequences, colour_costs_picked
from .video import Observation

BEAM = 300
PER_PARENT = 8
HOLDS = 3           # ways of holding the cube tried per candidate and reading
MOVE_COST = 1.0
CANCEL = 1.5        # extra for a turn that undoes the one before
VIEW_CAP = 3.0      # one reading can't cost more than this
SINGLE_FRAME = 0.6  # weight of a reading seen once only
TURN_TIME = 0.15    # seconds a turn takes, for the most turns between two readings
MAX_STEP = 3
STILL_PCT = 35      # the cube's picture changing less than this percentile of the solve = nothing turned
STRETCH = 0.1       # seconds: of each stretch this long, the fullest reading is used
TRIES = (0.0, 1 / 3, 2 / 3)  # where the stretches start (in stretches): which frames are kept can change the
                    # whole answer, so others are tried until the two searches meet
JOIN = (2, 60)      # extra turns on each side / candidates tried where the two searches don't meet
WIDE_JOIN = (3, 15, 6)  # ...and once more, with more turns, at the places (6) where they come closest


@dataclass
class _Node:
    parent: "_Node | None"
    state: np.ndarray    # 54 colour numbers, the cube's own frame
    cost: float
    hold: int            # index into _rotations()
    dirs: np.ndarray | None
    seq: int             # index into _sequences(): the turns that led here
    last: int            # last turn, index into FACE_MOVES (18 = none)


@dataclass
class Step:
    """Turns made between two moments."""
    t0: float
    t1: float
    moves: list[str]     # in the cube's own frame
    hold: int | None     # how the cube is held right after, as the camera sees it
    fit: float           # share of the stickers read right after that fit (0 = nobody saw it)


@dataclass
class Decoded:
    steps: list[Step]
    joined: bool         # the moves take the scramble to solved
    gap: float | None    # when they don't: the moment the moves before and after don't meet (s)
    views: list[Seen]
    fit: float | None    # how well the readings before the solve fit the scrambled cube (0-1), if any do
    sure: float | None = None  # the chance that every turn is right, when the search can tell (wholesolve.py)


def _undoes(a: str, b: str) -> bool:
    q = {"": 1, "'": 3, "2": 2}
    return a[0] == b[0] and (q[a[1:]] + q[b[1:]]) % 4 == 0


@lru_cache(maxsize=1)
def _tables():
    """Per sequence of turns: its first and last turn, and (per last turn made) whether the first
    (column 0) or the last (column 1) of the sequence undoes it."""
    seqs, _, _ = _sequences()
    ends = np.array([[FACE_MOVES.index(s[0]), FACE_MOVES.index(s[-1])] if s else [18, 18] for s in seqs])
    pair = np.zeros((19, 19), bool)
    for i, a in enumerate(FACE_MOVES):
        for j, b in enumerate(FACE_MOVES):
            pair[i, j] = _undoes(a, b)
    return ends, pair


def _device():
    try:
        import torch

        return torch, ("cuda" if torch.cuda.is_available() else "cpu")
    except Exception:  # pragma: no cover - torch is only missing without the sticker model
        return None, None


def readings(start: str, observations: list[Observation], shift: float = 0.0) -> tuple[list[Seen], list, float | None]:
    """The fullest reading of each stretch, as views of the held cube; their orientations; and how
    well those before the solve fit the scramble."""
    if observations and observations[0].labels is not None:
        held = []
        for o in observations:
            cost = np.ones((54, 6))
            for i, ch in enumerate(o.labels):
                if ch != "?":
                    cost[i, LETTERS.index(ch)] = 0.0
            held.append(Seen(o.t, o.t, cost, np.array([ch != "?" for ch in o.labels], float), o.labels))
    else:
        held = colour_costs_picked(observations, False, start, merge=False)
    best: dict[int, int] = {}
    size = [54 - v.labels.count("?") for v in held]
    for j, o in enumerate(observations):
        k = int(o.t / STRETCH + shift)
        if size[j] >= 3 and (k not in best or size[j] > size[best[k]]):
            best[k] = j
    keep = [best[k] for k in sorted(best)]
    held, obs = [held[j] for j in keep], [observations[j] for j in keep]
    fit = _presolve_fit(held, start) or None
    views, mats = J._views(start, obs, held)
    for v in views:
        if v.frames == 1:
            v.weight = v.weight * SINGLE_FRAME
    return views, mats, fit


class Decoder:
    def __init__(self, start: str, observations: list[Observation], motion, fps: float, solve: tuple[float, float] | None = None, beam: int | None = None, shift: float = 0.0):
        """``motion``: per frame, how much the picture of the cube changed.  ``solve``: start and end
        as the person marked them: no turns outside it."""
        self.start = np.array([LETTERS.index(c) for c in start], np.int8)
        self.views, self.mats, self.fit = readings(start, observations, shift)
        self.motion, self.fps, self.solve, self.beam = np.asarray(motion, float), fps, solve, beam or BEAM
        self.still = 0.0
        if self.views:
            span = self.motion[int(self.views[0].t0 * fps) : int(self.views[-1].t1 * fps) + 1]
            self.still = float(np.percentile(span, STILL_PCT)) if len(span) else 0.0
        self.seqs, self.P, self.lens = _sequences()
        _, self.R, _ = _rotations()
        self.H = J._hold_faces()
        from ..tracking.faces3d import CANON

        self.canon = np.array([CANON[f] for f in FACES])
        self.ends, self.pair = _tables()
        self.torch, self.device = _device()

    def _max_turns(self, a: float, b: float) -> int:
        if self.solve is not None and (b <= self.solve[0] or a >= self.solve[1]):
            return 0
        seg = self.motion[max(0, int(a * self.fps)) : max(int(a * self.fps) + 1, int(b * self.fps) + 1)]
        if len(seg) == 0 or seg.max() <= self.still:
            return 0
        return int(np.clip(round((b - a) / TURN_TIME) + 1, 1, MAX_STEP))

    def _hold_costs(self, nodes: list[_Node], S: np.ndarray, v: Seen, dirs_now, gap: float) -> np.ndarray:
        """nodes x 24: the cost of each way of holding the cube."""
        hc = np.zeros((len(nodes), len(self.R)))
        for f in range(6):
            c = f * 9 + 4
            if v.weight[c] > 0:
                hc += 1.5 * v.cost[c, S[:, self.R[:, c]]]
        if nodes[0].dirs is None:
            for c in np.nonzero(v.weight > 0)[0]:
                hc += 0.5 * v.cost[c, S[:, self.R[:, c]]]
        elif dirs_now is not None:
            D = np.array([n.dirs for n in nodes])
            away = 6 - np.einsum("rfc,nfc->nr", dirs_now[self.H], D)
            hc += np.minimum(J.TURN_WEIGHT / (1.0 + gap / 0.25) * away, J.TURN_CAP)
        return hc

    def _best(self, S: np.ndarray, v: Seen, hold: int, L: int, extra: np.ndarray):
        """S: cubes (n x 54) held this way.  extra: n x sequences, added cost.  Returns the
        PER_PARENT cheapest sequences per cube: (costs, places)."""
        Pf, _, lens = _front_table(L)
        cells = np.nonzero(v.weight > 0)[0]
        m, K = len(cells), len(Pf)
        tab = (v.cost[cells] * v.weight[cells, None]).astype(np.float32)        # m x 6
        T = tab[np.arange(m)[:, None], S[:, None, :]].reshape(len(S), -1)       # n x (m * 54)
        idx = np.asarray(Pf)[:, self.R[hold][cells]].astype(np.int64) + np.arange(m)[None, :] * NCELL
        base = (MOVE_COST * lens + 1e-6 * np.arange(K)).astype(np.float32)      # ties: the shorter one
        k = min(PER_PARENT, K)
        if self.torch is not None:
            t = self.torch
            with t.no_grad():
                T_ = t.from_numpy(T).to(self.device)
                c = T_[:, t.from_numpy(idx).to(self.device).reshape(-1)].reshape(len(S), K, m).sum(2)
                c = c.clamp(max=VIEW_CAP) + t.from_numpy(base).to(self.device) + t.from_numpy(extra.astype(np.float32)).to(self.device)
                val, at = t.topk(c, k, dim=1, largest=False)
                return val.cpu().numpy(), at.cpu().numpy()
        c = np.zeros((len(S), K), np.float32)
        for j in range(m):
            c += T[:, idx[:, j]]
        c = np.minimum(c, VIEW_CAP) + base + extra
        at = np.argsort(c, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(c, at, 1), at

    def _step(self, nodes: list[_Node], vi: int, t_prev: float, backward: bool) -> list[_Node]:
        v, M = self.views[vi], self.mats[vi]
        dirs_now = None if M is None else (np.asarray(M) @ self.canon.T).T
        L = self._max_turns(*sorted((t_prev, v.t0))) if nodes[0].dirs is not None else MAX_STEP
        _, sub, _ = _front_table(L)
        S = np.array([n.state for n in nodes])
        hc = self._hold_costs(nodes, S, v, dirs_now, abs(v.t0 - t_prev))
        holds = np.argsort(hc, axis=1, kind="stable")[:, :HOLDS]
        last = np.array([n.last for n in nodes])
        undo = CANCEL * self.pair[self.ends[sub][:, 1 if backward else 0]][:, last].T  # nodes x sequences
        cand: list[tuple[float, int, int, int]] = []
        for ri in np.unique(holds):
            who = np.nonzero((holds == ri).any(axis=1))[0]
            for a in range(0, len(who), 64):  # in parts, to fit a small graphics card
                part = who[a : a + 64]
                val, at = self._best(S[part], v, int(ri), L, undo[part])
                for j, i in enumerate(part):
                    b = nodes[i].cost + hc[i, ri]
                    cand += [(b + float(c), int(i), int(ri), int(sub[k])) for c, k in zip(val[j], at[j])]
        cand.sort()
        out: list[_Node] = []
        keys = set()
        for cost, i, ri, k in cand:
            n = nodes[i]
            st = n.state[self.P[k]]
            key = st.tobytes()
            if key in keys:
                continue
            keys.add(key)
            end = int(self.ends[k][0 if backward else 1])
            out.append(_Node(n, st, cost, ri, n.dirs if dirs_now is None else dirs_now[self.H[ri]], k, n.last if end == 18 else end))
            if len(out) >= self.beam:
                break
        return out or nodes

    def _run(self, backward: bool, progress=None) -> list[list[_Node]]:
        n = len(self.views)
        state = np.array([LETTERS.index(c) for c in SOLVED_COLORS], np.int8) if backward else self.start
        nodes = [_Node(None, state, 0.0, 0, None, 0, 18)]
        out: list = [None] * n
        t_prev = self.views[-1].t1 if backward else self.views[0].t0
        for j, vi in enumerate(range(n - 1, -1, -1) if backward else range(n)):
            nodes = out[vi] = self._step(nodes, vi, t_prev, backward)
            # a merged reading can span turns that didn't show: measure from its start (or end)
            t_prev = self.views[vi].t1 if backward else self.views[vi].t0
            if progress:
                progress((j + 1) / n)
        return out

    def _join(self, fw, bw, views, turns: int, keep: int):
        sub = np.nonzero(self.lens <= turns)[0]
        best = None
        for vi in views:
            table: dict = {}
            for b in sorted(bw[vi], key=lambda x: x.cost)[:keep]:
                for k, st in zip(sub, b.state[self.P[sub]]):
                    c = b.cost + MOVE_COST * self.lens[k]
                    key = st.tobytes()
                    if key not in table or c < table[key][0]:
                        table[key] = (c, b, k)
            for f in sorted(fw[vi], key=lambda x: x.cost)[:keep]:
                for k, st in zip(sub, f.state[self.P[sub]]):
                    hit = table.get(st.tobytes())
                    if hit is not None:
                        c = f.cost + MOVE_COST * self.lens[k] + hit[0]
                        if best is None or c < best[0]:
                            best = (c, f, hit[1], vi, list(self.seqs[k]) + invert(list(self.seqs[hit[2]])))
        return best

    def run(self, progress=None) -> Decoded:
        n = len(self.views)
        if n < 5:
            return Decoded([], False, None, self.views, self.fit)
        fw = self._run(False, None if progress is None else lambda p: progress(0.5 * p))
        bw = self._run(True, None if progress is None else lambda p: progress(0.5 + 0.5 * p))
        best = None
        for vi in range(n):
            table: dict = {}
            for b in bw[vi]:
                table.setdefault(b.state.tobytes(), b)
            for f in fw[vi]:
                b = table.get(f.state.tobytes())
                if b is not None and (best is None or f.cost + b.cost < best[0]):
                    best = (f.cost + b.cost, f, b, vi, [])
        if best is None:
            best = self._join(fw, bw, range(0, n, 2), *JOIN)
        if best is None:
            apart = []
            for vi in range(n):
                F, B = (np.array([x.state for x in sorted(s[vi], key=lambda x: x.cost)[:20]]) for s in (fw, bw))
                apart.append(int((F[:, None] != B[None]).sum(axis=2).min()))
            best = self._join(fw, bw, np.argsort(apart, kind="stable")[: WIDE_JOIN[2]], *WIDE_JOIN[:2])
        if best is None:
            vi = int(np.argmin(apart))
            f, b = (min(s[vi], key=lambda x: x.cost) for s in (fw, bw))
            steps = self._steps(f, b, vi, [])
            return Decoded(steps, False, round(self.views[vi].t0, 2), self.views, self.fit)
        _, f, b, vi, bridge = best
        return Decoded(self._steps(f, b, vi, bridge), True, None, self.views, self.fit)

    def _sticker_fit(self, n: _Node, vi: int) -> float:
        v = self.views[vi]
        w = v.weight > 0
        return 1.0 - float(v.cost[np.arange(54), n.state[self.R[n.hold]]][w].mean()) if w.any() else 0.0

    def _steps(self, f: _Node, b: _Node, vi: int, bridge: list[str]) -> list[Step]:
        """The turns on both sides of reading vi, in order."""
        V = self.views
        out: list[Step] = []
        chain = []
        while f.parent is not None:
            chain.append(f)
            f = f.parent
        for j, x in enumerate(reversed(chain)):  # x: the cube at reading j
            out.append(Step(V[j - 1].t1 if j else max(0.0, V[0].t0 - 0.1), V[j].t0, list(self.seqs[x.seq]), x.hold, self._sticker_fit(x, j)))
        if bridge:
            out.append(Step(V[vi].t0, V[vi].t1, bridge, None, 0.0))
        j = vi
        while b.parent is not None:  # b: the cube at reading j; its turns undo those up to the next one
            nxt = b.parent
            seen = nxt.parent is not None
            end = V[j + 1].t0 if j + 1 < len(V) else V[-1].t1 + 0.1
            out.append(Step(V[j].t1, end, invert(list(self.seqs[b.seq])), nxt.hold if seen else None, self._sticker_fit(nxt, j + 1) if seen else 0.0))
            b, j = nxt, j + 1
        return out


def decode(start: str, observations: list[Observation], motion, fps: float, solve: tuple[float, float] | None = None, progress=None) -> Decoded:
    """The moves found, trying other frames (TRIES) as long as they don't reach the solved cube."""
    first = None
    for i, shift in enumerate(TRIES):
        part = None if progress is None else lambda p, i=i: progress((i + p) / len(TRIES))
        d = Decoder(start, observations, motion, fps, solve, shift=shift).run(part)
        if d.joined:
            return d
        first = first or d
    return first


# ---------------------------------------------------------------------------------------
# writing the moves as the person did them

CAMERAS = ("y2", "")  # the camera looks at the person over the cube, or (filmed from behind) with them
TURN_CUBE = 1.0     # cost of one rotation of the whole cube...
ODD_HOLD = 0.35     # ...against the cube seen held another way
ODD_MOVE = {"U": 0.0, "R": 0.0, "L": 0.15, "F": 0.2, "D": 0.35, "B": 0.6}
SLICE = 0.5         # cost of writing two opposite turns as M (E, S), or a turn as a wide one
WIDE = 0.7


@lru_cache(maxsize=1)
def _orient():
    """The 24 ways to hold a cube: names, what a rotation makes of each (index), and its cost."""
    rots = _rotations()[0]
    at = {combine_rotations(r, ""): i for i, r in enumerate(rots)}
    to = {t: [at[combine_rotations(r, t)] for r in rots] for t in orientations().values()}
    cost = np.full((24, 24), np.inf)
    step = {}
    for t, row in to.items():
        c = TURN_CUBE * len(t.split()) + 0.1 * sum(x[0] == "z" for x in t.split())
        for i, j in enumerate(row):
            if c < cost[i, j]:
                cost[i, j], step[i, j] = c, t
    return rots, to, cost, step


@lru_cache(maxsize=1)
def _combined():
    """Slices and wide turns as the plain turns they make: {turns (sorted): (token, rotation)}."""
    out = {}
    solved = Cube(SOLVED_COLORS)
    scr = solved.move("R U2 F' L D' B".split())  # a cube on which every turn shows
    for tok in [f + s for f in ("M", "E", "S", "Rw", "Lw", "Uw", "Dw", "Fw", "Bw") for s in ("", "'", "2")]:
        want = scr.move([tok]).s
        plain = [[a] for a in FACE_MOVES] if "w" in tok else [[a, b] for a in FACE_MOVES for b in FACE_MOVES if a[0] + b[0] in ("UD", "RL", "FB")]
        for seq in plain:
            for rot in orientations().values():
                if scr.move(seq + rot.split()).s == want:
                    out.setdefault(tuple(seq), (tok, rot))
    return out


def turns_in_time(d: Decoded) -> list[tuple[str, float, float, int | None]]:
    """(turn in the cube's frame, time, confidence, hold seen right after), neighbours on the same
    layer joined and opposite ones in a fixed order."""
    raw = []
    for s in d.steps:
        span = max(0.04, s.t1 - s.t0)
        t0 = min(s.t0, s.t1 - 0.04)
        for j, m in enumerate(s.moves):
            raw.append((m, t0 + span * (j + 1) / (len(s.moves) + 1), float(np.clip(2 * s.fit - 1, 0, 1)), s.hold))
    q, back = {"": 1, "'": 3, "2": 2}, {1: "", 2: "2", 3: "'"}
    gap = d.gap if not d.joined else None
    out: list = []
    for m in raw:
        k = len(out) - 1
        # the same layer turned just before, with at most the opposite layer in between
        if k >= 0 and out[k][0][0] != m[0][0] and "UDRLFB".index(out[k][0][0]) // 2 == "UDRLFB".index(m[0][0]) // 2:
            k -= 1
        if k >= 0 and out[k][0][0] == m[0][0] and not (gap is not None and out[k][1] <= gap <= m[1]):
            p = (q[out[k][0][1:]] + q[m[0][1:]]) % 4
            old = out.pop(k)
            if p:
                out.insert(k, (m[0][0] + back[p], old[1], min(old[2], m[2]), m[3]))
        else:
            out.append(m)
    return out


def write(d: Decoded) -> list[tuple[str, float, float]]:
    """(move, time, confidence) as the person holds the cube, with rotations where the hold changes:
    the likeliest way of holding it at each turn, given what the camera saw, how people turn and that
    cubes are rarely turned over.  Which side the camera is on shows in the moves: from the wrong one,
    R turns look like L turns and F like B."""
    turns = turns_in_time(d)
    if not turns:
        return []
    return min((_write(turns, c) for c in CAMERAS), key=lambda x: x[0])[1]


def _write(turns: list, camera: str) -> tuple[float, list[tuple[str, float, float]]]:
    rots, to, cost, step = _orient()
    comb = _combined()
    n = len(turns)
    seen = np.zeros((n, 24))  # cost of each hold at each turn
    for i, (_, _, _, h) in enumerate(turns):
        votes = [turns[j][3] for j in range(max(0, i - 1), min(n, i + 2)) if turns[j][3] is not None]
        for v in votes:
            seen[i] += ODD_HOLD / len(votes) * (np.arange(24) != to[camera][v])
    best = np.full((n + 1, 24), np.inf)
    back: list[dict] = [{} for _ in range(n + 1)]
    best[0] = 0.0  # before the solve the cube is picked up any way
    held = [[conjugate([m], rots[o])[0] if rots[o] else m for m, *_ in turns] for o in range(24)]
    for i in range(n):
        near = (best[i][:, None] + (cost if i else np.zeros((24, 24)))).min(axis=0)
        frm = (best[i][:, None] + (cost if i else np.zeros((24, 24)))).argmin(axis=0)
        for o in range(24):
            base = near[o] + seen[i, o]
            opts = [(base + ODD_MOVE[held[o][i][0]], i + 1, o, held[o][i])]
            if (held[o][i],) in comb:
                tok, r = comb[(held[o][i],)]
                opts.append((base + WIDE, i + 1, to[r][o], tok))
            if i + 1 < n and turns[i + 1][1] - turns[i][1] < 0.6:
                pair = (held[o][i], held[o][i + 1])
                hit = comb.get(pair) or comb.get(pair[::-1])
                if hit:
                    opts.append((base + SLICE, i + 2, to[hit[1]][o], hit[0]))
            for c, j, o2, tok in opts:
                if c < best[j][o2]:
                    best[j][o2] = c
                    back[j][o2] = (i, int(frm[o]), o, tok)
    o = int(best[n].argmin())
    total = float(best[n][o])
    items = []
    i = n
    while i > 0:
        j, before, at, tok = back[i][o]
        items.append((j, before, at, tok))
        i, o = j, before
    out: list[tuple[str, float, float]] = []
    for j, before, at, tok in reversed(items):
        t, conf = turns[j][1], turns[j][2]
        rot = rots[at] if j == 0 else step.get((before, at), "")
        t = max(t, out[-1][1] if out else 0.0)  # never before the move written last
        for r in rot.split():
            out.append((r, round(max(out[-1][1] if out else 0.0, t - 0.02), 3), round(conf, 2)))
        out.append((tok, round(t, 3), round(conf, 2)))
    return total, out

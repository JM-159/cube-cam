"""The whole solve from every frame: which turns lead from the scrambled cube to the solved one, and how
sure each of them is.

A hidden Markov model over what can't be seen directly: the cube (in its own frame) and how it is held.
The readers give, for every frame, the chance of each colour for each sticker they see (``Look``).  Time
is cut into steps of BIN seconds with at most one turn, or slice, each.  No single reading decides
anything: a colour misread in one frame is outvoted by the others, and by what the turns can make.

1. Two searches, forwards from the scramble and backwards from solved, each keep the BEAM likeliest cubes
   after every step, every cube with the cost of all 24 ways of holding it.
2. Among the cubes either search kept, the best way from start to end and the chance of every cube at
   every step are worked out exactly.  The chance that the cube was on the way found, at its lowest, is
   how sure the answer is (``Found.sure``); the same round one turn is how sure that turn is.

Costs are negative log chances.  Tested in backend/research/NOTES.md ("Frame-level decoder").
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from ..cube.model import FACES, SOLVED_COLORS
from ..cube.rotations import FACE_MOVES, seq_perm
from ..tracking.faces3d import _ROTS, CANON
from . import endings
from .decode import Decoded, Step, readings
from .tracker import LETTERS, _rotations, _sequences, colour_costs_picked
from .video import Observation

try:
    import torch
except ImportError:  # the search needs torch, like the sticker model
    torch = None

log = logging.getLogger(__name__)


@dataclass
class Par:
    bin: float = 0.05       # seconds per step
    temp: float = 0.15      # weight of one frame at 60 fps: neighbouring frames repeat the same mistakes
    eps: float = 0.08       # chance that a reading says nothing at all
    turn: float = 5.0       # cost of a turn
    half: float = 0.7       # extra for a half turn
    slice: float = 2.0      # extra for a slice (two layers at once)
    wide: float = 1.5       # extra when the centres go with the turn (a wide turn)
    hold: float = 6.0       # the cube held another way without the reader seeing it turn
    usual: float = 1.0      # weight of which side of the cube is usually turned (USUAL)
    motion: float = 1.0     # weight of how much the cube's picture changes (MOVING)
    beam: int = 4000
    hidden: int = 0         # cubes kept where hands hide the cube, and just after (0: as everywhere else)
    known: int = 0          # places kept for cubes on the way through a known last-layer algorithm, per kind (endings.py)
    follow: float = 2.2     # a turn that goes on with such an algorithm is this much cheaper: it is one of a few, not of 18


# extra cost of a turn by where the turned layer points (up, right, to the camera, down, left, away), learnt
# from the sample solves: minus the log of its share against one in six
USUAL = {"U": -0.81, "R": -0.15, "F": 0.29, "D": 1.26, "L": -0.15, "B": 1.03}
# extra cost of a turn by how much the cube's picture changes there (deciles of the solve), learnt the same way
MOVING = (1.2, 0.74, 0.28, 0.21, 0.07, -0.05, -0.27, -0.28, -0.59, -0.53)


OWN_WEIGHT = 0.5     # Cube Cam's own sticker model next to CubeCheck
OWN_SHARP = 4.0
WIDE = 12000         # cubes kept in the second try, when the first found nothing or wasn't sure
BURST = 12           # more turns than this within 0.8 s can't be made by hand (the samples: at most 10) ...
BURST_SURE = 0.5     # ... so an answer with such a burst lost the right way there: at most this sure
MANY = 100_000       # cubes kept where hands hide the cube: they come back to a handful when it is seen again
KNOWN = 1000         # places for cubes on the way through known algorithms, for the last one and for those before it
LISTED = 10 / 12     # an answer that leans on known algorithms is right only if the one used is known: so in 10 of the 12 samples
HIDDEN, AFTER = 0.2, 0.5      # see ``hidden``
HIDDEN_ROOM = 36_000_000      # cubes x steps of one search when more are kept where the cube is hidden
ROOM = 4000 * 1800   # cubes x steps that fit in memory (about 4 GB): long videos keep fewer cubes


def is_in(h, some):
    """Which of the hashes h are among ``some`` (sorted)."""
    return some[torch.searchsorted(some, h.contiguous()).clamp(max=len(some) - 1)] == h


@dataclass
class Look:
    """What one reader made of one frame."""
    t: float
    rot: np.ndarray      # the cube's orientation, cube -> camera
    logs: np.ndarray     # 54 x 6: log chance of each colour (LETTERS) for each sticker, best = 0; unseen = all 0
    weight: float = 1.0


def from_chances(t: float, rot: np.ndarray, chances: np.ndarray, known: np.ndarray, par: Par | None = None) -> Look:
    """chances: 54 x 6; known: 54, how much of each sticker was visible at all (0-1)."""
    eps = (par or Par()).eps
    L = np.log((1 - eps) * (chances + (1 - chances.sum(1, keepdims=True)).clip(0) / 6) + eps / 6)
    return Look(t, np.asarray(rot, float), (L - L.max(1, keepdims=True)) * np.asarray(known, float)[:, None])


def from_costs(t: float, rot: np.ndarray, cost: np.ndarray, weight: np.ndarray, par: Par | None = None) -> Look:
    """A reading of Cube Cam's own sticker model, with tracker.colour_costs' costs (54 x 6, 0-1)."""
    eps = (par or Par()).eps
    L = np.log((1 - eps) * np.exp(-OWN_SHARP * cost) + eps / 6)
    return Look(t, np.asarray(rot, float), (L - L.max(1, keepdims=True)) * (weight > 0)[:, None], OWN_WEIGHT)


@dataclass
class Found:
    moves: list[tuple[float, tuple[str, ...], int, float]]  # (time, turns in the cube's own frame, hold after, sure)
    sure: float          # 0-1: the whole answer
    weak: float | None   # the moment it is least sure (s)
    cost: float          # per second


@lru_cache(maxsize=None)
def rename(k: int) -> np.ndarray:
    """The sticker order when the cube's faces are named after turn _ROTS[k]."""
    q = _ROTS[k]
    of = {g: next(f for f in FACES if np.allclose(CANON[f], q @ CANON[g])) for g in FACES}
    for perm in _rotations()[1]:
        if all(FACES[perm[FACES.index(g) * 9 + 4] // 9] == of[g] for g in FACES):
            return np.array(perm)
    raise ValueError("no such turn")


def naming(m: np.ndarray, like: np.ndarray | None = None) -> int:
    """The names of the faces (index into _ROTS) that make m point most like ``like`` (default: U up, R right,
    F to the camera)."""
    like = np.eye(3) if like is None else like
    return max(range(len(_ROTS)), key=lambda k: np.trace(like.T @ m @ _ROTS[k]))


@lru_cache(maxsize=1)
def tables():
    """The 18 turns and 9 slices: names, what they do to the stickers, whether a slice, and the rotation their
    centres make when they go along; the 24 holds, and what each rotation makes of each."""
    seqs, P, _ = _sequences()
    R = _rotations()[1].astype(np.int64)        # held way r, the camera's cell c shows the cube's sticker R[r][c]
    at = {tuple(r): i for i, r in enumerate(R)}
    tab = np.array([[at[tuple(R[q][R[r]])] for r in range(24)] for q in range(24)])
    idx = {s: k for k, s in enumerate(seqs)}

    def centres(tok):
        p = np.array(seq_perm([tok]))[4::9]
        return next(i for i in range(24) if (R[i][4::9] == p).all())

    names, perms, rot = [], [], []
    for m in FACE_MOVES:
        names.append((m,))
        perms.append(P[idx[(m,)]])
        rot.append(centres("DULRBF"["UDRLFB".index(m[0])] + "w" + m[1:]))  # the two opposite layers the same way round
    for tok in ("M", "M'", "M2", "E", "E'", "E2", "S", "S'", "S2"):
        a, b = {"M": "RL", "E": "UD", "S": "BF"}[tok[0]]
        q = tok[1:]
        pair = (a + q, b + {"": "'", "'": "", "2": "2"}[q])
        k = idx[pair] if pair in idx else idx[pair[::-1]]
        names.append(seqs[k])
        perms.append(P[k])
        rot.append(centres(tok))
    return names, np.array(perms, np.int64), np.arange(27) >= 18, np.array(rot), R, tab


@dataclass
class Evidence:
    logs: np.ndarray     # steps x 54 x 6, summed
    ok: np.ndarray       # may a turn happen in this step?
    times: np.ndarray    # start of each step
    names: np.ndarray    # per step, 24: the hold as the camera sees it (U up, F to the camera) for each hold followed
    motion: np.ndarray   # per step: extra cost of a turn there


def gather(looks: list[Look], fps: float, solve: tuple[float, float] | None, par: Par, motion=None) -> Evidence:
    """Sum the looks step by step.  The faces are named so that they stay the same while the cube tilts."""
    looks = sorted(looks, key=lambda k: k.t)
    t0, t1 = looks[0].t, looks[-1].t
    n = int(np.ceil((t1 - t0 + 1e-6) / par.bin))
    times = t0 + par.bin * np.arange(n)
    A = np.zeros((n, 54, 6))
    _, _, _, _, R, _ = tables()
    at = {tuple(r): i for i, r in enumerate(R)}
    names = np.full((n, 24), -1)
    ref, last = None, None
    for x in looks:
        b = min(n - 1, int((x.t - t0) / par.bin))
        k = naming(x.rot, ref)
        if x.t != last:                       # two readers on one frame: the first sets the names
            ref, last = x.rot @ _ROTS[k], x.t
        p = rename(k)
        A[b] += par.temp * 60 / fps * x.weight * x.logs[p]
        if names[b, 0] < 0:
            g = np.argsort(p)[rename(naming(x.rot))]
            names[b] = [at[tuple(r[g])] for r in R]
    for b in range(n):                        # steps without a look: as before
        if names[b, 0] < 0:
            names[b] = names[b - 1] if b else np.arange(24)
    ok = np.ones(n, bool) if solve is None else (times + par.bin > solve[0]) & (times < solve[1])
    extra = np.zeros(n)
    if motion is not None and par.motion and ok.any():
        m = np.asarray(motion, float)
        x = np.array([m[int(t * fps) : int((t + par.bin) * fps) + 1].mean() if int(t * fps) < len(m) else 0.0 for t in times])
        x = np.maximum(x, np.maximum(np.r_[x[1:], 0], np.r_[0, x[:-1]]))
        rank = np.searchsorted(np.sort(x[ok]), x) / ok.sum()
        extra = par.motion * np.array(MOVING)[np.minimum((rank * 10).astype(int), 9)]
    return Evidence(A, ok, times, names, extra)


def hidden(seen: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Where a search (forwards, backwards) has to keep more cubes: while the cube is hidden for HIDDEN seconds or
    more, and until it has been seen well again for AFTER seconds.  ``seen``: how much was read in each step."""
    usual = np.median(seen[seen > 0]) if (seen > 0).any() else 1.0
    dark = seen < 0.25 * usual

    def one(dark, seen):
        out, run, light = np.zeros(len(dark), bool), 0, np.inf
        for b, d in enumerate(dark):
            run = run + 1 if d else 0
            if run * step >= HIDDEN - 1e-9:
                out[b - run + 1 : b + 1], light = True, 0.0
            elif light < AFTER:
                light += step * min(1.0, seen[b] / usual)
                out[b] = True
        return out

    return one(dark, seen), one(dark[::-1], seen[::-1])[::-1]


def pack(S):
    """Three stickers to a byte: millions of cubes have to fit in memory."""
    x = S.to(torch.uint8).reshape(len(S), 18, 3)
    return x[:, :, 0] * 36 + x[:, :, 1] * 6 + x[:, :, 2]


def unpack(x):
    return torch.stack([x // 36, x // 6 % 6, x % 6], 2).reshape(len(x), 54).to(torch.int8)


class Search:
    def __init__(self, ev: Evidence, par: Par, device: str | None = None, algs: endings.Algs | None = None):
        DEV = self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.par, self.ok, self.n = par, ev.ok, len(ev.logs)
        self.beam = min(par.beam, max(500, ROOM // self.n))
        self.beams = [[self.beam] * self.n] * 2
        if par.hidden > self.beam:
            at = hidden(np.abs(ev.logs).sum((1, 2)), par.bin)
            room = (HIDDEN_ROOM - self.beam * self.n) // max(1, int(max(w.sum() for w in at)))
            big = max(self.beam, min(par.hidden, room))
            self.beams = [[big if x else self.beam for x in w] for w in at]
        self.names, perms, sl, rot, R, tab = tables()
        self.R = torch.tensor(R, device=DEV)
        self.A = torch.tensor(ev.logs, dtype=torch.float32, device=DEV)
        self.Z = torch.randint(-(2**62), 2**62, (54, 6), generator=torch.Generator().manual_seed(1)).to(DEV)
        self.cell = torch.arange(54, device=DEV)
        self.eye = torch.eye(6, device=DEV)
        half = np.array([any(x.endswith("2") for x in nm) for nm in self.names])
        mc = par.turn + par.half * half + par.slice * sl                        # 27
        # which way the turned layer points, for each hold as the camera sees it
        face = np.array([[next(c for c in range(6) if R[r][c * 9 + 4] // 9 == FACES.index(nm[0][0])) for r in range(24)] for nm in self.names])
        usual = np.array([USUAL.get(f, 0.0) for f in FACES])
        side = np.where(sl[:, None], 0.0, par.usual * usual[face])              # 27 x 24
        kinds, self.kind = np.unique(ev.names, axis=0, return_inverse=True)
        self.mc = torch.tensor(np.stack([mc[:, None] + side[:, k] for k in kinds]), dtype=torch.float32, device=DEV)
        self.still = torch.tensor(ev.motion, dtype=torch.float32, device=DEV)
        self.perms = torch.tensor(perms, device=DEV)
        # sticker s goes to the cell c with perms[m][c] = s, and counts with other random numbers there
        self.change = torch.stack([self.Z[torch.argsort(p)] - self.Z for p in self.perms])
        self.moving = [torch.nonzero(p != self.cell)[:, 0] for p in self.perms[:18]]
        self.pair = torch.tensor([[self.names.index((t,)) for t in nm] for nm in self.names[18:]], device=DEV)
        inv = [next(j for j in range(27) if (perms[i][perms[j]] == np.arange(54)).all()) for i in range(27)]
        self.inv = torch.tensor(inv, device=DEV)
        # the hold before a move whose centres go along, for each hold after it
        self.tr = torch.tensor(np.array([np.argsort(tab[rot[m]]) for m in range(27)]), device=DEV)
        self.rt = torch.argsort(self.tr, 1)                  # and after it, for each hold before
        self.back = torch.argsort(self.perms, 1)
        self.extra = torch.tensor([par.wide] * 18 + [0.0] * 9, device=DEV)
        self.known = [k for k in endings.known(self.Z, algs) if len(k)] if algs and par.known else []
        self.on_way = torch.unique(torch.cat(self.known)) if self.known and par.follow else None

    def cost(self, b):
        """Cost of each move (27) into each hold (24) at step b."""
        return self.mc[int(self.kind.reshape(-1)[b])] + self.still[b]

    def hash(self, S):
        return self.Z[self.cell, S.long()].sum(-1)

    def around(self, S, h, back=False):
        """The hashes of the cubes that each of the 27 moves (``back``: each undone) makes from S, whose hashes are h."""
        out = torch.empty(len(S), 27, dtype=torch.long, device=self.dev)
        for part, o in zip(torch.split(S, 100_000), torch.split(out, 100_000)):
            part = part.long()
            for k in range(18):          # only the 20 stickers a layer moves change the sum
                o[:, k] = self.change[k][self.moving[k], part[:, self.moving[k]]].sum(1)
            o[:, 18:] = o[:, self.pair[:, 0]] + o[:, self.pair[:, 1]]
        out += h[:, None]
        return out[:, self.inv] if back else out

    def seen(self, b):
        """Step b's readings for the cube's own stickers: 24 holds x 54 x 6."""
        return torch.zeros(24, 54, 6, device=self.dev).scatter_(1, self.R[:, :, None].expand(24, 54, 6), self.A[b][None].expand(24, 54, 6))

    def ev(self, b, S):
        """Cost of step b's readings for cubes S in all 24 holds: len(S) x 24."""
        return -(self.eye[S.long()].reshape(len(S), -1) @ self.seen(b).reshape(24, -1).T)

    def ranks(self, b, S, a, go):
        """The cost of each cube that S can become (no move, or any of 27), in its best hold, with step b's readings:
        len(S) x (1 or 28)."""
        W = self.seen(b)
        blind, half = not bool(self.A[b].any()), self.dev == "cuda"
        if not blind:                    # the readings as they count for the cube before each move
            W = torch.stack([W, *(W[:, q] for q in self.back)]) if go is not None else W[None]
            W = W.reshape(len(W) * 24, -1).T
            W = W.half() if half else W
            eye = self.eye.half() if half else self.eye
        out = []
        for P, c in zip(torch.split(S, 20_000), torch.split(a, 20_000)):
            x = c[:, None] if go is None else torch.cat([c[:, None], self.moved(c, *go)], 1)
            if not blind:
                x = x - (eye[P.long()].reshape(len(P), -1) @ W).reshape(x.shape).float()
            out.append(x.min(2).values)
        return torch.cat(out)

    def moved(self, a, cost, back):
        """The cost of every hold after each move: len(a) x 27 x 24.  ``cost``: of each move into each hold."""
        if back:    # from the cube after move inv[m] (hold r) to the one before it
            c = cost[self.inv]
            go = torch.full((len(a), 27, 24), float("inf"), device=self.dev)
            go.scatter_(2, self.tr[self.inv][None].expand(len(a), 27, 24), a[:, None, :] + c[None] + self.extra[None, :, None])
            return torch.minimum(a[:, None, :] + c[None], go)
        return torch.minimum(a[:, None, :], a[:, self.tr] + self.extra[None, :, None]) + cost[None]

    def follows(self, h, to):
        """What each move costs less for going on with a known algorithm: len(h) x 28.  ``h``: the cubes, ``to``: what
        they come to (or from) without a move and by each of the 27."""
        both = is_in(h, self.on_way)[:, None] & is_in(to, self.on_way)
        both[:, 0] = False
        return both * self.par.follow

    def step(self, b, S, a, back: bool, at: int | None):
        """The hold may change, at most one move is made (that of step ``at``; None: no move), then step b is seen.
        Returns the cubes and their costs (in all 24 holds) before and after what was seen."""
        a = torch.minimum(a, a.min(1, keepdim=True).values + self.par.hold)
        go = None if at is None else (self.cost(at), back)
        h = self.hash(S)
        h = h[:, None] if go is None else torch.cat([h[:, None], self.around(S, h)], 1)
        n = h.shape[1]
        less = None if go is None or self.on_way is None else self.follows(h[:, 0].contiguous(), h)
        u, inv = torch.unique(h.reshape(-1), return_inverse=True)
        beam = self.beams[back][b]
        if len(u) > beam:
            x = self.ranks(b, S, a, go)
            x = x if less is None else x - less
            x = torch.full((len(u),), float("inf"), device=self.dev).scatter_reduce_(0, inv, x.reshape(-1), "amin")
            keep = torch.topk(x, beam, largest=False).indices
            if self.known:
                more = [keep]
                for s in self.known:
                    i = torch.nonzero(is_in(u, s))[:, 0]
                    more.append(i[torch.topk(x[i], self.par.known, largest=False).indices] if len(i) > self.par.known else i)
                keep = torch.unique(torch.cat(more))
            new = torch.full((len(u),), -1, device=self.dev)
            new[keep] = torch.arange(len(keep), device=self.dev)
            inv = new[inv]
            took = torch.nonzero(inv >= 0)[:, 0]             # the ways into the cubes that are kept
            inv, u = inv[took], keep
        else:
            took = torch.arange(len(inv), device=self.dev)
        out = torch.zeros(len(u), 54, dtype=torch.int8, device=self.dev)
        m = torch.full((len(u), 24), float("inf"), device=self.dev)
        order = torch.cat([self.cell[None], self.perms])
        for t, i in zip(torch.split(took, 200_000), torch.split(inv, 200_000)):
            j, w = t // n, t % n
            out[i] = torch.gather(S[j], 1, order[w])
            x = a[j]
            if go is not None:
                if back:
                    k = self.inv[(w - 1).clamp(min=0)]
                    wide = torch.gather(x, 1, self.rt[k])
                else:
                    k = (w - 1).clamp(min=0)
                    wide = torch.gather(x, 1, self.tr[k])
                # the move's own cost counts in the hold after it (forwards: the new one; backwards: the one left)
                c = go[0][k]
                y = torch.minimum(x + c, wide + self.extra[(w - 1).clamp(min=0)][:, None] + (torch.gather(c, 1, self.rt[k]) if back else c))
                y = y if less is None else y - less[j, w][:, None]
                x = torch.where((w > 0)[:, None], y, x)
            m.scatter_reduce_(0, i[:, None].expand(-1, 24), x, "amin")
        return out, m, m + self.ev(b, out)

    def run(self, start, back=False, progress=None):
        """The cubes kept after each step, packed, and what each cost at least: forwards with that step's readings,
        backwards without."""
        S = torch.tensor(start, dtype=torch.int8, device=self.dev)[None]
        a = torch.zeros(1, 24, device=self.dev)
        out: list = [None] * self.n
        for j, b in enumerate(range(self.n - 1, -1, -1) if back else range(self.n)):
            # a step's move comes before its readings: backwards, the move met is the one of the step just left
            at = b + 1 if back else b
            S, m, a = self.step(b, S, a, back, at if at < self.n and self.ok[at] else None)
            out[b] = (pack(S).cpu(), (m if back else a).min(1).values.cpu())     # the graphics card only holds the step at work
            if progress and j % 20 == 0:
                progress(j / self.n)
        return out



    def joined(self, fw, bw, first, last):
        """Per step, the kept cubes that are on some way from the first cube to the last: (cubes, hashes, about the least
        a way through them can cost), in the order of their hashes; None when there is no such way.  The costs are the
        searches' own; where one didn't keep a cube, they are passed on to it with every change of hold free."""
        dev, out, inf = self.dev, [], float("inf")
        togo: list = [None] * self.n

        def least(h, around, hs, x, cost):
            """The cheapest of x (for the cubes hs) that each cube gets to without a move and by each of ``around``."""
            w = h[:, None] if around is None else torch.cat([h[:, None], around], 1)
            at = torch.searchsorted(hs, w).clamp(max=len(hs) - 1)
            v = torch.where(hs[at] == w, x[at], inf)
            if around is not None:
                v = v + torch.cat([cost.new_zeros(1), cost])
                v = v if self.on_way is None else v - self.follows(h, w)
            return v.min(1).values

        hs, x = first, torch.zeros(1, device=dev)
        for b in range(self.n):
            S, n = unpack(torch.cat([fw[b][0], bw[b][0]]).to(dev)), len(fw[b][0])
            h, o = torch.unique(self.hash(S), return_inverse=True)
            mine = torch.full((2, len(h)), inf, device=dev)
            mine[0, o[:n]], mine[1, o[n:]] = fw[b][1].to(dev), bw[b][1].to(dev)
            fw[b] = bw[b] = None
            S = S[torch.zeros(len(h), dtype=torch.long, device=dev).scatter_(0, o, torch.arange(len(S), device=dev))]
            c = least(h, self.around(S, h, True) if self.ok[b] else None, hs, x, self.cost(b).min(1).values)
            ok = torch.isfinite(c)
            if not ok.any():
                return None
            S, hs = S[ok], h[ok]
            x = mine[0][ok]
            x = torch.where(torch.isfinite(x), x, c[ok] + self.ev(b, S).min(1).values)
            togo[b] = mine[1][ok].cpu()
            out.append((pack(S).cpu(), hs.cpu(), x.cpu()))
        hs, x = last, torch.zeros(1, device=dev)             # now x: from after a step to the end
        for b in range(self.n - 1, -1, -1):
            S, h = unpack(out[b][0].to(dev)), out[b][1].to(dev)
            go = b + 1 < self.n and self.ok[b + 1]
            c = least(h, self.around(S, h) if go else None, hs, x, self.cost(b + 1).min(1).values if go else None)
            ok = torch.isfinite(c)
            if not ok.any():
                return None
            S, hs, c, known = S[ok], h[ok], c[ok], togo[b].to(dev)[ok]
            c = torch.where(torch.isfinite(known), known, c)
            out[b] = (pack(S).cpu(), hs.cpu(), (out[b][2].to(dev)[ok] + c).cpu())
            x = c + self.ev(b, S).min(1).values
        return out

    def settle(self, fw, bw, start, end):
        """The best way and every cube's chances, exactly, among the cubes either beam kept.  Returns None if no way
        leads from ``start`` to ``end``, else (cost, moves [(step, move)], holds, per step (hashes, chances))."""
        one = lambda x: self.hash(torch.tensor(x, dtype=torch.int8, device=self.dev)[None])
        cubes = self.joined(fw, bw, one(start), one(end))
        if cubes is None:
            return None
        best, slack = max(float(x.min()) for _, _, x in cubes), 20.0     # every way goes through each step
        while True:              # leave out the cubes that only dearer ways go through
            part = []
            for S, h, x in cubes:
                ok = x <= best + slack
                part.append((S[ok], h[ok]))
            r = self.exact(part, one(start), one(end)) if all(len(h) for _, h in part) else None
            if slack > 1e6 or (r is not None and r[0] < best + slack - 12):
                return r         # ways dearer than this one by 12 don't count: a chance of e^-12 each
            slack = r[0] - best + 15 if r is not None else slack * 2 if slack < 500 else 1e9

    def exact(self, joined, hp, h_end):
        """``settle`` for these cubes; hp, h_end: the hashes of the first and the last cube."""
        dev, hold, eh = self.dev, self.par.hold, float(np.exp(-self.par.hold))
        U, B, H, Q = [], [], [], []                          # per step: cubes, the way each came by, holds, chances
        a, q = torch.zeros(1, 24, device=dev), torch.ones(1, 24, device=dev, dtype=torch.double) / 24
        nothing = torch.full((1, 24), float("inf"), device=dev), torch.zeros(1, 24, device=dev, dtype=torch.double)

        def origin(b, S, h, hp):
            """Where in ``hp`` (the cubes of the step before) each cube comes from without a move and by each of the 27,
            and what that costs less (``follows``)."""
            w = torch.cat([h[:, None], self.around(S, h, True)], 1) if self.ok[b] else h[:, None]
            at = torch.searchsorted(hp, w).clamp(max=len(hp) - 1)
            less = None if w.shape[1] == 1 or self.on_way is None else self.follows(h, w)
            return torch.where(hp[at] == w, at, len(hp)), less    # len(hp): from nowhere

        for b in range(self.n):
            U.append(joined[b])
            S, h = unpack(joined[b][0].to(dev)), joined[b][1].to(dev)
            mn = a.min(1, keepdim=True)
            H.append(torch.where(a <= mn.values + hold, torch.arange(24, device=dev)[None], mn.indices).to(torch.int8).cpu())
            a0 = torch.cat([torch.minimum(a, mn.values + hold), nothing[0]])
            q0 = torch.cat([q + eh * q.sum(1, keepdim=True), nothing[1]])
            got = []
            for S1, h1 in zip(torch.split(S, 15_000), torch.split(h, 15_000)):
                idx, less = origin(b, S1, h1, hp)
                x, y = a0[idx], q0[idx]                      # cubes x moves x 24
                if idx.shape[1] > 1:
                    if less is not None:
                        x, y = x - less[:, :, None], y * torch.exp(less.double())[:, :, None]
                    base, ex = self.cost(b)[None], self.extra[None, :, None]
                    tr = self.tr[None].expand(len(S1), 27, 24)
                    x = torch.cat([x[:, :1], x[:, 1:] + base, torch.gather(x[:, 1:], 2, tr) + base + ex], 1)
                    y = y[:, 0] + ((y[:, 1:] + torch.gather(y[:, 1:], 2, tr) * torch.exp(-ex.double())) * torch.exp(-base.double())).sum(1)
                else:
                    y = y[:, 0]
                got.append((*x.min(1), y))
            a, way, y = (torch.cat(x) for x in zip(*got))
            hp = h
            e = self.ev(b, S)
            a = a + e
            q = y * torch.exp(-(e - e.min()).double())
            q = q / q.sum().clamp(min=1e-300)
            B.append(way.to(torch.int8).cpu())
            Q.append(torch.log(q).float().cpu())
        i = torch.nonzero(h == h_end)[:, 0]
        if len(i) == 0 or not torch.isfinite(a[i[0]].min()):
            return None
        i = int(i[0])
        r = int(a[i].argmin())
        cost = float(a[i, r])
        moves, holds, j = [], [0] * self.n, i
        for b in range(self.n - 1, -1, -1):
            holds[b] = r
            w = int(B[b][j, r])                              # 0: no move, 1-27: a move, 28-54: with its centres
            m = (w - 1) % 27
            if w:
                moves.append((b, m))
                if w > 27:
                    r = int(self.tr[m, r])
            if b:
                S, h = unpack(U[b][0][j : j + 1].to(dev)), U[b][1][j : j + 1].to(dev)
                j = int(origin(b, S, h, U[b - 1][1].to(dev))[0][0, m + 1 if w else 0])
            else:
                j = 0
            r = int(H[b][j, r])
        # backwards: the chance of everything after each step
        g = torch.zeros_like(q)
        g[i] = 1.0
        G: list = [None] * self.n
        for b in range(self.n - 1, -1, -1):
            v = (torch.exp(Q[b].to(dev).double()) * g).sum(1)
            G[b] = (U[b][1], (v / v.sum().clamp(min=1e-300)).cpu())
            if b == 0:
                break
            S, h, hp = unpack(U[b][0].to(dev)), U[b][1].to(dev), U[b - 1][1].to(dev)
            e = self.ev(b, S)
            g = g * torch.exp(-(e - e.min()).double())
            new = torch.zeros(len(hp) + 1, 24, device=dev, dtype=torch.double)
            for S1, h1, x in zip(torch.split(S, 15_000), torch.split(h, 15_000), torch.split(g, 15_000)):
                idx, less = origin(b, S1, h1, hp)
                new.index_add_(0, idx[:, 0], x)
                if idx.shape[1] > 1:
                    y = x[:, None] * torch.exp(-self.cost(b).double())[None]
                    z = torch.zeros_like(y).scatter_add_(2, self.tr[None].expand(len(x), 27, 24), y * torch.exp(-self.extra.double())[None, :, None])
                    y = y + z if less is None else (y + z) * torch.exp(less[:, 1:].double())[:, :, None]
                    new.index_add_(0, idx[:, 1:].reshape(-1), y.reshape(-1, 24))
            g = new[:-1]
            g = g + eh * g.sum(1, keepdim=True)
            g = g / g.max().clamp(min=1e-300)
        return cost, moves[::-1], holds, G

    def along(self, start, moves):
        """The cubes on the way through ``moves`` (tuples of turns), counting the ways that are the same solve: a half
        turn passes a quarter turn either way, opposite layers turn in any order."""
        one = {nm[0]: i for i, nm in enumerate(self.names[:18])}
        runs = []
        for m in [t for mv in moves for t in mv]:
            ax = "UDRLFB".index(m[0]) // 2
            if not runs or runs[-1][0] != ax:
                runs.append((ax, []))
            runs[-1][1].append(m)
        cur = torch.tensor(start, dtype=torch.int8, device=self.dev)
        out = [cur]
        for ax, ms in runs:
            f, g = "UDRLFB"[2 * ax], "UDRLFB"[2 * ax + 1]
            a = cur
            for _ in range(4):
                for _ in range(4):
                    out.append(a)
                    a = a[self.perms[one[g]]]
                a = a[self.perms[one[f]]]
            for m in ms:
                cur = cur[self.perms[one[m]]]
        return torch.stack(out)


def burst(times: list[float]) -> float | None:
    """When more than BURST turns come within 0.8 s: the moment, else None."""
    return next((a for a, b in zip(times, times[BURST:]) if b - a < 0.8), None)


def find(start: str, ev: Evidence, par: Par | None = None, progress=None, device: str | None = None, algs: endings.Algs | None = None) -> Found | None:
    """The likeliest solve of the cube ``start``; None when the two searches have no way in common."""
    par = par or Par()
    part = lambda lo, hi: None if progress is None else (lambda p: progress(lo + (hi - lo) * p))
    with torch.no_grad():
        s = Search(ev, par, device, algs)
        st = np.array([LETTERS.index(c) for c in start], np.int8)
        end = np.array([LETTERS.index(c) for c in SOLVED_COLORS], np.int8)
        r = s.settle(s.run(st, progress=part(0, 0.4)), s.run(end, True, part(0.4, 0.8)), st, end)
        if r is None:
            return None
        cost, mv, holds, G = r
        way = s.along(st, [s.names[m] for _, m in mv])
        # One turn off the way counts as on it: a layer nudged and put back is the same solve.  Really other turns lead
        # further away, since different ways between two cubes differ by at least eight turns in all.
        mine = s.hash(torch.cat([way, way[:, s.perms].reshape(-1, 54)])).cpu()
        sure = np.array([float(v[torch.isin(h, mine)].sum()) for h, v in G])
    # a move is as sure as the least sure step from the move before it to the one after it
    at = [0, *[b for b, _ in mv], s.n]
    moves = [(float(ev.times[b]), s.names[m], int(ev.names[b][holds[b]]), float(sure[at[i] : max(at[i + 2], at[i] + 1)].min())) for i, (b, m) in enumerate(mv)]
    least, weak = float(sure.min()), float(ev.times[int(sure.argmin())])
    # the chances only compare the cubes that were kept: when the right one was dropped, they can't tell
    rush = burst([m[0] for m in moves])
    if rush is not None and least > BURST_SURE:
        least, weak = BURST_SURE, rush
    return Found(moves, least, weak, cost / (s.n * par.bin))


def own_looks(observations: list[Observation], start: str, weight: float = OWN_WEIGHT) -> list[Look]:
    """The readings of Cube Cam's own sticker model."""
    obs = [o for o in observations if o.faces and o.rotation is not None and o.labels is None]
    out = [from_costs(o.t, np.array(o.rotation), s.cost, s.weight) for o, s in zip(obs, colour_costs_picked(obs, False, start, merge=False))]
    for k in out:
        k.weight = weight
    return out


def solve(start: str, observations: list[Observation], looks: list[Look], motion, fps: float, marks: tuple[float, float] | None = None, progress=None, wide: bool = False,
          algs: endings.Algs | None = None, quick: bool = False) -> Decoded | None:
    """``find`` as decode.decode gives its answers; None when it finds nothing.  ``observations``: the readings to
    show and to check the scramble with.  ``wide``: keep WIDE cubes instead (a few times slower): hands over most of
    the cube for a second can push the right one out of the usual number.  ``algs``: last-layer algorithms the person may
    have used: finds more, but can take a known algorithm for another one, so it is at most LISTED sure.  ``quick``: as if the cube was never hidden."""
    if torch is None or len(looks) < 10:
        return None
    par = Par()
    par, usual = replace(par, beam=max(par.beam, WIDE) if wide else par.beam, hidden=0 if quick else MANY, known=KNOWN if algs else 0), par.beam
    ev = gather(looks, fps, marks, par, motion)
    try:
        f = find(start, ev, par, progress, algs=algs)
    except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError):  # something else is using the memory
        log.exception("the search ran out of memory: again with fewer cubes")
        torch.cuda.empty_cache()
        par.beam, par.hidden = usual // 2, 0
        f = find(start, ev, par, progress, algs=algs)
    if f is None:
        return None
    views, _, fit = readings(start, observations)
    half = par.bin / 2
    steps = [Step(t - half, t + half, list(turns), hold, (1 + sure) / 2) for t, turns, hold, sure in f.moves]
    return Decoded(steps, True, f.weak, views, fit, f.sure * LISTED if algs else f.sure)

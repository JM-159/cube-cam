"""The cubes met on the way through a known last-layer algorithm, for the search through every frame (wholesolve.py).

Hands hide most of the cube during fast algorithms, and then the search can drop the right cube.  It keeps a number of
places for the cubes listed here, so a known algorithm is not lost however little of it was seen.  They get no bonus:
the readings still decide between them and every other way.

Cubes are in their own frame (54 colours, indices into LETTERS, white centre on U and green on F).  Only their hashes
are kept: a few million cubes, whatever face the cross is on and however the cube is held.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations, product

import numpy as np

from ..analysis.lastlayer import CORNER_PLLS
from ..cube.model import CORNER_FACELETS, EDGE_FACELETS, SOLVED_COLORS, Cube
from ..cube.notation import invert, mirror_lr, parse
from ..cube.rotations import down_rotation, seq_perm
from .tracker import LETTERS, _rotations

SOLVED = np.array([LETTERS.index(c) for c in SOLVED_COLORS], np.int64)
AXES = ("UD", "RL", "FB")
BETWEEN = ((0,), (0, 1), (0, 1, 2, 3), (0, 3))  # where a layer may stand on its way to a turn of so many quarters
EDGE_ALGS = ("F R U R' U' F'", "f R U R' U' f'")  # OLL in two: the edges first


def _turn(face: str, quarters: int) -> np.ndarray:
    return np.array(seq_perm([face] * quarters)) if quarters % 4 else np.arange(54)


def runs(alg: list[str]) -> list[tuple[str, int, int]]:
    """The layers turned, as (the two opposite faces, quarters of the first, quarters of the second), named as the
    cube was held at the start: rotations, slices and wide turns only change the names that come after them."""
    at = np.arange(54)           # where each sticker of the start is now
    out: list[list] = []
    for m in alg:
        new = at[np.array(seq_perm([m]))]
        was, now = _upright(at), _upright(new)
        step = np.argsort(was)[now]
        hit = next(((ax, a, b) for ax in AXES for a in range(4) for b in range(4)
                    if (_turn(ax[0], a)[_turn(ax[1], b)] == step).all()), None)
        if hit is None:
            raise ValueError(f"can't follow {m}")
        at = new
        ax, a, b = hit
        if a == b == 0:
            continue
        if out and out[-1][0] == ax:
            out[-1][1:] = [(out[-1][1] + a) % 4, (out[-1][2] + b) % 4]
            if out[-1][1] == out[-1][2] == 0:
                out.pop()
        else:
            out.append([ax, a, b])
    return [tuple(r) for r in out]


def _upright(at: np.ndarray) -> np.ndarray:
    """The same cube, held so that every centre is back where it was at the start."""
    return next(at[p] for p in _ROTATIONS if (at[p][4::9] == np.arange(54)[4::9]).all())


_ROTATIONS = [np.array(r) for r in _rotations()[1]]


def ways(alg: list[str]) -> np.ndarray:
    """For each cube met from before the algorithm to its end: the sticker order that makes it from the cube at the end.
    The top layer may stand anywhere before the first turn, a half turn passes a quarter turn either way, and opposite
    layers turn in any order."""
    after = np.arange(54)        # from the end back to the end of this run
    out = [after]
    for ax, a, b in reversed(runs(alg)):
        before = after[_turn(ax[0], -a % 4)][_turn(ax[1], -b % 4)]
        out += [before[_turn(ax[0], i)][_turn(ax[1], j)] for i, j in product(BETWEEN[a], BETWEEN[b])]
        after = before
    out += [after[_turn("U", k)] for k in range(1, 4)]
    return np.unique(np.array(out), axis=0)


def _pieces() -> tuple[list, list]:
    top = lambda fs: [sorted(f, key=lambda i: i // 9) for f in map(tuple, fs) if any(i < 9 for i in f)]
    # corners clockwise from their top sticker, so that twisting is a shift
    def clockwise(f):
        f = list(f)
        k = next(i for i, x in enumerate(f) if x < 9)
        return f[k:] + f[:k]
    return [clockwise(f) for f in CORNER_FACELETS if any(i < 9 for i in f)], top(EDGE_FACELETS)


def _parity(p) -> int:
    return sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p))) % 2


def tops(twisted: bool = False) -> np.ndarray:
    """Every cube with only the last layer (on U) left and its top all one colour; ``twisted``: only its edges need to
    be the right way up."""
    corners, edges = _pieces()
    twists = [t for t in product(range(3), repeat=4) if sum(t) % 3 == 0] if twisted else [(0, 0, 0, 0)]
    out = []
    for c in permutations(range(4)):
        for e in permutations(range(4)):
            if _parity(c) != _parity(e):
                continue
            for t in twists:
                s = SOLVED.copy()
                for at, (piece, tw) in enumerate(zip(c, t)):
                    for k in range(3):
                        s[corners[at][(k + tw) % 3]] = SOLVED[corners[piece][k]]
                for at, piece in enumerate(e):
                    for k in range(2):
                        s[edges[at][k]] = SOLVED[edges[piece][k]]
                out.append(s)
    return np.array(out)


def hashes(ends: np.ndarray, orders: list[np.ndarray], Z):
    """The hashes (sorted, torch) of every cube that ``orders`` (from ``ways``) make from ``ends``, however it is held.
    ``Z``: the 54 x 6 random numbers of wholesolve.Search."""
    import torch

    dev = Z.device
    if not orders:
        return torch.zeros(0, dtype=torch.long, device=dev)
    q = torch.unique(torch.tensor(np.concatenate(orders), dtype=torch.long, device=dev), dim=0)
    s = torch.tensor(ends, device=dev)
    out = []
    for r in _ROTATIONS:
        # the cube held way r shows sticker r[c] at c: name the colours so that its centres are right again
        colour = np.empty(6, np.int64)
        colour[SOLVED[r[4::9]]] = SOLVED[4::9]
        # hash of colour[s[q[r]]], summed over the stickers: one lookup per sticker of the end
        z = Z[:, torch.tensor(colour, device=dev)]                        # 54 cells x the colour before naming
        at = q[:, torch.tensor(r, dtype=torch.long, device=dev)]          # way x cell -> sticker of the end
        for part in torch.split(at, max(1, 200_000 // len(s))):
            col = s[:, part]                                              # ends x ways x 54
            out.append(torch.unique(z[torch.arange(54, device=dev), col].sum(-1).reshape(-1)))
    return torch.unique(torch.cat(out))


@dataclass
class Algs:
    """Last-layer algorithms by what they leave: nothing but a turn of the top, a top of one colour, or a top cross."""
    last: list[list[str]] = field(default_factory=list)      # PLL
    corners: list[list[str]] = field(default_factory=list)   # a PLL that only places the corners, when done in two
    tops: list[list[str]] = field(default_factory=list)      # OLL
    edges: list[list[str]] = field(default_factory=list)     # OLL's edges, when done in two

    def __add__(self, o: "Algs") -> "Algs":
        return Algs(self.last + o.last, self.corners + o.corners, self.tops + o.tops, self.edges + o.edges)


def from_library(lib) -> Algs:
    """The PLL and OLL algorithms of the library, and the usual ones for doing either in two."""
    every = lambda s, ids=None: [a for c in lib.cases.get(s, []) if ids is None or c.id in ids for a in c.algs]
    return Algs(every("PLL"), every("PLL", CORNER_PLLS), every("OLL"), [parse(a) for a in EDGE_ALGS])


def from_solve(scramble: str, solution: str) -> Algs:
    """The last-layer algorithms someone did in a solve (nothing when it can't be followed to the end)."""
    from ..analysis.phases import split

    out = Algs()
    start, moves = Cube(SOLVED_COLORS).move(parse(scramble)), parse(solution)
    ph = split(start, moves)
    if not ph.solved or "f2l" not in ph.reached:
        return out
    # every moment with the first two layers whole that brought the last layer further
    level = lambda s: 0 if not s.f2l else 4 if s.solved_upto_auf else 3 if s.oriented and s.corners_permuted else 2 if s.oriented else 1 if s.edges_oriented else 0
    at = ph.reached["f2l"]
    for i in range(at + 1, len(moves) + 1):
        new = level(ph.statuses[i])
        if new > level(ph.statuses[at]):
            part = invert(parse(down_rotation(ph.states[at], ph.cross_color))) + moves[at:i]     # as held with the cross down
            [out.edges, out.tops, out.corners, out.last][new - 1].append(part)
            at = i
    return out


_kept: tuple = (None, None)     # the last answer of ``known``: takes seconds to make, the same for every video


def known(Z, algs: Algs) -> list:
    """The hashes on the way through the last algorithm, and through any before it."""
    import torch

    global _kept
    key = (str(Z.device), repr(algs))
    if _kept[0] == key:
        return [h.to(Z.device) for h in _kept[1]]
    both = lambda some: [ways(m) for m in {tuple(x): x for a in some for x in (a, mirror_lr(a))}.values()]   # with either hand
    turned = np.array([SOLVED[_turn("U", k)] for k in range(4)])
    out = [hashes(turned, both([*algs.last, *map(invert, algs.last)]), Z),
           torch.unique(torch.cat([hashes(tops(), both([*algs.tops, *algs.corners]), Z), hashes(tops(True), both(algs.edges), Z)]))]
    _kept = (key, [h.cpu() for h in out])
    return out

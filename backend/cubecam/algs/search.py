"""Find algorithms by meeting in the middle (used by ``generate.py``).

Every algorithm X that leaves a chosen set of stickers alone (say, the first two layers) can be
split into two halves, X = A + inverse(B), where A and B are short sequences that start from the
solved cube and put those stickers in the *same* places.  So we list every sequence up to
``depth`` moves in a set of comfortable faces (e.g. R, U, F), file each one under where it puts
the kept stickers, and every two sequences in the same file make an algorithm of up to
2 * depth moves.  numpy does the listing; Python only looks at the matching pairs.

Moves are face turns only (no rotations, slices or wide moves), so the centres never move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..cube.model import move_perm
from ..cube.notation import invert

_OPPOSITE = {"U": "D", "D": "U", "R": "L", "L": "R", "F": "B", "B": "F"}
_ORDER = "URFDLB"


def _to_map(move: str) -> np.ndarray:
    """position -> position a sticker moves to under ``move``."""
    p = move_perm(move)
    to = np.empty(54, dtype=np.uint8)
    for i, src in enumerate(p):
        to[src] = i
    return to


@dataclass
class Half:
    """All sequences up to some depth in one set of faces, one per cube state."""

    moves: list[str]
    loc: np.ndarray  # (n, 54) uint8: where each sticker is
    parent: np.ndarray  # (n,) int32 index of the sequence one move shorter (-1 for the start)
    last: np.ndarray  # (n,) int8 index into ``moves`` of the last move (-1 for the start)
    depth: np.ndarray  # (n,) int8 number of moves

    def sequence(self, i: int) -> list[str]:
        out = []
        while self.parent[i] >= 0:
            out.append(self.moves[self.last[i]])
            i = self.parent[i]
        return out[::-1]


def _hash(rows: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (rows.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)


def enumerate_half(faces: str, depth: int, no_first: str = "U", start_moves: list[str] | None = None) -> Half:
    """Every distinct cube state reachable in ``depth`` moves of ``faces`` (e.g. "RUF").

    Sequences never turn the same face twice in a row, turn opposite faces in one fixed order,
    and never start with a face in ``no_first`` (a U turn first is just an AUF).  With
    ``start_moves`` the sequences start from the cube after those moves instead of from solved
    (the start moves are not part of the sequences)."""
    moves = [f + s for f in faces for s in ("", "'", "2")]
    to = np.stack([_to_map(m) for m in moves])
    face_of = np.array([_ORDER.index(m[0]) for m in moves], dtype=np.int8)
    rng = np.random.default_rng(1)
    w = rng.integers(1, 2**63, size=54, dtype=np.uint64)

    start = np.arange(54, dtype=np.uint8)
    for m in start_moves or []:
        start = _to_map(m)[start]
    start = start[None, :]
    locs, parents, lasts = [start], [np.array([-1], np.int32)], [np.array([-1], np.int8)]
    depths = [np.zeros(1, np.int8)]
    seen = set(_hash(start, w).tolist())
    frontier, f_index, f_face = start, np.array([0]), np.array([-1], np.int8)
    offset = 1
    for d in range(depth):
        new_loc, new_par, new_last = [], [], []
        for mi, m in enumerate(moves):
            fm = face_of[mi]
            ok = f_face != fm
            # opposite faces commute: only allow them in _ORDER order (U before D, ...)
            opp = _ORDER.index(_OPPOSITE[m[0]])
            if opp < fm:
                ok &= f_face != opp
            if d == 0 and m[0] in no_first:
                continue
            if not ok.any():
                continue
            nl = to[mi][frontier[ok]]
            new_loc.append(nl)
            new_par.append(f_index[ok])
            new_last.append(np.full(len(nl), mi, np.int8))
        if not new_loc:
            break
        nl = np.concatenate(new_loc)
        npar = np.concatenate(new_par).astype(np.int32)
        nlast = np.concatenate(new_last)
        h = _hash(nl, w)
        _, first = np.unique(h, return_index=True)
        first.sort()
        keep = np.array([hv not in seen for hv in h[first].tolist()], dtype=bool)
        first = first[keep]
        seen.update(h[first].tolist())
        nl, npar, nlast = nl[first], npar[first], nlast[first]
        locs.append(nl)
        parents.append(npar)
        lasts.append(nlast)
        depths.append(np.full(len(nl), d + 1, np.int8))
        frontier, f_index, f_face = nl, np.arange(offset, offset + len(nl)), face_of[nlast]
        offset += len(nl)
    return Half(moves, np.concatenate(locs), np.concatenate(parents), np.concatenate(lasts), np.concatenate(depths))


def matches(a: Half, b: Half, keep: list[int], max_group: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """All (i, j) with sequence i of ``a`` and sequence j of ``b`` putting the ``keep`` stickers
    in the same places, so that a.sequence(i) + inverse(b.sequence(j)) keeps them where they
    were before a's start moves."""
    rng = np.random.default_rng(2)
    w = rng.integers(1, 2**63, size=len(keep), dtype=np.uint64)
    ha = _hash(a.loc[:, keep], w)
    hb = ha if b is a else _hash(b.loc[:, keep], w)
    ob = np.argsort(hb, kind="stable")
    hbs = hb[ob]
    lo = np.searchsorted(hbs, ha, side="left")
    hi = np.searchsorted(hbs, ha, side="right")
    n = np.minimum(hi - lo, max_group)
    has = np.flatnonzero(n > 0)
    ii = np.repeat(has, n[has])
    offs = np.arange(len(ii)) - np.repeat(np.cumsum(n[has]) - n[has], n[has])
    jj = ob[lo[ii] + offs]
    if b is a:
        keep_pair = ii != jj
        ii, jj = ii[keep_pair], jj[keep_pair]
    return ii, jj


def inverse_loc(half: Half) -> np.ndarray:
    """(n, 54): which sticker is at each position."""
    inv = np.empty_like(half.loc)
    np.put_along_axis(inv, half.loc.astype(np.intp), np.arange(54, dtype=np.uint8)[None, :].repeat(len(inv), 0), axis=1)
    return inv


def join(a: Half, i: int, b: Half, j: int) -> list[str]:
    """The algorithm a.sequence(i) + inverse(b.sequence(j))."""
    return a.sequence(i) + invert(b.sequence(j))

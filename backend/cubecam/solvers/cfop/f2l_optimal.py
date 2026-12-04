"""The fewest face turns that solve one F2L pair, and a hand-friendly way to do it.

For a cube with the cross on D: an IDA* search over face turns that solves one slot while keeping
the cross and the slots already solved.  Unlike the trigger search in f2l.py it also finds pairs
whose pieces sit in another slot.

Pruning: for each slot, a table of the moves needed to bring (the pair's corner, its edge, one
cross edge) home (24^3 entries per cross edge), plus the cross distance table.  The largest of
these is a lower bound, so the first solution found at a depth is the shortest.  Every pair is
solved in under 0.2 s.

``hand_friendly`` keeps to R and U turns (then L, then F) in any of the four y holds, at most
HAND_EXTRA turns longer than the shortest.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ...cube.model import CORNER_FACELETS, EDGE_FACELETS, Cube, move_perm
from ...cube.notation import count_moves
from ...cube.rotations import FACE_MOVES
from . import cross as X

CS = [k for c in CORNER_FACELETS for k in c]   # 24 corner stickers
ES = X.EDGE_STICKERS                           # 24 edge stickers
CPOS = {f: i for i, f in enumerate(CS)}
EPOS = {f: i for i, f in enumerate(ES)}
SLOT_PIECES = {"FR": (4, 8), "FL": (5, 9), "BL": (6, 10), "BR": (7, 11)}  # corner, edge index
SLOT_FACES = {"FR": ("F", "R"), "FL": ("F", "L"), "BL": ("B", "L"), "BR": ("B", "R")}
MAX_DEPTH = 12
NM = len(FACE_MOVES)
FACE_OF = [m[0] for m in FACE_MOVES]
OPPOSITE = {"U": "D", "D": "U", "R": "L", "L": "R", "F": "B", "B": "F"}
HAND_SETS = ("RU", "RUL", "RUF", "RULF")  # finger-friendly turn sets, best first
HAND_EXTRA = 2                            # extra turns allowed for a friendlier solution


@lru_cache(maxsize=1)
def _tables():
    """Where a tracked sticker goes for each move: corner (18 x 24) and edge (18 x 24) tables."""
    ct = np.zeros((NM, 24), int)
    et = np.zeros((NM, 24), int)
    for mi, m in enumerate(FACE_MOVES):
        perm = move_perm(m)
        dest = [0] * 54
        for i, j in enumerate(perm):
            dest[j] = i
        for p, f in enumerate(CS):
            ct[mi, p] = CPOS[dest[f]]
        for p, f in enumerate(ES):
            et[mi, p] = EPOS[dest[f]]
    return ct, et


def _home(slot: str) -> tuple[int, int]:
    ci, ei = SLOT_PIECES[slot]
    return CPOS[CORNER_FACELETS[ci][0]], EPOS[EDGE_FACELETS[ei][0]]


@lru_cache(maxsize=None)
def _prune(slot: str, xi: int) -> np.ndarray:
    """Moves needed to bring the slot's corner, its edge and cross edge xi home (BFS)."""
    ct, et = _tables()
    xt = X.move_table()
    c0, e0 = _home(slot)
    dist = np.full(24 ** 3, -1, np.int8)
    enc = lambda c, e, x: (c * 24 + e) * 24 + x  # noqa: E731
    start = enc(c0, e0, X.SOLVED_POS[xi])
    dist[start] = 0
    frontier = np.array([start])
    d = 0
    while frontier.size:
        c, rem = np.divmod(frontier, 576)
        e, x = np.divmod(rem, 24)
        nxt = np.unique(np.concatenate([enc(ct[m, c], et[m, e], xt[m, x]) for m in range(NM)]))
        nxt = nxt[dist[nxt] == -1]
        d += 1
        dist[nxt] = d
        frontier = nxt
    return dist


def _home_letter(f: int) -> str:
    return "URFDLB"[f // 9]


def _locate(cube: Cube, slot: str) -> tuple[int, int]:
    """Where the slot's corner (its D sticker) and edge (its first sticker) are now."""
    rel = cube.relative()
    ci, ei = SLOT_PIECES[slot]
    want_c = {"D", *[ch for ch in ("F", "R", "B", "L") if any(_home_letter(f) == ch for f in CORNER_FACELETS[ci])]}
    want_e = {_home_letter(f) for f in EDGE_FACELETS[ei]}
    c = e = None
    for fl in CORNER_FACELETS:
        if {rel[f] for f in fl} == want_c:
            c = CPOS[next(f for f in fl if rel[f] == "D")]
    lead = _home_letter(EDGE_FACELETS[ei][0])
    for fl in EDGE_FACELETS:
        if {rel[f] for f in fl} == want_e:
            e = EPOS[next(f for f in fl if rel[f] == lead)]
    return c, e


def slot_done(cube: Cube, slot: str) -> bool:
    return _locate(cube, slot) == _home(slot)


def solve_pair(cube: Cube, slot: str, max_depth: int = MAX_DEPTH, keep: set | None = None, faces: str = "URFDLB") -> list[str] | None:
    """Fewest face turns (from ``faces``) that solve ``slot`` keeping the cross and the ``keep``
    slots.  The cube is held with the cross on D.  None if longer than max_depth."""
    ct, et = _tables()
    xt = X.move_table()
    xdist = X.distance_table()
    slots = [slot] + sorted(keep or set())
    homes = [_home(s) for s in slots]
    pieces0 = [_locate(cube, s) for s in slots]
    if any(c is None or e is None for c, e in pieces0):
        return None
    cross0 = list(X.cross_state(cube))
    pr = {s: [_prune(s, i) for i in range(4)] for s in slots}
    solved_cross = list(X.SOLVED_POS)

    def h(cr, pcs):
        best = int(xdist[X._encode(*cr)])
        for s, (c, e) in zip(slots, pcs):
            for i in range(4):
                v = int(pr[s][i][(c * 24 + e) * 24 + cr[i]])
                if v > best:
                    best = v
        return best

    path: list[int] = []
    allowed = [m for m in range(NM) if FACE_OF[m] in faces]

    def dfs(cr, pcs, g, bound, last):
        hv = h(cr, pcs)
        if g + hv > bound:
            return False
        if hv == 0 and all(p == hm for p, hm in zip(pcs, homes)) and list(cr) == solved_cross:
            return True
        for m in allowed:
            f = FACE_OF[m]
            if last is not None:
                lf = FACE_OF[last]
                if f == lf or (OPPOSITE[f] == lf and f > lf):
                    continue
            path.append(m)
            if dfs([int(xt[m, x]) for x in cr], [(int(ct[m, c]), int(et[m, e])) for c, e in pcs], g + 1, bound, m):
                return True
            path.pop()
        return False

    for bound in range(h(cross0, pieces0), max_depth + 1):
        if dfs(cross0, pieces0, 0, bound, None):
            return [FACE_MOVES[m] for m in path]
    return None


def _slot_now(before: Cube, after: Cube, slot: str) -> str:
    """Where slot ``slot`` of ``before`` is named after a y turn (slots are named by position)."""
    a, b = SLOT_FACES[slot]
    cb, ca = before.center_colors(), after.center_colors()
    want = frozenset((cb[a], cb[b]))
    return next(s for s, (x, y) in SLOT_FACES.items() if frozenset((ca[x], ca[y])) == want)


def hand_friendly(cube: Cube, slot: str, keep: set, shortest: int) -> list[str] | None:
    """The shortest solution using only R and U turns (then L, then F) in any of the four y holds,
    at most HAND_EXTRA turns longer than ``shortest``; written with its y turn first."""
    best = None
    for faces in HAND_SETS:
        for r in ("", "y", "y2", "y'"):
            cr = cube.move([r]) if r else cube
            limit = shortest + HAND_EXTRA if best is None else count_moves(best) - 1
            sol = solve_pair(cr, _slot_now(cube, cr, slot), max_depth=limit,
                             keep={_slot_now(cube, cr, k) for k in keep}, faces=faces)
            if sol is not None:
                cand = ([r] if r else []) + sol
                if best is None or count_moves(cand) < count_moves(best):
                    best = cand
        if best is not None:
            return best
    return None

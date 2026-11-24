"""Optimal cross on D.

State = where the D-coloured sticker of each cross edge (DF, DR, DB, DL) is, out of the 24 edge
sticker positions -> 24^4 = 331,776 slots (190,080 reachable).  One breadth-first search from the
solved cross (vectorised with numpy) gives the exact distance of every cross; it's cached on disk.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ...cube.model import EDGE_FACELETS, Cube, move_perm
from ...cube.rotations import FACE_MOVES

TABLE = Path(__file__).resolve().parents[3] / "data" / "tables" / "cross_dist.npy"

EDGE_STICKERS = [k for pair in EDGE_FACELETS for k in pair]  # 24 facelet indices
POS = {f: i for i, f in enumerate(EDGE_STICKERS)}
CROSS_EDGES = [("D", "F"), ("D", "R"), ("D", "B"), ("D", "L")]
SOLVED_POS = tuple(POS[k] for k in (28, 32, 34, 30))  # D2, D6, D8, D4

# Move preference when several optimal crosses exist (lower is nicer to perform).
_PENALTY = {"R": 0.0, "U": 0.0, "F": 0.1, "L": 0.2, "D": 0.3, "B": 0.6}


@lru_cache(maxsize=1)
def move_table() -> np.ndarray:
    """T[m, p] = new position of an edge sticker at position p after move m."""
    t = np.zeros((len(FACE_MOVES), 24), dtype=np.int64)
    for mi, m in enumerate(FACE_MOVES):
        perm = move_perm(m)
        dest = [0] * 54
        for i, j in enumerate(perm):
            dest[j] = i
        for p, f in enumerate(EDGE_STICKERS):
            t[mi, p] = POS[dest[f]]
    return t


def _encode(a, b, c, d):
    return ((a * 24 + b) * 24 + c) * 24 + d


def _build() -> np.ndarray:
    T = move_table()
    dist = np.full(24**4, -1, dtype=np.int8)
    start = _encode(*SOLVED_POS)
    dist[start] = 0
    frontier = np.array([start], dtype=np.int64)
    depth = 0
    while frontier.size:
        a, rem = np.divmod(frontier, 24**3)
        b, rem = np.divmod(rem, 24**2)
        c, d = np.divmod(rem, 24)
        nxt = []
        for mi in range(len(FACE_MOVES)):
            n = _encode(T[mi, a], T[mi, b], T[mi, c], T[mi, d])
            n = n[dist[n] == -1]
            nxt.append(n)
        n = np.unique(np.concatenate(nxt))
        n = n[dist[n] == -1]
        depth += 1
        dist[n] = depth
        frontier = n
    return dist


@lru_cache(maxsize=1)
def distance_table() -> np.ndarray:
    if TABLE.exists():
        return np.load(TABLE)
    dist = _build()
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    np.save(TABLE, dist)
    return dist


def cross_state(cube: Cube) -> tuple[int, int, int, int]:
    rel = cube.relative()
    out = []
    for want in CROSS_EDGES:
        ws = set(want)
        for fl in EDGE_FACELETS:
            if {rel[fl[0]], rel[fl[1]]} == ws:
                k = fl[0] if rel[fl[0]] == "D" else fl[1]
                out.append(POS[k])
                break
    return tuple(out)


def cross_distance(cube: Cube) -> int:
    return int(distance_table()[_encode(*cross_state(cube))])


def solve_cross(cube: Cube, limit: int = 8) -> list[list[str]]:
    """Up to ``limit`` optimal cross solutions, nicest first."""
    dist = distance_table()
    T = move_table()
    start = cross_state(cube)
    d0 = int(dist[_encode(*start)])
    sols: list[list[str]] = []
    cap = max(limit * 6, 24)

    def dfs(state, d, path):
        if len(sols) >= cap:
            return
        if d == 0:
            sols.append(list(path))
            return
        for mi, m in enumerate(FACE_MOVES):
            if path and path[-1][0] == m[0]:
                continue
            # canonical order for commuting opposite faces (avoid duplicates like U D vs D U)
            if path and _opposite(path[-1][0], m[0]) and "URF".find(m[0]) < 0:
                continue
            n = tuple(int(T[mi, p]) for p in state)
            if dist[_encode(*n)] == d - 1:
                path.append(m)
                dfs(n, d - 1, path)
                path.pop()

    dfs(start, d0, [])
    sols.sort(key=lambda s: (sum(_PENALTY[m[0]] for m in s), s))
    return sols[:limit]


def _opposite(a: str, b: str) -> bool:
    return {a, b} in ({"U", "D"}, {"R", "L"}, {"F", "B"})

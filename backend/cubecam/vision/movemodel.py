"""How likely each face turn is after the previous one in a CFOP solve.

Learnt from the algorithm library and from CFOP solutions made by Cube Cam's own solver on
random scrambles, so common patterns (R U R', U' L' U L, ...) are cheap for the video tracker
and unusual pairs (B2 F') are expensive: a misread view then can't easily be explained away
with invented turns.

Turns are counted as the person holds the cube (rotations removed; a wide or slice turn is
counted as the face turn it contains), as pairs of (previous turn, next turn).
"""

from __future__ import annotations

import os
import random
from functools import lru_cache

import numpy as np

from ..cube.rotations import FACE_MOVES

CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "data", "tables", "move_bigram.npy")
START = len(FACE_MOVES)  # "no previous turn"
_WIDE_TO_FACE = {"r": "L", "l": "R", "u": "D", "d": "U", "f": "B", "b": "F", "Rw": "L", "Lw": "R", "Uw": "D", "Dw": "U", "Fw": "B", "Bw": "F", "M": "L", "E": "D", "S": "F"}


def _face_tokens(moves: list[str]) -> list[int]:
    """Face-turn indices of a move list: rotations dropped, wide/slice turns as a face turn."""
    out = []
    for m in moves:
        base = m.rstrip("2'")
        suffix = m[len(base):]
        if base in ("x", "y", "z"):
            continue
        if base in _WIDE_TO_FACE:
            # r = L x: the layers that move relative to the rest are the same as an L turn
            # (direction kept; good enough for "what usually comes next")
            base = _WIDE_TO_FACE[base]
        tok = base + suffix
        if tok in FACE_MOVES:
            out.append(FACE_MOVES.index(tok))
    return out


def _training_sequences(n_solves: int) -> list[list[int]]:
    from ..algs.library import all_algs
    from ..cube.model import SOLVED_COLORS, Cube
    from ..solvers.cfop.solver import solve_cfop

    seqs = []
    for _, alg in all_algs():
        seqs.append(_face_tokens(alg))
    rng = random.Random(1234)
    for _ in range(n_solves):
        scr = [rng.choice(FACE_MOVES) for _ in range(22)]
        sol = solve_cfop(Cube(SOLVED_COLORS).move(scr))
        for st in sol.steps:
            seqs.append(_face_tokens(st.moves))
    return seqs


@lru_cache(maxsize=1)
def bigram_nll() -> np.ndarray:
    """(19 x 18) negative log probability of the next turn given the previous one (row 18 = start)."""
    if os.path.exists(CACHE):
        return np.load(CACHE)
    counts = np.ones((START + 1, START))  # add-one smoothing
    for seq in _training_sequences(1000):
        prev = START
        for t in seq:
            counts[prev, t] += 1
            prev = t
    p = counts / counts.sum(axis=1, keepdims=True)
    nll = -np.log(p)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.save(CACHE, nll)
    return nll

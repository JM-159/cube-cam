"""Whole-cube rotations: the 24 orientations, and rewriting moves across a rotation."""

from __future__ import annotations

from functools import lru_cache

from .model import SOLVED_COLORS, Cube, compose, move_perm, seq_perm
from .notation import parse, simplify

FACE_MOVES = [f + s for f in "URFDLB" for s in ("", "'", "2")]
SLICE_MOVES = [f + s for f in "MES" for s in ("", "'", "2")]
WIDE_MOVES = [f + s for f in ("Rw", "Lw", "Uw", "Dw", "Fw", "Bw") for s in ("", "'", "2")]
ROTATION_MOVES = [f + s for f in "xyz" for s in ("", "'", "2")]


@lru_cache(maxsize=1)
def orientations() -> dict[str, str]:
    """centre-colour signature (URFDLB centres of the standard cube after the rotation) -> shortest rotation."""
    out: dict[str, str] = {}
    frontier = [""]
    seen = set()
    for _ in range(4):
        nxt = []
        for rot in frontier:
            c = Cube(SOLVED_COLORS).move(rot) if rot else Cube(SOLVED_COLORS)
            sig = "".join(c.s[i] for i in (4, 13, 22, 31, 40, 49))
            if sig in seen:
                continue
            seen.add(sig)
            out[sig] = rot
            for r in ("x", "x'", "x2", "y", "y'", "y2", "z", "z'", "z2"):
                nxt.append((rot + " " + r).strip())
        frontier = nxt
    assert len(out) == 24
    return out


def rotation_for_centers(centers: str) -> str | None:
    """Rotation that turns the standard-oriented cube into one with these URFDLB centre colours."""
    return orientations().get(centers)


@lru_cache(maxsize=None)
def _move_by_perm() -> dict:
    return {move_perm(m): m for m in FACE_MOVES + SLICE_MOVES + WIDE_MOVES + ROTATION_MOVES}


@lru_cache(maxsize=None)
def _conj(move: str, rot: str) -> str:
    from .notation import invert

    r = parse(rot)
    rinv = invert(r)
    # do rot^-1, then the move, then rot
    p = compose(compose(seq_perm(rinv), move_perm(move)), seq_perm(r))
    m = _move_by_perm().get(p)
    if m is None:
        raise ValueError(f"cannot rewrite {move} across {rot}")
    return m


def conjugate(moves, rot: str) -> list[str]:
    """Moves M' with  rot + M'  ==  M + rot  (so a rotation can be moved to the front)."""
    if not rot:
        return list(moves)
    return [_conj(m, rot) for m in moves]


def combine_rotations(a: str, b: str) -> str:
    """Shortest rotation equal to doing a then b."""
    target = Cube(SOLVED_COLORS).move((a + " " + b).strip()) if (a or b) else Cube(SOLVED_COLORS)
    sig = "".join(target.s[i] for i in (4, 13, 22, 31, 40, 49))
    return orientations()[sig]


def simplify_all(moves):
    return simplify(moves)


TO_DOWN = ["", "x", "x'", "x2", "z", "z'"]


def down_rotation(cube: Cube, color: str) -> str:
    """Rotation (x/z) that puts the centre of ``color`` on the bottom."""
    for r in TO_DOWN:
        c = cube.move(r) if r else cube
        if c.center_colors()["D"] == color:
            return r
    raise ValueError(f"No centre has colour {color!r}")


def to_frame(moves, rot: str) -> list[str]:
    """Moves found on ``cube.move(rot)`` rewritten so they apply to ``cube`` itself (no rotation)."""
    if not rot:
        return list(moves)
    from .notation import fmt, invert

    return conjugate(moves, fmt(invert(parse(rot))))

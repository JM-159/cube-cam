"""How comfortable an algorithm is to turn: a simple first model (lower = more fluent).

Each turn costs roughly what it takes a two-handed solver: R and U turns are the quickest
(wrist turns and index flicks), D and L a little slower, F slower again (needs a regrip or an
awkward finger), and B the slowest.  Half turns cost a bit more than quarter turns.  Moving from
the R/U "home" grip to another face, or between two other faces, adds a regrip cost.  An
algorithm that stays on R and U only gets a small bonus, since it never leaves the home grip.

This is a heuristic to put the friendliest algorithm first; it doesn't model wrist position or
finger tricks in detail (that comes with the hand-friendly solutions on the roadmap).
"""

from __future__ import annotations

from ..cube.notation import parse

_QUARTER = {"R": 1.0, "U": 1.0, "D": 1.3, "L": 1.4, "F": 1.5, "B": 2.3, "M": 1.3, "S": 2.2, "E": 2.0}
_HALF_EXTRA = {"R": 0.3, "U": 0.2, "D": 0.4, "L": 0.4, "F": 0.6, "B": 0.6, "M": 0.4, "S": 0.6, "E": 0.6}
_HOME = {"R", "U"}
REGRIP = 0.3
ROTATION = 1.2


def _face(move: str) -> str:
    return move[0].upper() if move[0] in "rludfb" else move[0]


def score(moves) -> float:
    seq = parse(moves) if isinstance(moves, str) else list(moves)
    total = 0.0
    prev = None
    faces = set()
    for m in seq:
        f = _face(m)
        if f in "xyz":
            total += ROTATION
            prev = None
            continue
        faces.add(f)
        cost = _QUARTER.get(f, 1.5)
        if m.endswith("2"):
            cost += _HALF_EXTRA.get(f, 0.5)
        if m[0] in "rlfbud" or "w" in m:  # wide turns: a little slower than the face turn
            cost += 0.15
        if prev is not None and f != prev and (f not in _HOME or prev not in _HOME):
            cost += REGRIP
        total += cost
        prev = f
    if faces and faces <= _HOME:
        total -= 0.5
    return round(total, 2)

"""Move notation: parse, invert, simplify and count."""

from __future__ import annotations

import re

from .model import split_move

_TOKEN = re.compile(r"([URFDLBMESxyzurfdlb]w?)(\d*)('?)")
_FACE_AXIS = {
    "U": 1, "D": 1, "E": 1, "Uw": 1, "Dw": 1, "y": 1,
    "R": 0, "L": 0, "M": 0, "Rw": 0, "Lw": 0, "x": 0,
    "F": 2, "B": 2, "S": 2, "Fw": 2, "Bw": 2, "z": 2,
}


def parse(text: str) -> list[str]:
    """Parse a move string into canonical tokens.

    Accepts: R R' R2 R2' R3, wide moves as r / Rw, slices M E S, rotations x y z,
    curly quotes, and ignores brackets, commas and repeat-free grouping.
    Raises ValueError on anything it does not understand.
    """
    cleaned = (
        text.replace("’", "'").replace("‘", "'").replace("`", "'").replace("′", "'")
    )
    cleaned = re.sub(r"[()\[\],;]", " ", cleaned)
    moves: list[str] = []
    for chunk in cleaned.split():
        pos = 0
        while pos < len(chunk):
            m = _TOKEN.match(chunk, pos)
            if not m or m.end() == pos:
                raise ValueError(f"Can't read move {chunk[pos:]!r} in {text!r}")
            base, digits, prime = m.groups()
            if base.endswith("w"):
                base = base[0].upper() + "w"
            n = int(digits) if digits else 1
            if prime:
                n = -n
            n %= 4
            pos = m.end()
            if n == 0:
                continue
            moves.append(base + {1: "", 2: "2", 3: "'"}[n])
    for mv in moves:
        split_move(mv)  # validate
    return moves


def fmt(moves) -> str:
    return " ".join(moves)


def _base_power(move: str) -> tuple[str, int]:
    base = move.rstrip("2'")
    if move.endswith("'"):
        return base, 3
    if move.endswith("2"):
        return base, 2
    return base, 1


def _make(base: str, power: int) -> str | None:
    power %= 4
    if power == 0:
        return None
    return base + {1: "", 2: "2", 3: "'"}[power]


def invert(moves) -> list[str]:
    out = []
    for m in reversed(list(moves)):
        base, p = _base_power(m)
        out.append(_make(base, -p))
    return out


def simplify(moves) -> list[str]:
    """Merge/cancel consecutive turns of the same layer: U U' -> (nothing), R R -> R2.

    Also merges across parallel layers on the same axis (R L R -> R2 L), since those commute.
    Cube rotations are never merged across other moves.
    """
    out: list[str] = []
    for m in moves:
        base, p = _base_power(m)
        merged = False
        k = len(out) - 1
        while k >= 0:
            b2, p2 = _base_power(out[k])
            if b2 == base:
                new = _make(base, p + p2)
                if new is None:
                    out.pop(k)
                else:
                    out[k] = new
                merged = True
                break
            same_axis = _FACE_AXIS.get(b2) == _FACE_AXIS.get(base)
            if not same_axis or b2 in ROT or base in ROT:
                break
            k -= 1
        if not merged:
            out.append(m)
    return out


ROT = ("x", "y", "z")


def count_moves(moves, metric: str = "htm") -> int:
    """Move count without cube rotations.  htm: every face/slice/wide turn = 1."""
    return sum(1 for m in moves if _base_power(m)[0] not in ("x", "y", "z"))


def count_rotations(moves) -> int:
    return sum(1 for m in moves if _base_power(m)[0] in ("x", "y", "z"))


def mirror_lr(moves) -> list[str]:
    """Mirror an algorithm left<->right: R -> L', L -> R', Rw -> Lw', M and x unchanged,
    every y/z-axis move inverted (U -> U', F -> F', y -> y')."""
    swap = {"R": "L", "L": "R", "Rw": "Lw", "Lw": "Rw"}
    out = []
    for m in moves:
        base, p = _base_power(m)
        if base in ("M", "x"):
            out.append(m)
        else:
            out.append(_make(swap.get(base, base), -p))
    return out

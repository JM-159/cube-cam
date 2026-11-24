"""Read a solve reconstruction typed or pasted by a person.

Format (one or more lines):
    x2 y            // inspection rotations
    R' U' F@0.42 ...  // optional time per move: move@seconds (or @milliseconds, see below)
Comments start with // and run to the end of the line.  Brackets and commas are ignored.
Times: seconds since the timer started (``R@1.23``).  If every time is a whole number and some
are above 300, they are read as milliseconds (smart-cube exports).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..cube.notation import parse

_COMMENT = re.compile(r"//.*?$", re.MULTILINE)


@dataclass
class TimedMove:
    move: str
    t: float | None  # seconds since the timer started


class ParseError(ValueError):
    pass


def parse_solution(text: str) -> list[TimedMove]:
    cleaned = _COMMENT.sub(" ", text)
    cleaned = re.sub(r"[()\[\],;]", " ", cleaned)
    raw: list[tuple[str, str | None]] = []
    for tok in cleaned.split():
        if "@" in tok:
            mv, _, t = tok.partition("@")
            if not re.fullmatch(r"\d+(\.\d+)?", t):
                raise ParseError(f"Can't read the time in {tok!r}. Write it like R@1.25")
        else:
            mv, t = tok, None
        if not mv:
            raise ParseError(f"{tok!r} has a time but no move")
        try:
            moves = parse(mv)
        except ValueError:
            raise ParseError(f"Can't read the move {mv!r}")
        for m in moves:
            raw.append((m, t))

    times = [t for _, t in raw if t is not None]
    scale = 1.0
    if times and all("." not in t for t in times) and max(float(t) for t in times) > 300:
        scale = 0.001
    out = [TimedMove(m, float(t) * scale if t is not None else None) for m, t in raw]

    timed = [m.t for m in out if m.t is not None]
    if timed and len(timed) != len(out):
        untimed_turns = [m.move for m in out if m.t is None and m.move[0] not in "xyz"]
        if untimed_turns:
            raise ParseError(
                f"Some turns have times and some don't (e.g. {untimed_turns[0]}). "
                "Add a time to every turn, or to none. Rotations may stay without a time."
            )
        # rotations often have no time: give them the time of the next timed move
        nxt = None
        for m in reversed(out):
            if m.t is None:
                m.t = nxt
            else:
                nxt = m.t
        last = None
        for m in out:
            if m.t is None:
                m.t = last
            else:
                last = m.t
        missing = sum(1 for m in out if m.t is None)
        if missing:
            raise ParseError("Some moves have times and some don't; add a time to every turn or to none.")
    if timed:
        for a, b in zip(out, out[1:]):
            if b.t < a.t - 1e-9:
                raise ParseError(f"Times must go up: {a.move}@{a.t:g} is followed by {b.move}@{b.t:g}.")
    return out

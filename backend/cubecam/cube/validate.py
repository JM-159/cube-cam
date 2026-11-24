"""Check that a colour input is a real, solvable 3x3 cube and explain any problem."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .model import CENTERS, COLOR_NAMES, FACES, Cube, cubies

FACE_NAMES = {"U": "top (U)", "R": "right (R)", "F": "front (F)", "D": "bottom (D)", "L": "left (L)", "B": "back (B)"}


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    # facelet indices worth highlighting in the editor
    bad_stickers: list[int] = field(default_factory=list)


_WORD = {"U": "top", "D": "bottom", "F": "front", "B": "back", "R": "right", "L": "left"}


def piece_words(code: str) -> str:
    """'URF' -> 'top-front-right', 'FL' -> 'front-left'."""
    order = "UDFBRL"
    return "-".join(_WORD[c] for c in sorted(code, key=order.index))


def _humanize(msg: str) -> str:
    import re

    return re.sub(r"\b(corner|edge) ([URFDLB]{2,3})\b", lambda m: f"{piece_words(m.group(2))} {m.group(1)}", msg)


def _color_name(c: str) -> str:
    return COLOR_NAMES.get(c, repr(c))


def _parity(perm: list[int]) -> int:
    seen = [False] * len(perm)
    parity = 0
    for i in range(len(perm)):
        if seen[i]:
            continue
        j, length = i, 0
        while not seen[j]:
            seen[j] = True
            j = perm[j]
            length += 1
        parity ^= (length - 1) & 1
    return parity


def validate(facelets: str) -> ValidationResult:
    from .model import CORNER_FACELETS, EDGE_FACELETS, CORNER_NAMES, EDGE_NAMES

    errors: list[str] = []
    bad: list[int] = []
    if len(facelets) != 54:
        return ValidationResult(False, [f"Expected 54 stickers, got {len(facelets)}."])

    if "?" in facelets or "." in facelets:
        missing = [i for i, c in enumerate(facelets) if c in "?."]
        return ValidationResult(False, [f"{len(missing)} sticker(s) still have no colour."], missing)

    centers = [facelets[CENTERS[f]] for f in FACES]
    if len(set(centers)) != 6:
        dup = [c for c, n in Counter(centers).items() if n > 1]
        return ValidationResult(
            False,
            [f"Every centre must be a different colour; {', '.join(_color_name(c) for c in dup)} appears on more than one centre."],
            [CENTERS[f] for f in FACES if facelets[CENTERS[f]] in dup],
        )

    counts = Counter(facelets)
    for c, n in sorted(counts.items()):
        if c not in centers:
            errors.append(f"{_color_name(c)} is not the colour of any centre.")
            bad += [i for i, x in enumerate(facelets) if x == c]
        elif n != 9:
            errors.append(f"There are {n} {_color_name(c)} stickers; there must be exactly 9.")
    if errors:
        return ValidationResult(False, errors, bad)

    rel = Cube(facelets).relative()

    # Opposite-colour sanity: a piece can never show two opposite faces.
    try:
        cp, co, ep, eo = cubies(rel)
    except ValueError as exc:
        msg = str(exc)
        # highlight the piece named in the message
        for name, fl in list(zip(CORNER_NAMES, CORNER_FACELETS)) + list(zip(EDGE_NAMES, EDGE_FACELETS)):
            if f" {name} " in f" {msg} ":
                bad += list(fl)
                break
        return ValidationResult(False, [f"The {_humanize(msg)}. Check those stickers."], bad)

    for name, ids in (("corner", cp), ("edge", ep)):
        dup = [p for p, n in Counter(ids).items() if n > 1]
        if dup:
            names = CORNER_NAMES if name == "corner" else EDGE_NAMES
            fls = CORNER_FACELETS if name == "corner" else EDGE_FACELETS
            errors.append(
                f"The {' and '.join(piece_words(names[d]) for d in dup)} {name} appears more than once; "
                "some stickers are wrong."
            )
            for pos, pid in enumerate(ids):
                if pid in dup:
                    bad += list(fls[pos])
    if errors:
        return ValidationResult(False, errors, bad)

    if sum(co) % 3 != 0:
        errors.append("One corner is twisted (rotated in place). This cube can't be solved without taking it apart.")
    if sum(eo) % 2 != 0:
        errors.append("One edge is flipped. This cube can't be solved without taking it apart.")
    if _parity(cp) != _parity(ep):
        errors.append("Two pieces are swapped (parity error). This cube can't be solved without taking it apart.")
    if errors:
        errors.append("Most often this means one or two stickers were entered with the wrong colour.")
    return ValidationResult(not errors, errors, bad)

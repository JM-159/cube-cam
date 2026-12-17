"""The picture of each case: the cube before its algorithm, with only the stickers that matter.

A picture is a 54-letter string in URFDLB order: a face letter for a sticker that is shown in its
colour, "-" for one that is left grey.  It is drawn from the case's first-listed (preferred)
algorithm, so doing that algorithm on the pictured cube solves the case.

The other algorithms of a case often start with the top layer turned differently.  ``case_lines``
gives the turn that brings the pictured cube to where each one starts.
"""

from __future__ import annotations

from ..cube.model import CORNER_FACELETS, EDGE_FACELETS, SOLVED_RELATIVE, Cube
from ..cube.notation import fmt, invert, parse, simplify
from .library import AUFS, LL_STICKERS, SIDE_TOP, Case, Library
from .sets import INSERT, SLOT, _relabel

GREY = "-"
_PIECES = [tuple(p) for p in (*CORNER_FACELETS, *EDGE_FACELETS)]
_EDGE_STICKERS = {i for p in EDGE_FACELETS for i in p}
_U_TURNS = {"U", "U'", "U2", "U2'"}


def _mask(name: str, rel: str) -> str:
    """Grey out what a case of set ``name`` doesn't depend on."""
    out = list(rel)
    for piece in _PIECES:
        if not any(rel[i] == "U" for i in piece):
            continue  # a first-two-layers piece
        for i in piece:
            if name in SLOT:  # only the pair matters, not the last layer
                out[i] = GREY
            elif rel[i] == "U":
                continue
            elif name == "OLL" or name in INSERT:  # only which way the top colour faces
                out[i] = GREY
            elif name in ("COLL", "OLLCP") and i in _EDGE_STICKERS:  # corners placed, edges not
                out[i] = GREY
    return "".join(out)


def _before(alg: list[str], turn: str = "") -> str:
    """The cube that ``turn`` then ``alg`` solves."""
    return Cube(SOLVED_RELATIVE).move(invert(alg) + invert(parse(turn))).relative()


def _last_layer_turns(name: str, picture: str) -> list[str]:
    """The same picture for every way the top layer may be left at the end.  Only the last-layer
    sets need this: elsewhere the side colours shown are the first two layers', which are fixed."""
    if name in SLOT or name in INSERT or name == "OLL":
        return [picture]
    top = set(LL_STICKERS)
    out = []
    for shift in range(4):
        turned = _relabel(picture, shift)
        out.append("".join(turned[i] if i in top else ch for i, ch in enumerate(picture)))
    return out


def _moved(picture: str) -> int:
    return sum(picture[i] != SOLVED_RELATIVE[i] for i in SIDE_TOP)


def case_picture(case: Case) -> str:
    pics = _last_layer_turns(case.set, _mask(case.set, _before(case.alg)))
    # PLL is read from which pieces move: use the view where the fewest do
    return min(pics, key=_moved) if case.set == "PLL" else pics[0]


def case_lines(case: Case, picture: str) -> list[dict]:
    """Each algorithm as shown next to the picture: {"turn": U turn to do first or "", "moves"}."""
    same = set(_last_layer_turns(case.set, picture))
    out = []
    for alg in case.algs:
        turn = next((t for t in AUFS if _mask(case.set, _before(alg, t)) in same), "")
        rest = alg
        if turn and alg[0] in _U_TURNS:  # "(U') U R ..." is just "R ..."
            turn, rest = fmt(simplify([turn, alg[0]])), alg[1:]
        out.append({"turn": turn, "moves": fmt(rest)})
    return out


def pictures(lib: Library) -> dict[str, list[dict]]:
    """Picture and lines of every case, worked out once per library."""
    if not lib.pictures:
        for name, cases in lib.cases.items():
            rows = []
            for c in cases:
                pic = case_picture(c)
                rows.append({"picture": pic, "lines": case_lines(c, pic)})
            lib.pictures[name] = rows
    return lib.pictures

"""What each algorithm set solves, as a function of the cube state its algorithm starts from.

``classify(set, rel)`` gives the case of a state (a key that is the same for every state the
set treats as one case, i.e. up to turning the U layer before and after), or None when the
state isn't a case of that set.  ``generate.py`` uses it to sort found algorithms into cases and
``check.py`` uses it to check that every algorithm does what its case says.

Last-slot sets (WV, SV, VLS) start with the last F2L pair out of its slot: their state is
"solved F2L with the pair taken out by the inverse of the insert".  For those, ``classify``
takes the state *after* the insert (``after_insert``).
"""

from __future__ import annotations

from ..cube.model import CORNER_FACELETS, EDGE_FACELETS, SOLVED_RELATIVE, Cube
from ..cube.notation import invert, parse
from .library import (
    AUFS,
    CROSS_STICKERS,
    LL_STICKERS,
    SLOT_ORDER,
    f2l_solved,
    oll_key,
    pair_key,
    slot_solved,
    slot_stickers,
)

# set code -> (title, what it does, number of cases)
INFO = {
    "F2L": ("F2L", "Insert a corner and edge pair into the front-right slot. Left slots use the mirror automatically.", 41),
    "AF2L": ("Advanced F2L", "Insert a pair straight into the back-right slot without rotating. The back-left slot uses the mirror.", 41),
    "OLL": ("OLL", "Make the whole top layer one colour.", 57),
    "PLL": ("PLL", "Move the last-layer pieces to their places.", 21),
    "COLL": ("COLL", "With the top edges oriented: orient and place the corners, keeping the edges oriented. Leaves an edge-only PLL.", 42),
    "WV": ("Winter Variation", "Last pair connected in the top layer, one R U' R' from solved, top edges oriented: insert it and orient the corners. Leaves PLL.", 27),
    "SV": ("Summer Variation", "Last pair split, one R U R' from solved, top edges oriented: insert it and orient the corners. Leaves PLL.", 27),
    "VLS": ("VLS", "Valk last slot: like Winter Variation, but for every top-edge orientation: insert the connected pair and orient the whole last layer. Leaves PLL.", 216),
    "OLLCP": ("OLLCP", "Orient the last layer and place its corners in one go. Leaves an edge-only PLL.", 329),
    "ZBLL": ("ZBLL", "With the top edges oriented: solve the whole last layer in one algorithm.", 472),
}
ORDER = ["F2L", "AF2L", "OLL", "PLL", "COLL", "WV", "SV", "VLS", "OLLCP", "ZBLL"]
INSERT = {"WV": "R U' R'", "VLS": "R U' R'", "SV": "R U R'"}
SLOT = {"F2L": "FR", "AF2L": "BR"}

_SIDES = "FLBR"  # a U turn moves F -> L -> B -> R
_LL_CORNERS = [i for c in range(4) for i in CORNER_FACELETS[c]]
_LL_EDGES = [i for e in range(4) for i in EDGE_FACELETS[e]]
_CORNER_SET = set(_LL_CORNERS)


def _relabel(key: str, shift: int) -> str:
    m = {f: _SIDES[(_SIDES.index(f) + shift) % 4] for f in _SIDES}
    return "".join(m.get(ch, ch) for ch in key)


def _turns(rel: str):
    c = Cube(rel)
    for a in AUFS:
        yield c.move(a).relative() if a else rel


def _canon(rel: str, mask) -> str:
    """Smallest key over turning U before (rotating the state) and after (relabelling)."""
    best = None
    for r in _turns(rel):
        k = "".join(mask(i, r[i]) for i in LL_STICKERS)
        for sh in range(4):
            kk = _relabel(k, sh)
            if best is None or kk < best:
                best = kk
    return best


def _full(i, ch):
    return ch


def _corners_only(i, ch):
    return ch if i in _CORNER_SET or ch == "U" else "-"


def _orientation_and_corners(i, ch):
    return ch if i in _CORNER_SET or ch == "U" else "-"


def corner_twists(rel: str) -> tuple[int, ...]:
    """Twist of each top corner (URF, UFL, ULB, UBR): 0 = top colour on top, 1 = clockwise, 2 = anticlockwise."""
    return tuple(next(k for k in range(3) if rel[CORNER_FACELETS[c][k]] == "U") for c in range(4))


def edge_flips(rel: str) -> tuple[int, ...]:
    """Flip of each top edge (UR, UF, UL, UB): 1 = top colour not on top."""
    return tuple(0 if rel[EDGE_FACELETS[e][0]] == "U" else 1 for e in range(4))


def edges_oriented(rel: str) -> bool:
    return not any(edge_flips(rel))


def corners_oriented(rel: str) -> bool:
    return not any(corner_twists(rel))


_SOLVED_CORNERS = _canon(SOLVED_RELATIVE, _corners_only)
_SOLVED_FULL = _canon(SOLVED_RELATIVE, _full)


def classify(name: str, rel: str):
    """The case ``rel`` is in for set ``name`` (see the module docstring), or None."""
    if name in SLOT:
        slot = SLOT[name]
        others = [s for s in SLOT_ORDER if s != slot]
        if not all(rel[i] == SOLVED_RELATIVE[i] for i in CROSS_STICKERS) or not all(slot_solved(rel, s) for s in others):
            return None
        if slot_solved(rel, slot):
            return None
        return min(pair_key(r, slot) for r in _turns(rel))
    if not f2l_solved(rel):
        return None
    eo, co = edges_oriented(rel), corners_oriented(rel)
    if name == "OLL":
        return None if eo and co else min(oll_key(r) for r in _turns(rel))
    if name == "PLL":
        return k if eo and co and (k := _canon(rel, _full)) != _SOLVED_FULL else None
    if name == "ZBLL":
        return _canon(rel, _full) if eo and not co else None
    if name == "COLL":
        if not eo:
            return None
        k = _canon(rel, _corners_only)
        return None if k == _SOLVED_CORNERS else k
    if name == "OLLCP":
        return None if eo and co else _canon(rel, _orientation_and_corners)
    if name in ("WV", "SV"):  # rel = after the insert
        return corner_twists(rel) if eo else None
    if name == "VLS":
        return (corner_twists(rel), edge_flips(rel))
    raise KeyError(name)


def start_state(name: str, alg) -> str:
    """The state an algorithm of set ``name`` is for: the inverse applied to solved, then (for
    last-slot sets) the insert, which is what ``classify`` takes."""
    moves = parse(alg) if isinstance(alg, str) else list(alg)
    rel = Cube(SOLVED_RELATIVE).move(invert(moves)).relative()
    if name in INSERT:
        rel = Cube(rel).move(INSERT[name]).relative()
    return rel


def keep_stickers(name: str) -> list[int]:
    """Stickers every algorithm of the set leaves where they were (for the search)."""
    if name in SLOT:
        out = list(CROSS_STICKERS)
        for s in SLOT_ORDER:
            if s != SLOT[name]:
                out += slot_stickers(s)
        return sorted(set(out))
    from .library import F2L_STICKERS

    return list(F2L_STICKERS)

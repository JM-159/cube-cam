"""CFOP algorithm library.

Algorithms live in ``data/{f2l,oll,pll}.json`` (user-editable).  Recognition is generated
automatically: for every algorithm A we apply A^-1 (plus AUF variants) to a solved cube and
record what the relevant pieces look like.  That pattern -> (case, AUF, algorithm).  So any
correct algorithm the user adds is recognised without hand-written case patterns.

All patterns are computed on ``Cube.relative()`` (stickers labelled by centre), so they work in
any cube orientation and with any colour scheme.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..cube.model import (
    CORNER_FACELETS,
    EDGE_FACELETS,
    SOLVED_RELATIVE,
    Cube,
    seq_perm,
)
from ..cube.notation import count_moves, invert, mirror_lr, parse

DATA_DIR = Path(__file__).parent / "data"

AUFS = ["", "U", "U2", "U'"]

# --- sticker groups -----------------------------------------------------------------------
U_FACE = list(range(0, 9))
SIDE_TOP = [9, 10, 11, 18, 19, 20, 36, 37, 38, 45, 46, 47]  # R, F, L, B top rows
LL_STICKERS = U_FACE + SIDE_TOP
F2L_STICKERS = [i for i in range(54) if i not in LL_STICKERS]
CROSS_STICKERS = [28, 30, 32, 34, 31, 25, 16, 52, 43, 22, 13, 49, 40]  # D edges + their side partners + centres

# slot name -> (corner position index, edge position index, letter used to locate the edge)
SLOTS = {"FR": (4, 8, "F"), "FL": (5, 9, "F"), "BL": (6, 10, "B"), "BR": (7, 11, "B")}
SLOT_ORDER = ["FR", "FL", "BL", "BR"]


def slot_stickers(slot: str) -> list[int]:
    c, e, _ = SLOTS[slot]
    return list(CORNER_FACELETS[c]) + list(EDGE_FACELETS[e])


def is_solved_at(rel: str, idx) -> bool:
    return all(rel[i] == SOLVED_RELATIVE[i] for i in idx)


def cross_solved(rel: str) -> bool:
    return is_solved_at(rel, CROSS_STICKERS)


def slot_solved(rel: str, slot: str) -> bool:
    return is_solved_at(rel, slot_stickers(slot))


def f2l_solved(rel: str) -> bool:
    return is_solved_at(rel, F2L_STICKERS)


def ll_oriented(rel: str) -> bool:
    return all(rel[i] == "U" for i in U_FACE)


# --- pattern keys -------------------------------------------------------------------------


def pair_key(rel: str, slot: str):
    """Where the corner + edge that belong in ``slot`` currently are (facelet indices)."""
    c, e, edge_letter = SLOTS[slot]
    corner_set = {SOLVED_RELATIVE[k] for k in CORNER_FACELETS[c]}
    edge_set = {SOLVED_RELATIVE[k] for k in EDGE_FACELETS[e]}
    fc = fe = None
    for fl in CORNER_FACELETS:
        if {rel[k] for k in fl} == corner_set:
            fc = next(k for k in fl if rel[k] == "D")
            break
    for fl in EDGE_FACELETS:
        if {rel[k] for k in fl} == edge_set:
            fe = next(k for k in fl if rel[k] == edge_letter)
            break
    return (fc, fe)


def oll_key(rel: str):
    return tuple(i for i in LL_STICKERS if rel[i] == "U")


def pll_key(rel: str):
    return "".join(rel[i] for i in SIDE_TOP)


# --- data model ---------------------------------------------------------------------------


@dataclass
class Case:
    set: str
    id: str
    name: str
    group: str
    algs: list[list[str]]
    preferred: int = 0
    slot: str = "FR"  # F2L only: slot the algorithm is written for
    source: str = "standard"

    @property
    def alg(self) -> list[str]:
        return self.algs[self.preferred]


@dataclass
class Entry:
    case: Case
    alg: list[str]  # the algorithm (without AUF)
    pre: str  # AUF before
    post: str = ""  # AUF after (PLL only)
    home: str = "FR"  # F2L: slot the pattern refers to
    mirrored: bool = False

    @property
    def moves(self) -> list[str]:
        out = parse(self.pre) + self.alg + parse(self.post)
        return out

    @property
    def cost(self) -> int:
        return count_moves(self.alg) + (1 if self.pre else 0) + (1 if self.post else 0)


@dataclass
class Library:
    cases: dict[str, list[Case]]
    f2l: dict[str, dict] = field(default_factory=dict)  # home slot -> key -> Entry
    oll: dict = field(default_factory=dict)
    pll: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    checks: dict[str, list[str]] = field(default_factory=dict)  # extra sets: set -> problems
    pictures: dict[str, list[dict]] = field(default_factory=dict)  # filled by pictures.py


def regrip(alg: list[str]) -> list[str]:
    """An algorithm that leaves the cube held differently (Aa-perm starts with x, V-perm has a
    y inside) gets the rotation back to the starting hold added at the end, so the AUF after it
    and the next step turn the right faces.  Rotations don't count as moves."""
    from ..cube.model import SOLVED_COLORS
    from ..cube.rotations import rotation_for_centers

    c = Cube(SOLVED_COLORS).move(alg).s
    centres = "".join(c[i] for i in (4, 13, 22, 31, 40, 49))
    rot = rotation_for_centers(centres)
    return alg + invert(parse(rot)) if rot else alg


def _load_set(name: str, path: Path | None = None, raw: dict | None = None) -> list[Case]:
    if raw is None:
        path = path or DATA_DIR / f"{name.lower()}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for c in raw["cases"]:
        algs = [regrip(parse(a)) for a in c["algs"]]
        cases.append(
            Case(
                set=raw["set"],
                id=c["id"],
                name=c.get("name", c["id"]),
                group=c.get("group", ""),
                algs=algs,
                preferred=c.get("preferred", 0),
                slot=c.get("slot", "FR"),
                source=c.get("source", "standard"),
            )
        )
    return cases


def _better(new: Entry, old: Entry | None) -> bool:
    if old is None:
        return True
    new_pref = new.alg == new.case.alg and not new.mirrored
    old_pref = old.alg == old.case.alg and not old.mirrored
    if new_pref != old_pref:
        return new_pref
    return new.cost < old.cost


def _f2l_alg_ok(alg: list[str], slot: str) -> str | None:
    rel = Cube(SOLVED_RELATIVE).move(invert(alg)).relative()
    if not cross_solved(rel):
        return "breaks the cross"
    for other in SLOT_ORDER:
        if other != slot and not slot_solved(rel, other):
            return f"disturbs the {other} slot"
    if slot_solved(rel, slot):
        return "does not move the pair at all"
    return None


def build(sets: dict[str, list[Case]]) -> Library:
    lib = Library(cases=sets)
    solved = Cube(SOLVED_RELATIVE)

    # F2L: patterns for the alg's own slot, plus an automatic left/right mirror for FR<->FL.
    lib.f2l = {s: {} for s in SLOT_ORDER}
    for case in sets.get("F2L", []):
        for alg in case.algs:
            problem = _f2l_alg_ok(alg, case.slot)
            if problem:
                lib.problems.append(f"{case.id}: '{' '.join(alg)}' {problem}")
                continue
            variants = [(case.slot, alg, False)]
            mirror_slot = {"FR": "FL", "FL": "FR", "BR": "BL", "BL": "BR"}[case.slot]
            variants.append((mirror_slot, mirror_lr(alg), True))
            for home, a, mirrored in variants:
                inv = invert(a)
                for auf in AUFS:
                    x = solved.move(inv + invert(parse(auf))).relative()
                    key = pair_key(x, home)
                    e = Entry(case, a, auf, home=home, mirrored=mirrored)
                    if _better(e, lib.f2l[home].get(key)):
                        lib.f2l[home][key] = e

    for case in sets.get("OLL", []):
        for alg in case.algs:
            y = solved.move(invert(alg)).relative()
            if not f2l_solved(y):
                lib.problems.append(f"{case.id}: '{' '.join(alg)}' does not keep F2L solved")
                continue
            if ll_oriented(y):
                lib.problems.append(f"{case.id}: '{' '.join(alg)}' does not change orientation (not an OLL)")
                continue
            for auf in AUFS:
                x = solved.move(invert(alg) + invert(parse(auf))).relative()
                key = oll_key(x)
                e = Entry(case, alg, auf)
                if _better(e, lib.oll.get(key)):
                    lib.oll[key] = e

    for case in sets.get("PLL", []):
        for alg in case.algs:
            y = solved.move(invert(alg)).relative()
            if not f2l_solved(y) or not ll_oriented(y):
                lib.problems.append(f"{case.id}: '{' '.join(alg)}' does not keep F2L solved and LL oriented")
                continue
            for post in AUFS:
                for pre in AUFS:
                    x = solved.move(invert(parse(post)) + invert(alg) + invert(parse(pre))).relative()
                    key = pll_key(x)
                    e = Entry(case, alg, pre, post)
                    if _better(e, lib.pll.get(key)):
                        lib.pll[key] = e
    return lib


# where each set came from: "supabase", "cache" (last copy from Supabase) or "files"
SOURCES: dict[str, str] = {}

CFOP_SETS = ("F2L", "OLL", "PLL")  # the sets the solver and the analysis use
GENERATED_DIR = DATA_DIR / "generated"


def _file_for(name: str) -> Path | None:
    """The file a set comes from when Supabase doesn't have it (None when there's none)."""
    if name in CFOP_SETS:
        return DATA_DIR / f"{name.lower()}.json"
    path = GENERATED_DIR / f"{name.lower()}.json"
    return path if path.exists() else None


@lru_cache(maxsize=1)
def default_library() -> Library:
    """Sets from the Cube Cam Supabase project when it's set up (see remote.py), else the files.

    Only F2L, OLL and PLL are used to solve and analyse; the other sets (COLL, ZBLL, ...) are
    loaded to be shown and checked."""
    from . import remote
    from .sets import ORDER

    remote_sets, origin = remote.load()
    sets = {}
    for s in ORDER:
        if s in remote_sets and remote_sets[s]["cases"]:
            sets[s] = _load_set(s, raw=remote_sets[s])
            SOURCES[s] = origin
        elif (path := _file_for(s)) is not None:
            sets[s] = _load_set(s, path)
            SOURCES[s] = "files"
    lib = build(sets)
    from .check import check_extra

    lib.checks = {s: check_extra(s, cases) for s, cases in sets.items() if s not in CFOP_SETS}
    return lib


def reload() -> Library:
    default_library.cache_clear()
    return default_library()


def all_algs() -> list[tuple[Case, list[str]]]:
    """Every algorithm in the library (used to recognise algs inside a reconstruction)."""
    lib = default_library()
    out = []
    for name in CFOP_SETS:
        for c in lib.cases.get(name, []):
            for a in c.algs:
                out.append((c, a))
    return out


def alg_perm(moves) -> tuple[int, ...]:
    return seq_perm(moves)

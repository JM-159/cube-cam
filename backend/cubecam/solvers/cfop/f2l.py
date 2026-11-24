"""F2L: insert the four corner+edge pairs.

For every remaining slot we try to bring it to a "home" slot (FR, or FL using the mirrored
algorithm) with a y-rotation, recognise the case from the algorithm library and apply it.
A small depth-first search over slot order keeps the solution with the fewest moves.

When a case is missing from the library we fall back to a short search using only
slot-safe triggers, and when a piece is stuck in another unsolved slot we take it out first.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from functools import lru_cache

from ...algs.library import (
    SLOT_ORDER,
    SLOTS,
    Library,
    cross_solved,
    pair_key,
    slot_solved,
)
from ...cube.model import CORNER_FACELETS, EDGE_FACELETS, SOLVED_COLORS, Cube, seq_perm
from ...cube.notation import count_moves, mirror_lr, parse, simplify

SLOT_FACES = {"FR": ("F", "R"), "FL": ("F", "L"), "BL": ("B", "L"), "BR": ("B", "R")}
Y_ROTATIONS = ["", "y", "y2", "y'"]


@lru_cache(maxsize=None)
def rotation_to(target: str, home: str) -> str:
    """The y-rotation that moves whatever is in slot ``target`` into slot ``home``."""
    base = Cube(SOLVED_COLORS)
    c_idx, e_idx, _ = SLOTS[target]
    colours = {base.s[k] for k in CORNER_FACELETS[c_idx]}
    for rot in Y_ROTATIONS:
        moved = base.move(rot) if rot else base
        hc, _, _ = SLOTS[home]
        if {moved.s[k] for k in CORNER_FACELETS[hc]} == colours:
            return rot
    raise AssertionError("no rotation found")


def slot_colours(cube: Cube, slot: str) -> frozenset:
    cc = cube.center_colors()
    a, b = SLOT_FACES[slot]
    return frozenset((cc[a], cc[b]))


def slot_at(cube: Cube, colours: frozenset) -> str:
    for s in SLOT_ORDER:
        if slot_colours(cube, s) == colours:
            return s
    raise AssertionError("slot colours not found")


# ---------------------------------------------------------------------------------------
# Trigger search (fallback when the library has no algorithm for a case)
# ---------------------------------------------------------------------------------------
_FR_MACROS = ["U", "U'", "U2", "R U R'", "R U' R'", "R U2 R'", "F' U F", "F' U' F", "F' U2 F",
              "R' F R F'", "F R' F' R"]


@lru_cache(maxsize=None)
def _macros(home: str):
    """Triggers that only touch the U layer and the ``home`` slot (checked on the permutation)."""
    from ...algs.library import CROSS_STICKERS, slot_stickers

    fixed = list(CROSS_STICKERS)
    for s in SLOT_ORDER:
        if s != home:
            fixed += slot_stickers(s)
    # also the middle-layer centres/edges of other slots are covered by slot_stickers;
    # D-layer corners of other slots are in slot_stickers too.
    out = []
    for m in _FR_MACROS:
        mv = parse(m)
        if home == "FL":
            mv = mirror_lr(mv)
        elif home != "FR":
            raise ValueError(home)
        perm = seq_perm(mv)
        if all(perm[i] == i for i in fixed):
            out.append((mv, perm, count_moves(mv)))
    return out


_search_memo: dict = {}


def search_pair(cube: Cube, home: str = "FR", max_cost: int = 16) -> list[str] | None:
    """Dijkstra over slot-safe triggers that solves the pair for ``home``.

    The triggers never touch the cross or the other slots, so the answer depends only on where
    the two pair pieces are (``pair_key``) and is memoised on that.  Returns None when the pair
    can't be reached that way (a piece is stuck in another slot).
    """
    rel0 = cube.relative()
    key0 = pair_key(rel0, home)
    memo_key = (home, key0)
    if memo_key in _search_memo:
        r = _search_memo[memo_key]
        return list(r) if r is not None else None
    heap = [(0, 0, cube.s, [])]
    best: dict = {key0: 0}
    counter = 0
    result = None
    while heap:
        cost, _, s, path = heapq.heappop(heap)
        c = Cube(s)
        rel = c.relative()
        if slot_solved(rel, home):
            result = simplify(path)
            break
        if cost > max_cost:
            break
        for mv, perm, n in _macros(home):
            if len(mv) == 1 and path and path[-1][0] == "U":
                continue  # never two AUFs in a row
            nc = c.perm(perm)
            k = pair_key(nc.relative(), home)
            if best.get(k, 99) <= cost + n:
                continue
            best[k] = cost + n
            counter += 1
            heapq.heappush(heap, (cost + n, counter, nc.s, path + mv))
    _search_memo[memo_key] = tuple(result) if result is not None else None
    return result


# ---------------------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------------------


@dataclass
class F2LStep:
    kind: str  # "pair" | "extract"
    slot_colours: frozenset
    slot: str  # physical slot it was solved in (after rotation) e.g. "FR"
    rotation: str
    moves: list[str]  # rotation + AUF + alg, simplified
    case_id: str | None = None
    case_name: str | None = None
    source: str = "library"  # library | search | extract
    mirrored: bool = False


@dataclass
class _Best:
    cost: float = 1e9
    steps: list = field(default_factory=list)


ROTATION_COST = 1.0


_perm_cache: dict = {}


def _perm(moves: tuple[str, ...]):
    p = _perm_cache.get(moves)
    if p is None:
        p = _perm_cache[moves] = seq_perm(moves)
    return p


def _options(cube: Cube, colours: frozenset, lib: Library):
    """All ways to solve the pair with the given colours right now: (cost, step, new_cube)."""
    target = slot_at(cube, colours)
    out = []
    for home in ("FR", "FL"):
        rot = rotation_to(target, home)
        c2 = cube.move(rot) if rot else cube
        rel = c2.relative()
        key = pair_key(rel, home)
        entry = lib.f2l.get(home, {}).get(key)
        if entry is not None:
            body = entry.moves
            source, cid, cname, mirrored = "library", entry.case.id, entry.case.name, entry.mirrored
        else:
            body = search_pair(c2, home)
            if body is None:
                continue
            source, cid, cname, mirrored = "search", None, None, home == "FL"
        moves = simplify(([rot] if rot else []) + list(body))
        new = cube.perm(_perm(tuple(moves)))
        nrel = new.relative()
        # verify: pair solved, cross kept
        if not cross_solved(nrel) or not slot_solved(nrel, slot_at(new, colours)):
            continue
        cost = count_moves(moves) + (ROTATION_COST if rot else 0)
        step = F2LStep("pair", colours, home, rot, moves, cid, cname, source, mirrored)
        out.append((cost, step, new))
    return out


def _extract_options(cube: Cube, remaining: set, lib: Library):
    out = []
    for colours in sorted(remaining, key=sorted):
        target = slot_at(cube, colours)
        for home, trig in (("FR", "R U R'"), ("FL", "L' U' L")):
            rot = rotation_to(target, home)
            moves = ([rot] if rot else []) + parse(trig)
            new = cube.perm(_perm(tuple(moves)))
            cost = count_moves(moves) + (ROTATION_COST if rot else 0)
            out.append((cost, F2LStep("extract", colours, home, rot, moves, source="extract"), new))
    return out


def _remaining(cube: Cube, remaining: set) -> set:
    rel = cube.relative()
    return {c for c in remaining if not slot_solved(rel, slot_at(cube, c))}


def solve_f2l(cube: Cube, lib: Library, max_extract: int = 2, per_slot: int = 1,
              free_first_rotation: bool = False) -> tuple[list[F2LStep], Cube]:
    """Solve all four pairs. ``cube`` must have the cross solved on D.

    ``free_first_rotation``: the first pair's rotation costs nothing (the caller moves it into
    the inspection rotation)."""
    all_slots = {slot_colours(cube, s) for s in SLOT_ORDER}
    best = _Best()

    def dfs(c: Cube, remaining: set, steps: list, cost: float, extracts: int):
        if not remaining:
            if cost < best.cost:
                best.cost, best.steps = cost, list(steps)
                best.cube = c
            return
        if cost + 3 * len(remaining) >= best.cost:
            return
        opts = []
        for colours in sorted(remaining, key=sorted):  # fixed order: same scramble, same solution
            o = _options(c, colours, lib)
            if free_first_rotation and not steps:
                o = [(cst - (ROTATION_COST if st.rotation else 0), st, new) for cst, st, new in o]
            opts += sorted(o, key=lambda t: t[0])[:per_slot]
        if not opts:
            if extracts >= max_extract:
                return
            for cst, step, new in _extract_options(c, remaining, lib):
                steps.append(step)
                dfs(new, _remaining(new, remaining), steps, cost + cst, extracts + 1)
                steps.pop()
            return
        opts.sort(key=lambda t: t[0])
        for cst, step, new in opts:
            steps.append(step)
            dfs(new, _remaining(new, remaining), steps, cost + cst, extracts)
            steps.pop()

    dfs(cube, _remaining(cube, all_slots), [], 0.0, 0)
    if not best.steps and _remaining(cube, all_slots):
        raise RuntimeError("F2L search failed")
    final = getattr(best, "cube", cube)
    return best.steps, final


# public name used by the solve analysis
pair_options = _options

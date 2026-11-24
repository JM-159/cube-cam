"""CFOP solver: inspection rotation -> cross -> 4 F2L pairs -> OLL -> PLL -> AUF.

Tries several optimal crosses (and, with cross_color="best", all six cross colours) and keeps
the full solution with the fewest moves.  Rotations are not counted as moves but a rotation
between pairs costs as much as a move when choosing.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from ...algs.library import Library, cross_solved, default_library, f2l_solved
from ...cube.model import COLOR_NAMES, Cube
from ...cube.notation import count_moves, count_rotations, simplify
from ...cube.rotations import combine_rotations, conjugate, down_rotation
from .cross import solve_cross
from .f2l import F2LStep, solve_f2l
from .ll import solve_oll, solve_pll

SLOT_WORDS = {"FR": "front-right", "FL": "front-left"}


@dataclass
class Step:
    phase: str  # inspection | cross | f2l | oll | pll | auf
    title: str
    moves: list[str]
    move_count: int
    rotations: int
    explanation: str
    stickering: str
    case_id: str | None = None
    case_name: str | None = None
    source: str | None = None
    pair_colors: list[str] | None = None  # F2L: the two side colours of the slot


@dataclass
class CFOPSolution:
    cross_color: str
    steps: list[Step] = field(default_factory=list)
    total_moves: int = 0
    total_rotations: int = 0
    time_ms: int = 0

    @property
    def moves(self) -> list[str]:
        return [m for s in self.steps for m in s.moves]

    def to_dict(self):
        d = asdict(self)
        d["moves"] = self.moves
        return d


def _name(c: str) -> str:
    return COLOR_NAMES.get(c, c)


def _step(phase, title, moves, explanation, stickering, **kw) -> Step:
    return Step(phase, title, moves, count_moves(moves), count_rotations(moves), explanation, stickering, **kw)


def _candidate(cube: Cube, color: str, lib: Library, n_cross: int):
    """Best full solution with the cross on ``color``."""
    rot0 = down_rotation(cube, color)
    c0 = cube.move(rot0) if rot0 else cube
    best = None
    for cross in solve_cross(c0, limit=n_cross):
        c1 = c0.move(cross) if cross else c0
        assert cross_solved(c1.relative())
        steps, c2 = solve_f2l(c1, lib, free_first_rotation=True)
        assert f2l_solved(c2.relative())
        oll, oll_moves, c3 = solve_oll(c2, lib)
        pll, pll_moves, auf, c4 = solve_pll(c3, lib)
        assert c4.is_solved()
        moves = count_moves(cross) + sum(count_moves(s.moves) for s in steps) + count_moves(oll_moves) \
            + count_moves(pll_moves) + count_moves(auf)
        rots = sum(count_rotations(s.moves) for s in steps[1:]) + count_rotations(oll_moves) + count_rotations(pll_moves)
        cost = moves + rots
        if best is None or cost < best[0]:
            best = (cost, rot0, cross, steps, oll, oll_moves, pll, pll_moves, auf)
    return best


def solve_cfop(cube: Cube, cross_color: str | None = None, lib: Library | None = None,
               n_cross: int | None = None) -> CFOPSolution:
    """``cross_color``: a colour letter, None (white if present, else the D centre) or "best"."""
    t0 = time.perf_counter()
    lib = lib or default_library()
    centers = set(cube.center_colors().values())
    if cross_color == "best":
        colors = sorted(centers)
        n = n_cross or 2
    else:
        if cross_color is None:
            cross_color = "W" if "W" in centers else cube.center_colors()["D"]
        colors = [cross_color]
        n = n_cross or 6
    best, best_color = None, None
    for col in colors:
        cand = _candidate(cube, col, lib, n)
        if cand and (best is None or cand[0] < best[0]):
            best, best_color = cand, col
    _, rot0, cross, f2l_steps, oll, oll_moves, pll, pll_moves, auf = best

    # Move the first pair's rotation into inspection (inspection rotations are free).
    first_rot = f2l_steps[0].rotation if f2l_steps else ""
    inspection = rot0
    if first_rot:
        inspection = combine_rotations(rot0, first_rot)
        cross = conjugate(cross, first_rot)
        f2l_steps[0].moves = [m for m in f2l_steps[0].moves if m not in (first_rot,)]
        f2l_steps[0].moves = simplify(f2l_steps[0].moves)
        f2l_steps[0].rotation = ""

    sol = CFOPSolution(cross_color=best_color)
    held = cube.move(inspection) if inspection else cube
    cc = held.center_colors()
    d, f = _name(cc["D"]), _name(cc["F"])
    if inspection:
        sol.steps.append(_step("inspection", "Inspection", inspection.split(),
                               f"Hold the cube with {d} on the bottom and {f} in front.", "full"))
    sol.steps.append(_step(
        "cross", "Cross", list(cross),
        f"Solve the {d} cross on the bottom: {len(cross)} moves." if cross else f"The {d} cross is already solved.",
        "Cross"))

    state = held.move(cross) if cross else held
    pair_no = 0
    for st in f2l_steps:
        st: F2LStep
        cc = state.center_colors()
        a, b = sorted(_name(c) for c in st.slot_colours)
        if st.kind == "extract":
            text = f"Take the {a}-{b} pieces out of their slot so they can be paired."
            title = "F2L: free a piece"
        else:
            pair_no += 1
            title = f"F2L pair {pair_no}"
            where = SLOT_WORDS.get(st.slot, st.slot)
            text = f"Pair the {_name(cc['D'])}-{a}-{b} corner with the {a}-{b} edge and insert it"
            text += f" into the {where} slot"
            if st.rotation:
                text += f" (rotate {st.rotation} first)"
            text += "."
            if st.case_id:
                text += f" Case {st.case_id}" + (" (left-hand mirror)." if st.mirrored else ".")
            elif st.source == "search":
                text += " (Found by search: this case is not in your algorithm list yet.)"
        sol.steps.append(_step("f2l", title, st.moves, text, "F2L",
                               case_id=st.case_id, case_name=st.case_name, source=st.source,
                               pair_colors=sorted(st.slot_colours)))
        state = state.move(st.moves)

    top = _name(state.center_colors()["U"])
    if oll is None:
        sol.steps.append(_step("oll", "OLL skip", [], f"The top is already all {top}: OLL skip!", "OLL"))
    else:
        sol.steps.append(_step("oll", oll.case.id, oll_moves,
                               f"{oll.case.id} ({oll.case.name}): make the whole top {top}.", "OLL",
                               case_id=oll.case.id, case_name=oll.case.name))
    state = state.move(oll_moves) if oll_moves else state
    if pll is None and not pll_moves:
        if auf:
            sol.steps.append(_step("pll", "PLL skip", [], "The last layer is already permuted: PLL skip!", "PLL"))
    else:
        sol.steps.append(_step("pll", pll.case.name, pll_moves,
                               f"{pll.case.name}: move the last-layer pieces to their places.", "PLL",
                               case_id=pll.case.id, case_name=pll.case.name))
    if auf:
        sol.steps.append(_step("auf", "AUF", auf, f"Turn the top layer {auf[0]} to finish.", "full"))

    sol.total_moves = sum(s.move_count for s in sol.steps if s.phase != "inspection")
    sol.total_rotations = sum(s.rotations for s in sol.steps if s.phase != "inspection")
    final = cube.move(sol.moves) if sol.moves else cube
    assert final.is_solved(), "internal error: CFOP solution does not solve the cube"
    sol.time_ms = int((time.perf_counter() - t0) * 1000)
    return sol

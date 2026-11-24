"""Split a reconstruction into CFOP phases by looking at the cube after every move.

Milestones are found from the cube state, not from comments, so any solve can be read:
cross (or X-cross when a pair goes in with it), each F2L pair (multislot when two finish on the
same move), OLL, PLL and the final AUF.  2-look OLL/PLL is spotted when the last layer passes
through the half-way state (top cross, or corners solved) inside the phase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..algs.library import (
    SLOT_ORDER,
    cross_solved,
    f2l_solved,
    ll_oriented,
    slot_solved,
)
from ..cube.model import CORNER_FACELETS, EDGE_FACELETS, SOLVED_RELATIVE, Cube
from ..cube.rotations import down_rotation
from ..solvers.cfop.f2l import SLOT_FACES

U_EDGES = (1, 3, 5, 7)
U_CORNERS = (0, 2, 6, 8)


@dataclass
class Status:
    """What is solved for one cross colour at one moment."""

    cross: bool
    slots: frozenset  # colour pairs of solved slots
    f2l: bool
    edges_oriented: bool
    corners_oriented: bool
    oriented: bool
    corners_permuted: bool  # LL corners in place up to AUF
    edges_permuted: bool
    solved_upto_auf: bool
    solved: bool


def _ll_perm(cube: Cube, which) -> bool:
    for auf in ("", "U", "U2", "U'"):
        rel = (cube.move(auf) if auf else cube).relative()
        if all(rel[k] == SOLVED_RELATIVE[k] for p in which for k in p):
            return True
    return False


def status(cube: Cube, color: str) -> Status:
    rot = down_rotation(cube, color)
    c = cube.move(rot) if rot else cube
    rel = c.relative()
    cc = c.center_colors()
    slots = frozenset(frozenset((cc[a], cc[b])) for s, (a, b) in SLOT_FACES.items() if slot_solved(rel, s))
    cross = cross_solved(rel)
    f2l = f2l_solved(rel)
    eo = all(rel[i] == "U" for i in U_EDGES)
    co = all(rel[i] == "U" for i in U_CORNERS)
    oriented = f2l and ll_oriented(rel)
    cp = f2l and _ll_perm(c, CORNER_FACELETS[:4])
    ep = f2l and _ll_perm(c, EDGE_FACELETS[:4])
    upto = False
    if oriented:
        upto = any((c.move(a) if a else c).is_solved() for a in ("", "U", "U2", "U'"))
    return Status(cross, slots, f2l, eo, co, oriented, cp, ep, upto, cube.is_solved())


@dataclass
class Segment:
    key: str  # inspection | cross | f2l | oll | pll | auf | rest
    title: str
    start: int  # index of the state before the first move of the segment
    end: int  # index of the state after its last move
    slots: list = field(default_factory=list)  # colour pairs finished in this segment
    skip: bool = False
    two_look: bool = False
    notes: list = field(default_factory=list)


@dataclass
class Phases:
    cross_color: str
    segments: list[Segment]
    states: list[Cube]
    statuses: list[Status]
    solved: bool
    reached: dict  # milestone -> state index


def _first(statuses, pred, start=0):
    for i in range(start, len(statuses)):
        if pred(statuses[i]):
            return i
    return None


def _run_start(statuses, pred, at):
    """Start of the unbroken run of ``pred`` that contains index ``at``."""
    i = at
    while i > 0 and pred(statuses[i - 1]):
        i -= 1
    return i


def split(scrambled: Cube, moves: list[str], color: str | None = None) -> Phases:
    states = [scrambled]
    for m in moves:
        states.append(states[-1].move([m]))
    colors = sorted(set(scrambled.center_colors().values()))

    def progress(col):
        st = [status(s, col) for s in states]
        f2l = _first(st, lambda x: x.f2l, 1)
        cross = _first(st, lambda x: x.cross, 1)
        most = max(len(x.slots) for x in st)
        # earlier F2L wins; then earlier cross; then more slots
        key = (f2l if f2l is not None else 10**6, -most if f2l is None else 0, cross if cross is not None else 10**6)
        return key, st

    if color is None:
        best = None
        for col in colors:
            key, st = progress(col)
            if best is None or key < best[0]:
                best = (key, col, st)
        _, color, statuses = best
    else:
        _, statuses = progress(color)

    n = len(moves)
    reached: dict = {}
    segs: list[Segment] = []

    # inspection: leading rotations
    k = 0
    while k < n and moves[k][0] in "xyz":
        k += 1
    if k:
        segs.append(Segment("inspection", "Inspection", 0, k))

    # "Clean" moments: the cross is intact.  Every turn that lifts a pair out of its slot also
    # lifts a cross edge, so at clean moments half-done triggers never show up as progress.
    clean = [i for i in range(k, n + 1) if statuses[i].cross]
    f2l_done = _first(statuses, lambda x: x.f2l, k)
    cross_done = clean[0] if clean else None
    if f2l_done is None:
        # unfinished F2L: report what was reached, the rest is one segment
        pos = k
        if cross_done is not None:
            segs.append(Segment("cross", "Cross", pos, cross_done))
            reached["cross"] = cross_done
            pos = cross_done
        if pos < n:
            segs.append(Segment("rest", "Unsolved", pos, n))
        return Phases(color, segs, states, statuses, states[-1].is_solved(), reached)

    final_slots = statuses[f2l_done].slots
    clean_f2l = [i for i in clean if i <= f2l_done]
    slot_done = {}
    for pair in final_slots:
        done = clean_f2l[0]
        for i in clean_f2l:
            if pair not in statuses[i].slots:
                done = None
            elif done is None:
                done = i
        slot_done[pair] = done
    with_cross = [p for p, i in slot_done.items() if i <= cross_done]
    cross_end = cross_done
    title = {0: "Cross", 1: "X-Cross", 2: "XX-Cross", 3: "XXX-Cross", 4: "XXXX-Cross"}[len(with_cross)]
    segs.append(Segment("cross", title, k, cross_end, slots=sorted(with_cross, key=sorted)))
    reached["cross"] = cross_end

    pos = cross_end
    pair_no = len(with_cross)
    for idx in sorted({i for p, i in slot_done.items() if p not in with_cross}):
        pairs = [p for p, i in slot_done.items() if i == idx and p not in with_cross]
        nums = list(range(pair_no + 1, pair_no + len(pairs) + 1))
        pair_no += len(pairs)
        if len(pairs) == 1:
            t = f"F2L pair {nums[0]}"
        else:
            t = f"F2L pairs {' & '.join(map(str, nums))} (multislot)"
        segs.append(Segment("f2l", t, pos, idx, slots=sorted(pairs, key=sorted)))
        pos = idx
    reached["f2l"] = f2l_done

    oll_done = _first(statuses, lambda x: x.oriented, f2l_done)
    if oll_done is None:
        segs.append(Segment("rest", "Unsolved", pos, n))
        return Phases(color, segs, states, statuses, states[-1].is_solved(), reached)
    oll = Segment("oll", "OLL", pos, oll_done, skip=oll_done == pos)
    if oll.skip:
        oll.title = "OLL skip"
    else:
        start = statuses[pos]
        for i in range(pos + 1, oll_done):
            s = statuses[i]
            if s.f2l and ((s.edges_oriented and not start.edges_oriented) or (s.corners_oriented and not start.corners_oriented)) and not s.oriented:
                oll.two_look = True
                oll.title = "OLL (2-look)"
                break
    segs.append(oll)
    reached["oll"] = oll_done
    pos = oll_done

    pll_done = _first(statuses, lambda x: x.solved_upto_auf, oll_done)
    if pll_done is None:
        segs.append(Segment("rest", "Unsolved", pos, n))
        return Phases(color, segs, states, statuses, states[-1].is_solved(), reached)
    pll = Segment("pll", "PLL", pos, pll_done, skip=pll_done == pos)
    if pll.skip:
        pll.title = "PLL skip"
    else:
        start = statuses[pos]
        for i in range(pos + 1, pll_done):
            s = statuses[i]
            if s.oriented and ((s.corners_permuted and not start.corners_permuted) or (s.edges_permuted and not start.edges_permuted)) and not s.solved_upto_auf:
                pll.two_look = True
                pll.title = "PLL (2-look)"
                break
    segs.append(pll)
    reached["pll"] = pll_done
    pos = pll_done
    if pos < n:
        segs.append(Segment("auf", "AUF", pos, n))
    return Phases(color, segs, states, statuses, states[-1].is_solved(), reached)

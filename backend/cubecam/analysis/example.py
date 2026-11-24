"""A made-up example solve for trying the analysis.

It imitates an intermediate CFOP solver: the cross is built one edge at a time, F2L uses only
basic triggers, the last layer is 2-look OLL + 2-look PLL, and the timings (with pauses before
pairs and while recognising) are invented.  It is labelled as an example everywhere it appears.
"""

from __future__ import annotations

import random
from functools import lru_cache

from ..algs.library import SLOT_ORDER, _load_set, build, cross_solved, f2l_solved
from ..cube.model import CORNER_FACELETS, EDGE_FACELETS, SOLVED_COLORS, Cube
from ..cube.notation import fmt, parse, simplify
from ..cube.rotations import FACE_MOVES
from ..solvers.cfop.cross import CROSS_EDGES, EDGE_STICKERS, POS, move_table
from ..solvers.cfop.f2l import solve_f2l
from .phases import _ll_perm

AUFS = ["", "U", "U2", "U'"]
EO_ALGS = ["F R U R' U' F'", "f R U R' U' f'"]
CO_ALGS = ["R U R' U R U2 R'", "R U2 R' U' R U' R'", "R U2 R2 U' R2 U' R2 U2 R", "R U2 R' U' R U R' U' R U' R'",
           "R2 D' R U2 R' D R U2 R", "r U R' U' r' F R F'", "F' r U R' U' r' F R"]
CP_ALGS = ["R U R' U' R' F R2 U' R' U' R U R' F'", "F R U' R' U' R U R' F' R U R' U' R' F R F'"]
EP_ALGS = ["M2 U M U2 M' U M2", "M2 U' M U2 M' U' M2", "M2 U M2 U2 M2 U M2", "M' U M2 U M2 U M' U2 M2"]


def _edge_by_edge_cross(cube: Cube) -> list[str]:
    """Beginner-style cross: place the four edges one after another, each by the shortest way."""
    T = move_table()
    rel = cube.relative()
    pos = []
    for want in CROSS_EDGES:
        for fl in EDGE_FACELETS:
            if {rel[fl[0]], rel[fl[1]]} == set(want):
                pos.append(POS[fl[0] if rel[fl[0]] == "D" else fl[1]])
    target = [POS[k] for k in (28, 32, 34, 30)]
    out: list[str] = []
    for k in range(1, 5):
        start = tuple(pos)
        if all(start[i] == target[i] for i in range(k)):
            continue
        frontier, seen, found = [(start, [])], {start}, None
        while frontier and found is None:
            nxt = []
            for st, path in frontier:
                for mi, m in enumerate(FACE_MOVES):
                    if path and path[-1][0] == m[0]:
                        continue
                    ns = tuple(int(T[mi, p]) for p in st)
                    if ns in seen:
                        continue
                    seen.add(ns)
                    if all(ns[i] == target[i] for i in range(k)):
                        found = (ns, path + [m])
                        break
                    nxt.append((ns, path + [m]))
                if found:
                    break
            frontier = nxt
        pos = list(found[0])
        out += found[1]
    return out


def _try(cube: Cube, algs, goal):
    best = None
    for a in algs:
        for auf in AUFS:
            mv = simplify(parse(auf) + parse(a))
            c = cube.move(mv)
            if goal(c) and (best is None or len(mv) < len(best[0])):
                best = (mv, c)
    return best


def _eo(c: Cube):
    rel = c.relative()
    return f2l_solved(rel) and all(rel[i] == "U" for i in (1, 3, 5, 7))


def _oriented(c: Cube):
    rel = c.relative()
    return f2l_solved(rel) and all(rel[i] == "U" for i in range(9))


def _cp(c: Cube):
    return _oriented(c) and _ll_perm(c, CORNER_FACELETS[:4])


def _solved_upto_auf(c: Cube):
    return any((c.move(a) if a else c).is_solved() for a in AUFS)


@lru_cache(maxsize=1)
def example() -> dict:
    rng = random.Random(20261124)
    while True:
        scramble = []
        while len(scramble) < 20:
            m = rng.choice(FACE_MOVES)
            if scramble and scramble[-1][0] == m[0]:
                continue
            scramble.append(m)
        cube = Cube(SOLVED_COLORS).move(scramble)
        held = cube.move("x2")
        cross = _edge_by_edge_cross(held)
        c = held.move(cross)
        assert cross_solved(c.relative())
        lib = build({"F2L": [], "OLL": _load_set("OLL"), "PLL": _load_set("PLL")})
        f2l_steps, c = solve_f2l(c, lib)
        eo = _try(c, EO_ALGS, _eo)
        if eo is None:  # dot: line alg first, then try again
            first = _try(c, EO_ALGS[:1], lambda x: f2l_solved(x.relative()))
            eo2 = _try(first[1], EO_ALGS, _eo)
            eo = (first[0] + eo2[0], eo2[1])
        co = _try(eo[1], CO_ALGS, _oriented) if not _oriented(eo[1]) else ([], eo[1])
        cp = _try(co[1], CP_ALGS, _cp) if not _cp(co[1]) else ([], co[1])
        ep = _try(cp[1], EP_ALGS, _solved_upto_auf) if not _solved_upto_auf(cp[1]) else ([], cp[1])
        auf = next(a for a in AUFS if (ep[1].move(a) if a else ep[1]).is_solved())
        # we want a solve with every phase present, so the example shows something everywhere
        if eo[0] and co[0] and cp[0] and ep[0] and len(f2l_steps) >= 4:
            break

    # ---- timings (invented): turning speed and pauses per phase
    lines: list[tuple[list[str], str, float, float]] = []  # moves, comment, pause before, seconds per move
    lines.append((["x2"], "inspection", 0.0, 0.0))
    lines.append((cross, "cross", 0.35, 0.21))
    f2l_pauses = [0.55, 1.15, 0.6, 1.4, 0.7, 0.6]
    for i, st in enumerate(f2l_steps):
        label = "F2L: free a piece" if st.kind == "extract" else "F2L pair"
        lines.append((st.moves, label, f2l_pauses[i % len(f2l_pauses)], 0.25))
    lines.append((eo[0], "OLL edges", 0.9, 0.15))
    if co[0]:
        lines.append((co[0], "OLL corners", 0.55, 0.15))
    if cp[0]:
        lines.append((cp[0], "PLL corners", 1.05, 0.14))
    if ep[0]:
        lines.append((ep[0], "PLL edges", 0.6, 0.14))
    if auf:
        lines.append(([auf], "AUF", 0.25, 0.2))

    t = 0.0
    text = []
    for mv, comment, pause, spm in lines:
        toks = []
        first = True
        for m in mv:
            if m[0] in "xyz":
                toks.append(m)
                continue
            t += pause if first else spm
            first = False
            toks.append(f"{m}@{t:.2f}")
        text.append(f"{' '.join(toks)}  // {comment}")
    return {
        "scramble": fmt(scramble),
        "solution": "\n".join(text),
        "total_time": round(t + 0.18, 2),
        "note": "Example solve, made up for trying the analysis (not a real person's solve).",
    }

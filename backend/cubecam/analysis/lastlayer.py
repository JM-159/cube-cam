"""The ways someone may have solved the last layer, worked out from the cube after F2L.

After F2L the OLL and PLL cases are fixed, so the algorithms in the library say what was
probably done.  People don't always do one-look OLL/PLL, so both are offered:

* OLL in one look (the library algorithm for the case), or in two: orient the edges
  (F R U R' U' F' / f R U R' U' f'), then the corners (Sune and the other OCLL cases).
* PLL in one look, or in two: place the corners (T, Y, A-perms), then the edges (U, H, Z).

Every option is checked on the cube: it must leave it solved.  Which one was actually done is
decided by the video (vision/align.py, ``guess_last_layer``).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..algs.library import AUFS, Library, default_library, oll_key, pll_key
from ..cube.model import CORNER_FACELETS, Cube
from ..cube.notation import count_moves, fmt, parse, simplify
from ..cube.rotations import down_rotation, to_frame
from .phases import U_CORNERS, U_EDGES, _ll_perm, split

EO_ALGS = ["F R U R' U' F'", "f R U R' U' f'", "F R U R' U' F' f R U R' U' f'"]
CORNER_PLLS = ["T", "Y", "Aa", "Ab", "E"]  # how corners are placed in a two-look PLL


@dataclass
class Step:
    name: str          # e.g. "OLL 40 (Big lightning 40)", "Edges: F R U R' U' F'"
    moves: list[str]   # in the frame with the cross down


@dataclass
class Option:
    oll: list[Step]
    pll: list[Step]
    moves: list[str]   # in the person's own hold (as their typed moves left the cube)

    @property
    def label(self) -> str:
        o = "skip" if not self.oll else ("one-look" if len(self.oll) == 1 and not self.oll[0].name.startswith("Edges") else "two-look")
        p = "skip" if not self.pll else ("one-look" if len(self.pll) == 1 else "two-look")
        return f"OLL {o}, PLL {p}"

    def describe(self) -> dict:
        return {
            "label": self.label,
            "oll": [{"name": s.name, "moves": fmt(s.moves)} for s in self.oll],
            "pll": [{"name": s.name, "moves": fmt(s.moves)} for s in self.pll],
            "moves": fmt(self.moves),
            "move_count": count_moves(self.moves),
        }


def _oll_name(case) -> str:
    """'OLL 24 (Chameleon)': the case name without the set it belongs to."""
    return f"{case.id} ({case.name.replace(' (OCLL)', '')})"


def _rel(c: Cube) -> str:
    return c.relative()


def _edges_oriented(c: Cube) -> bool:
    r = _rel(c)
    return all(r[i] == "U" for i in U_EDGES)


def _oriented(c: Cube) -> bool:
    r = _rel(c)
    return all(r[i] == "U" for i in U_EDGES + U_CORNERS)


def _corners_placed(c: Cube) -> bool:
    return _ll_perm(c, CORNER_FACELETS[:4])


def _final_auf(c: Cube) -> list[str] | None:
    for a in AUFS:
        if (c.move(a) if a else c).is_solved():
            return parse(a)
    return None


MAX_OPTIONS = 60


def _variants(c: Cube, algs: list[list[str]], ok) -> list[list[str]]:
    """Each algorithm from each starting angle (AUF) after which ``ok`` holds."""
    out, seen = [], set()
    for alg in algs:
        for pre in AUFS:
            mv = simplify(parse(pre) + alg)
            key = tuple(mv)
            if key not in seen and ok(c.move(mv)):
                seen.add(key)
                out.append(mv)
    return out


def _oll_options(c: Cube, lib: Library) -> list[list[Step]]:
    if _oriented(c):
        return [[]]
    out = []
    e = lib.oll.get(oll_key(_rel(c)))
    if e:
        for mv in _variants(c, e.case.algs, _oriented):
            out.append([Step(_oll_name(e.case), mv)])
    if not _edges_oriented(c):
        for eo in _variants(c, [parse(a) for a in EO_ALGS], _edges_oriented):
            c3 = c.move(eo)
            first = Step(f"Edges: {fmt(eo)}", eo)
            if _oriented(c3):
                out.append([first])
                continue
            e2 = lib.oll.get(oll_key(_rel(c3)))
            if not e2:
                continue
            for mv in _variants(c3, e2.case.algs, _oriented):
                out.append([first, Step(_oll_name(e2.case), mv)])
    return out


def _pll_options(c: Cube, lib: Library) -> list[list[Step]]:
    if _final_auf(c) is not None:
        return [[]]
    done = lambda x: _final_auf(x) is not None
    out = []
    e = lib.pll.get(pll_key(_rel(c)))
    if e:
        for mv in _variants(c, e.case.algs, done):
            out.append([Step(e.case.name, mv)])
    if not _corners_placed(c):
        algs = {cs.id: cs.algs for cs in lib.cases.get("PLL", []) if cs.id in CORNER_PLLS}
        for name in CORNER_PLLS:
            for cm in _variants(c, algs.get(name, []), _corners_placed):
                c3 = c.move(cm)
                first = Step(f"Corners: {name}-perm", cm)
                if done(c3):
                    out.append([first])
                    continue
                e2 = lib.pll.get(pll_key(_rel(c3)))
                if not e2:
                    continue
                for mv in _variants(c3, e2.case.algs, done):
                    out.append([first, Step(f"Edges: {e2.case.name}", mv)])
    return out


def options(after_f2l: Cube, color: str, lib: Library | None = None) -> list[Option]:
    """Every checked way to finish from a cube with F2L done (cross ``color`` down)."""
    lib = lib or default_library()
    rot = down_rotation(after_f2l, color)
    c = after_f2l.move(rot) if rot else after_f2l
    out: list[Option] = []
    seen = set()
    for oll in _oll_options(c, lib):
        c_oll = c.move([m for s in oll for m in s.moves])
        if not _oriented(c_oll):
            continue
        for pll in _pll_options(c_oll, lib):
            c_pll = c_oll.move([m for s in pll for m in s.moves])
            auf = _final_auf(c_pll)
            if auf is None:
                continue
            body = [m for s in oll + pll for m in s.moves] + auf
            mv = to_frame(body, rot)
            if not after_f2l.move(mv).is_solved():  # the cube check
                continue
            key = tuple(simplify(mv))
            if key in seen:
                continue
            seen.add(key)
            out.append(Option(oll, pll, mv))
    out.sort(key=lambda o: count_moves(o.moves))
    return out[:MAX_OPTIONS]


def f2l_end(scrambled: Cube, moves: list[str]) -> tuple[int, str] | None:
    """Index of the first move after F2L is done, and the cross colour (None if F2L isn't)."""
    ph = split(scrambled, moves)
    f2l = [s for s in ph.segments if s.key in ("cross", "f2l")]
    if "f2l" not in ph.reached:
        return None
    return max(s.end for s in f2l), ph.cross_color

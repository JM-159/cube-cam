"""Last layer: OLL then PLL (+ final AUF), by lookup in the algorithm library."""

from __future__ import annotations

from ...algs.library import AUFS, Entry, Library, f2l_solved, ll_oriented, oll_key, pll_key
from ...cube.model import Cube
from ...cube.notation import parse, simplify


class LastLayerError(RuntimeError):
    pass


def solve_oll(cube: Cube, lib: Library) -> tuple[Entry | None, list[str], Cube]:
    rel = cube.relative()
    if not f2l_solved(rel):
        raise LastLayerError("F2L is not solved")
    if ll_oriented(rel):
        return None, [], cube
    e = lib.oll.get(oll_key(rel))
    if e is None:
        raise LastLayerError("No OLL algorithm in the library for this case")
    moves = simplify(e.moves)
    new = cube.move(moves)
    if not ll_oriented(new.relative()):
        raise LastLayerError(f"{e.case.id} did not orient the last layer")
    return e, moves, new


def solve_pll(cube: Cube, lib: Library) -> tuple[Entry | None, list[str], list[str], Cube]:
    """Returns (entry, pll moves without final AUF, final AUF moves, solved cube)."""
    rel = cube.relative()
    if cube.is_solved():
        return None, [], [], cube
    e = lib.pll.get(pll_key(rel))
    if e is None:
        for a in AUFS[1:]:
            if cube.move(a).is_solved():
                return None, [], parse(a), cube.move(a)
        raise LastLayerError("No PLL algorithm in the library for this case")
    body = simplify(parse(e.pre) + e.alg)
    auf = parse(e.post)
    new = cube.move(body + auf)
    if not new.is_solved():
        raise LastLayerError(f"{e.case.id} did not solve the cube")
    return e, body, auf, new

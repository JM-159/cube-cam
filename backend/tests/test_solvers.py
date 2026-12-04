import random

import pytest

from cubecam.algs.check import oll_states, pll_states, report
from cubecam.algs.library import (
    _load_set,
    build,
    cross_solved,
    default_library,
    f2l_solved,
    ll_oriented,
)
from cubecam.cube.model import Cube
from cubecam.cube.rotations import FACE_MOVES, conjugate, rotation_for_centers
from cubecam.solvers.cfop.cross import cross_distance, solve_cross
from cubecam.solvers.cfop.ll import solve_oll, solve_pll
from cubecam.solvers.cfop.solver import solve_cfop


def scrambles(n, seed):
    rng = random.Random(seed)
    for _ in range(n):
        yield Cube().move([rng.choice(FACE_MOVES) for _ in range(25)])


def test_library_is_complete():
    ok, lines, mf, mo, mp = report(default_library())
    assert ok, "\n".join(lines)


def test_cross_is_optimal_and_solves():
    for c in scrambles(100, 1):
        sols = solve_cross(c, limit=3)
        d = cross_distance(c)
        assert sols and all(len(s) == d for s in sols)
        assert d <= 8
        for s in sols:
            assert cross_solved(c.move(s).relative())


def test_cross_known_short():
    # a scramble that only disturbs the cross by one move
    assert cross_distance(Cube().move("x2 F")) == 1
    assert solve_cross(Cube().move("x2 F"))[0] == ["F'"]


def test_every_oll_state_is_solved():
    lib = default_library()
    for rel in oll_states():
        c = Cube(rel)
        e, moves, new = solve_oll(c, lib)
        assert ll_oriented(new.relative()) and f2l_solved(new.relative())


def test_every_pll_state_is_solved():
    lib = default_library()
    for rel in pll_states():
        c = Cube(rel)
        e, body, auf, new = solve_pll(c, lib)
        assert new.is_solved()


@pytest.mark.parametrize("seed", [3, 4])
def test_cfop_solves_random(seed):
    for c in scrambles(60, seed):
        sol = solve_cfop(c)
        assert c.move(sol.moves).is_solved()
        # invariants after each phase
        state = c
        for st in sol.steps:
            state = state.move(st.moves) if st.moves else state
            rel = state.relative()
            if st.phase in ("cross", "f2l"):
                assert cross_solved(rel)
            if st.phase == "oll":
                assert ll_oriented(rel)
        assert sol.total_moves < 80
        assert sum(1 for s in sol.steps if s.phase == "f2l" and s.title.startswith("F2L pair")) <= 4


def test_cfop_any_orientation_and_colour():
    c = Cube().move("R U2 F' L D B2 R' U F2 D' L2 B").move("z y")
    for colour in ["W", "Y", "G", "R", "best"]:
        sol = solve_cfop(c, cross_color=colour)
        assert c.move(sol.moves).is_solved()


def test_cfop_with_incomplete_library_uses_search():
    sets = {s: _load_set(s) for s in ("F2L", "OLL", "PLL")}
    sets["F2L"] = sets["F2L"][::2]  # drop half the F2L cases
    lib = build(sets)
    used_search = False
    for c in scrambles(30, 9):
        sol = solve_cfop(c, lib=lib)
        assert c.move(sol.moves).is_solved()
        used_search |= any(s.source == "search" for s in sol.steps)
    assert used_search


def test_conjugate_rotation():
    for rot in ["y", "y'", "y2", "x2", "z"]:
        moves = ["R", "U'", "F2", "D", "L'", "B"]
        assert Cube().move(moves + [rot]) == Cube().move([rot] + conjugate(moves, rot))


def test_rotation_for_centers():
    for rot in ["", "x", "y2", "z'", "x y"]:
        c = Cube().move(rot) if rot else Cube()
        found = rotation_for_centers("".join(c.s[i] for i in (4, 13, 22, 31, 40, 49)))
        assert (Cube().move(found) if found else Cube()) == c


def test_optimal_solver_short_and_correct():
    from cubecam.solvers import optimal

    if not (optimal.TABLE_DIR / "phase2_edgemerge").exists():
        pytest.skip("two-phase tables not generated yet")
    for c in scrambles(30, 21):
        m = optimal.solve_optimal(c.relative(), timeout=2)
        assert c.move(m).is_solved()
        assert len(m) <= 21


def test_cfop_is_deterministic_across_processes():
    """Same scramble -> same solution, whatever Python's hash seed is."""
    import os
    import subprocess
    import sys

    code = ("from cubecam.cube.model import Cube;from cubecam.solvers.cfop.solver import solve_cfop;"
            "print(' '.join(solve_cfop(Cube().move(\"R2 U R' L2 B R2 L2 F' U2 B2 U' R' L2 D U B2 D2 F2 U2 B'\")).moves))")
    outs = set()
    for seed in ("1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        outs.add(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                                cwd=os.path.dirname(os.path.dirname(__file__))).stdout)
    assert len(outs) == 1


def test_algorithms_that_turn_the_cube_get_the_hold_back():
    from cubecam.algs.library import regrip
    from cubecam.cube.model import SOLVED_COLORS, Cube
    from cubecam.cube.notation import parse

    aa = regrip(parse("x L2 D2 L' U' L D2 L' U L'"))
    assert aa[-1] == "x'"
    c = Cube(SOLVED_COLORS).move(aa).s
    assert "".join(c[i] for i in (4, 13, 22, 31, 40, 49)) == "".join(SOLVED_COLORS[i] for i in (4, 13, 22, 31, 40, 49))
    sune = parse("R U R' U R U2 R'")
    assert regrip(sune) == sune


def test_supabase_rows_become_cases():
    from cubecam.algs.remote import to_sets

    rows = [
        {"alg_set": "PLL", "case_id": "T", "name": "T-perm", "case_group": "Adjacent", "alg": "R U R' U' R' F R2 U' R' U' R U R' F'", "preferred": False, "slot": None, "sort": 1, "source": "jperm.net"},
        {"alg_set": "PLL", "case_id": "T", "name": "T-perm", "case_group": "Adjacent", "alg": "R2 u R2 u' R2 y L' U' L U' L' U L", "preferred": True, "slot": None, "sort": 1, "source": "mine"},
    ]
    t = to_sets(rows)["PLL"]["cases"]
    assert len(t) == 1 and len(t[0]["algs"]) == 2 and t[0]["preferred"] == 1


def test_f2l_pair_fewest_turns_and_hand_friendly():
    from cubecam.cube.model import SOLVED_COLORS, Cube
    from cubecam.cube.notation import count_moves, parse
    from cubecam.solvers.cfop.f2l_optimal import hand_friendly, slot_done, solve_pair

    cube = Cube(SOLVED_COLORS).move(parse("R U' R'"))  # FR pair taken out with R U R'
    keep = {"FL", "BL", "BR"}
    assert all(slot_done(cube, s) for s in keep) and not slot_done(cube, "FR")
    best = solve_pair(cube, "FR", keep=keep)
    assert best is not None and len(best) == 3 and cube.move(best).is_solved()
    # two pairs out: FR is solved while the other solved slots stay
    stuck = Cube(SOLVED_COLORS).move(parse("R U R' L' U' L"))
    sol = solve_pair(stuck, "FR", keep={"BL", "BR"})
    after = stuck.move(sol)
    assert slot_done(after, "FR") and slot_done(after, "BL") and slot_done(after, "BR")
    hand = hand_friendly(cube, "FR", keep, len(best))
    assert hand is not None and all(m[0] in "RUy" for m in hand) and count_moves(hand) <= len(best) + 2
    assert cube.move(hand).relative() == Cube(SOLVED_COLORS).relative()

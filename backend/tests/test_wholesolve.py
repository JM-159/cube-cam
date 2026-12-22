"""The search through every frame: clean and badly read solves, how sure it says it is, and how jobs uses it."""

import random

import numpy as np
import pytest

from cubecam.cube.model import SOLVED_COLORS, Cube
from cubecam.cube.notation import parse, simplify
from cubecam.cube.rotations import orientations
from cubecam.tracking import cubecheck
from cubecam.vision import decode, endings, jobs, wholesolve
from cubecam.vision.video import VideoScan

from test_decode import film, short

FPS = 30.0
PAR = wholesolve.Par(beam=300)
CLASS = {c: k for k, c in enumerate("WRGYOB")}  # CubeCheck's classes are U R F D L B


def looks(cube: Cube, moves: list[str], wrong: float = 0.0, hidden: float = 0.0, seed: int = 0, each: int = 9):
    """Every frame's reading, a turn every ``each`` frames; ``wrong``/``hidden``: share of stickers misread / covered."""
    rng = np.random.default_rng(seed)
    states = [cube]
    for m in moves:
        states.append(states[-1].move([m]))
    out = []
    for i in range(each * (len(states) + 4)):
        s = states[int(np.clip(i // each - 2, 0, len(states) - 1))].s
        p = np.full((27, 7), 0.01)
        for c in range(27):
            k = 6 if rng.random() < hidden else int(rng.integers(6)) if rng.random() < wrong else CLASS[s[c]]
            p[c, k] = 0.94
        corners = np.array([[0, 2], [0, 1], [1, 0], [2, 1], [2, 2], [1, 3], [1, 1.9]], float) * 100
        x = cubecheck.look(i / FPS, corners, np.ones(3, bool), p)
        x.rot = np.eye(3)
        out.append(x)
    return out


def upright(cube: Cube) -> Cube:
    """Held with white on top and green in front, as jobs.guessed_result starts."""
    return next(c for c in (cube.move(o.split()) for o in orientations().values()) if c.s[4::9] == SOLVED_COLORS[4::9])


def replay(cube: Cube, f) -> Cube:
    return upright(cube).move([t for _, turns, _, _ in f.moves for t in turns])


def test_a_clean_solve_is_found_and_sure():
    _, cube, moves = short(1)
    f = wholesolve.find(upright(cube).s, wholesolve.gather(looks(cube, moves), FPS, None, PAR), PAR)
    assert replay(cube, f).is_solved() and f.sure > 0.9
    assert all(0 <= c <= 1 + 1e-6 for *_, c in f.moves)
    assert [t for t, *_ in f.moves] == sorted(t for t, *_ in f.moves)


def test_many_wrong_stickers_dont_matter():
    """A third of the stickers covered and a fifth of the rest misread, differently in every frame."""
    _, cube, moves = short(2)
    clean = wholesolve.find(upright(cube).s, wholesolve.gather(looks(cube, moves), FPS, None, PAR), PAR)
    f = wholesolve.find(upright(cube).s, wholesolve.gather(looks(cube, moves, 0.2, 0.33), FPS, None, PAR), PAR)
    assert [m for _, m, _, _ in f.moves] == [m for _, m, _, _ in clean.moves]


def test_the_wrong_scramble_is_not_sure():
    _, cube, moves = short(3)
    other = Cube(SOLVED_COLORS).move(parse("D L2 F' R2 B U' L D2 R F2 U B' L2 D'"))
    f = wholesolve.find(other.s, wholesolve.gather(looks(cube, moves), FPS, None, PAR), PAR)
    right = wholesolve.find(upright(cube).s, wholesolve.gather(looks(cube, moves), FPS, None, PAR), PAR)
    assert f is None or f.sure < 0.85 or f.cost > 1.5 * right.cost


def test_no_turns_outside_the_marks():
    _, cube, moves = short(4)
    x = looks(cube, moves)
    marks = (0.5, x[-1].t - 0.4)
    f = wholesolve.find(upright(cube).s, wholesolve.gather(x, FPS, marks, PAR), PAR)
    assert all(marks[0] - PAR.bin <= t <= marks[1] for t, *_ in f.moves)


def test_slices_turn_the_centres():
    names, perms, sl, rot, R, tab = wholesolve.tables()
    probe = Cube(SOLVED_COLORS).move("R U2 F' L D' B".split())
    for tok in ("M", "E'", "S2", "Rw", "Uw'", "Fw2", "Lw", "Dw2", "Bw'"):
        want = probe.move([tok]).s
        # the turns in the cube's own frame, then the hold the table gives, must look like the real move
        hits = [m for m in range(27) if want == "".join(np.array(list(probe.s))[perms[m]][R[tab[rot[m]][0]]])]
        assert len(hits) == 1 and sl[hits[0]] == (tok[0] in "MES")


def test_without_a_graphics_card():
    _, cube, moves = short(5)
    ev = wholesolve.gather(looks(cube, moves), FPS, None, PAR)
    a, b = (wholesolve.find(upright(cube).s, ev, PAR, device=d) for d in (None, "cpu"))
    assert [m[1] for m in a.moves] == [m[1] for m in b.moves]


def _scan(obs, motion):
    return VideoScan(FPS, len(motion) / FPS, 640, 480, len(motion), obs, list(motion))


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(cubecheck, "available", lambda: True)
    monkeypatch.setattr(decode, "BEAM", 40)
    monkeypatch.setattr(wholesolve, "Par", lambda **k: wholesolve.replace(PAR))
    monkeypatch.setattr(wholesolve, "WIDE", 900)


def test_two_readers_one_answer(small, monkeypatch):
    scr, cube, moves = short(6)
    obs, motion = film(cube, moves)
    monkeypatch.setattr(cubecheck, "scan", lambda *a, **k: (_scan(obs, motion), list(motion), looks(cube, moves)))
    monkeypatch.setattr(jobs, "scan_video", lambda *a, **k: _scan(obs, motion))
    r = jobs.guessed_result(jobs.Job("a", scr), "x.mp4")
    assert r["solved"] and r["sure"] > 0.85 and not r["warnings"]
    got = Cube(SOLVED_COLORS).move(parse(scr)).move([m["move"] for m in r["moves"]])
    assert any(got.move(o.split()).is_solved() for o in orientations().values())


def test_readers_that_disagree(small, monkeypatch):
    """The same moves: the surer answer.  Other moves: the answer from both readers."""
    scr, cube, moves = short(6)
    obs, motion = film(cube, moves)
    ans = lambda t, sure: decode.Decoded([decode.Step(i, i + 0.1, [m], 0, 1.0) for i, m in enumerate(t)], True, None, [], 1.0, sure)
    monkeypatch.setattr(cubecheck, "scan", lambda *a, **k: (_scan(obs, motion), list(motion), looks(cube, moves)))
    monkeypatch.setattr(jobs, "scan_video", lambda *a, **k: _scan(obs, motion))
    for one, two, want in ((("R", "U"), ("R", "U"), 0.99), (("R", "U"), ("R", "F"), 0.9)):
        got = [ans(one, 0.99), ans(two, 0.9)]
        monkeypatch.setattr(wholesolve, "solve", lambda *a, **k: got.pop(0))
        assert jobs.guessed_result(jobs.Job("a", scr), "x.mp4")["sure"] == want


def test_an_unsure_answer_says_so(small, monkeypatch):
    scr, cube, moves = short(7)
    obs, motion = film(cube, moves)
    blind = looks(cube, moves, hidden=1.0)
    monkeypatch.setattr(cubecheck, "scan", lambda *a, **k: (_scan(obs, motion), list(motion), blind))
    monkeypatch.setattr(jobs, "scan_video", lambda *a, **k: _scan(obs, motion))
    r = jobs.guessed_result(jobs.Job("a", scr), "x.mp4")
    assert r["sure"] is None or r["sure"] < 0.85 and any("sure" in w for w in r["warnings"])


@pytest.mark.parametrize("sure, want, ways", [
    ({"usual": 0.9}, 0.9, ["first", "usual"]),
    ({"usual": 0.3, "wide": 0.95}, 0.95, ["first", "usual", "wide"]),
    ({"known": 0.8}, 0.8, ["first", "usual", "wide", "known"]),
    ({"usual": 0.82, "wide": 0.3, "known": 0.8}, 0.82, ["first", "usual", "wide", "known"]),
])
def test_known_algorithms_are_tried_last(small, monkeypatch, sure, want, ways):
    """More cubes when the first search finds nothing or isn't sure, and known algorithms only after that."""
    scr, cube, moves = short(6)
    obs, motion = film(cube, moves)
    tried = []

    def solve(start, observations, looks, motion, fps, marks=None, progress=None, wide=False, algs=None, quick=False):
        tried.append("first" if quick else "known" if algs else "wide" if wide else "usual")
        s = sure.get(tried[-1])
        return None if s is None else decode.Decoded([decode.Step(0, 0.1, ["R"], 0, 1.0)], True, None, [], 1.0, s)

    monkeypatch.setattr(wholesolve, "solve", solve)
    monkeypatch.setattr(cubecheck, "scan", lambda *a, **k: (_scan(obs, motion), list(motion), looks(cube, moves)))
    monkeypatch.setattr(jobs, "scan_video", lambda *a, **k: _scan(obs, motion))
    assert jobs.guessed_result(jobs.Job("a", scr), "x.mp4")["sure"] == want and tried == ways


def test_an_answer_from_known_algorithms_is_never_sure(monkeypatch):
    """It may have taken a known algorithm for the one really used: the person is always told to check."""
    scr, cube, moves = short(6)
    obs, _ = film(cube, moves)
    sure = []
    for algs in (None, endings.Algs(last=[parse(T_PERM)])):
        monkeypatch.setattr(wholesolve, "find", lambda *a, **k: wholesolve.Found([], 1.0, 0.0, 0.0))
        sure.append(wholesolve.solve(cube.s, obs, looks(cube, moves), None, FPS, algs=algs).sure)
    assert sure[0] == 1.0 and sure[1] < jobs.SURE


def test_a_burst_no_hand_can_make_is_noticed():
    assert wholesolve.burst([0.1 * i for i in range(40)]) is None          # 10 turns a second: fast, but possible
    assert wholesolve.burst([1.0, 2.0] + [3 + 0.05 * i for i in range(13)] + [9.0]) == 3


# a solve whose last layer is one T-perm (and an AUF), done while the cube is hidden
T_PERM = "R U R' U' R' F R2 U' R' U' R U R' F'"


def _hidden_ending(perm: str, dark: tuple[float, float], each: int = 3):
    """Four turns and their way back, seen well, then ``perm`` with the cube hidden between two moments."""
    setup = parse("R U F' L")
    moves = setup + [m[0] + {"": "'", "'": "", "2": "2"}[m[1:]] for m in reversed(setup)] + ["U"] + parse(perm)
    cube = Cube(SOLVED_COLORS)
    for m in reversed(moves):
        cube = cube.move([m[0] + {"": "'", "'": "", "2": "2"}[m[1:]]])
    x = looks(cube, moves, each=each)
    for k in x:
        if dark[0] <= k.t < dark[1]:
            k.logs = np.zeros_like(k.logs)
    return cube, moves, x


def test_where_the_cube_is_hidden():
    seen = np.full(60, 100.0)
    seen[20:30], seen[45:47] = 0, 0                # half a second, and a tenth: too short to lose anything
    fw, bw = wholesolve.hidden(seen, 0.05)
    assert fw[20:30].all() and bw[20:30].all() and fw[30:38].all() and bw[12:20].all()
    assert not fw[:20].any() and not bw[30:].any() and not fw[44:].any()


def same_turns(f, moves) -> bool:
    return f is not None and simplify([t for _, turns, _, _ in f.moves for t in turns]) == simplify(moves)


def test_a_hidden_algorithm():
    """Ten turns of a T-perm with nothing seen at all: too many to find, but it is a known algorithm."""
    cube, moves, x = _hidden_ending(T_PERM, (1.05, 2.05))
    ev = wholesolve.gather(x, FPS, None, PAR)
    assert not same_turns(wholesolve.find(cube.s, ev, PAR), moves)
    algs = endings.Algs(last=[parse(T_PERM)])
    assert same_turns(wholesolve.find(cube.s, ev, wholesolve.replace(PAR, hidden=3000, known=1000), algs=algs), moves)


def test_the_ways_of_an_algorithm():
    """Every cube on a T-perm's way is known: from any hold, with a half turn made in two, after any turn of the top."""
    torch = pytest.importorskip("torch")
    Z = torch.randint(-(2**62), 2**62, (54, 6), generator=torch.Generator().manual_seed(1))
    last, before = endings.known(Z, endings.Algs(last=[parse(T_PERM)], tops=[parse("R U R' U R U2 R'")]))
    at = lambda c: Z[torch.arange(54), torch.tensor([wholesolve.LETTERS.index(q) for q in upright(c).s])].sum()
    for hold in ("", "x", "z2", "y x'"):
        c = Cube(SOLVED_COLORS).move(hold.split() + ["U'", "U'"])
        back = parse(T_PERM.replace("R2", "R R"))
        for m in reversed(back):
            c = c.move([m[0] + ("" if m.endswith("'") else "'")])
            assert torch.isin(at(c), last)
        assert torch.isin(at(c.move(["U"])), last)
        assert not torch.isin(at(c.move(["U", "R", "F"])), torch.cat([last, before]))
        assert torch.isin(at(c.move(parse("R U2 R' U'"))), before)         # inside a Sune's inverse, on top of a PLL case


def test_algorithms_from_a_solve():
    """The solve is cut where the last layer moves on: OLL's edges, its corners, then the PLL."""
    from cubecam.cube.notation import invert

    did = parse("F R U R' U' F' U R U R' U R U2 R' U' " + T_PERM)
    start = Cube(SOLVED_COLORS).move(invert(did))
    scramble = " ".join(invert(did))
    a = endings.from_solve(scramble, " ".join(did))
    assert start.move(did).is_solved() and " ".join(a.last[0]).endswith(T_PERM)
    assert len(a.edges) + len(a.tops) >= 1
    assert endings.from_solve(scramble, "R U") == endings.Algs()           # not solved: nothing to learn

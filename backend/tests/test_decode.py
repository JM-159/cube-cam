"""Guessing a solve from the video: the two-sided search, writing the moves, CubeCheck's readings."""

import random

import numpy as np
import pytest

from cubecam.cube.model import SOLVED_COLORS, Cube
from cubecam.cube.notation import fmt, parse
from cubecam.cube.rotations import FACE_MOVES, orientations
from cubecam.tracking import cubecheck
from cubecam.tracking.faces3d import CANON
from cubecam.vision import decode, jobs
from cubecam.vision.decode import Decoded, Decoder, Step, write
from cubecam.vision.video import VideoScan

FPS = 30.0
T0 = 1.6
UPRIGHT = np.eye(3)


def cfop(seed: int):
    from cubecam.solvers.cfop.solver import solve_cfop

    r = random.Random(seed)
    scr = fmt([r.choice(FACE_MOVES) for _ in range(20)])
    cube = Cube(SOLVED_COLORS).move(parse(scr))
    return scr, cube, [m for st in solve_cfop(cube).steps for m in st.moves]


def short(seed: int):
    """The last dozen moves of a solve only, to keep the tests quick."""
    scr, cube, moves = cfop(seed)
    return fmt(parse(scr) + moves[:-12]), cube.move(moves[:-12]), moves[-12:]


def film(cube: Cube, moves: list[str], hide=lambda k: ()):
    """What a camera seeing U, R and F reads after every move (0.3 s each), and the cube's motion."""
    states = [cube]
    for m in moves:
        states.append(states[-1].move([m]))
    obs = []
    for k, c in enumerate(states):
        lab = list(c.s[:27]) + ["?"] * 27
        for i in hide(k):
            lab[i] = "?"
        for dt in (0.0, 0.1) if k else (-1.5, -1.0, -0.5, 0.0, 0.1):  # the scrambled cube is shown first
            obs.append(cubecheck.observation(T0 + 0.3 * k + dt, "".join(lab), UPRIGHT))
    motion = np.zeros(int((T0 + 1.5 + 0.3 * len(states)) * FPS))
    for k in range(1, len(states)):
        t = T0 + 0.3 * k - 0.1
        motion[int(t * FPS) : int((t + 0.08) * FPS)] = 5.0
    return obs, motion


@pytest.mark.parametrize("seed", [1, 2])
def test_a_clean_solve_is_found(seed):
    scr, cube, moves = cfop(seed)
    obs, motion = film(cube, moves, hide=lambda k: random.Random(k).sample(range(27), 9))
    d = Decoder(cube.s, obs, motion, FPS).run()
    assert d.joined and d.fit == 1.0
    assert cube.move([m for s in d.steps for m in s.moves]).is_solved()
    w = write(d)
    assert cube.move([m for m, _, _ in w]).is_solved()
    times = [t for _, t, _ in w]
    assert times == sorted(times)


def test_without_a_graphics_card_the_search_finds_the_same():
    scr, cube, moves = cfop(3)
    obs, motion = film(cube, moves)
    a = Decoder(cube.s, obs, motion, FPS, beam=30)
    b = Decoder(cube.s, obs, motion, FPS, beam=30)
    b.torch = None
    assert a.run().steps == b.run().steps


def test_the_wrong_scramble_says_where_it_gets_lost():
    scr, cube, moves = cfop(4)
    obs, motion = film(cube, moves)
    d = Decoder(Cube(SOLVED_COLORS).move(parse("D L2 F' R2 B U' L D2 R F2 U B' L2 D' F R' U2 B2")).s, obs, motion, FPS, beam=30).run()
    assert not d.joined and d.gap is not None
    assert d.fit < 0.9


def _decoded(moves: list[str], hold: int = 0) -> Decoded:
    steps = [Step(0.5 + 0.3 * i, 0.7 + 0.3 * i, [m], hold, 1.0) for i, m in enumerate(moves)]
    return Decoded(steps, True, None, [], 1.0)


def test_written_moves_do_the_same_to_the_cube():
    solved = Cube(SOLVED_COLORS)
    r = random.Random(0)
    for hold in range(0, 24, 5):
        turns = [r.choice(FACE_MOVES) for _ in range(12)]
        want = solved.move("R U F' L2 D B".split()).move(turns)
        got = solved.move("R U F' L2 D B".split()).move([m for m, _, _ in write(_decoded(turns, hold))])
        assert any(got.move(rot.split()).s == want.s for rot in orientations().values())


def test_slices_and_wide_turns_are_recognised():
    comb = decode._combined()
    scr = Cube(SOLVED_COLORS).move("R U2 F' L D' B".split())
    for turns, (tok, rot) in comb.items():
        assert scr.move(list(turns) + rot.split()).s == scr.move([tok]).s
    assert any(v[0] == "M2" for v in comb.values()) and any(v[0] == "Rw" for v in comb.values())


def test_the_same_layer_turned_twice_is_one_move():
    assert [m[0] for m in decode.turns_in_time(_decoded(["R", "R", "U", "D", "U'"]))] == ["R2", "D"]


def test_cubecheck_corners_give_the_orientation():
    rng = np.random.default_rng(0)
    corner = {0: (-1, 1, -1), 1: (-1, -1, -1), 2: (-1, -1, 1), 3: (1, -1, 1), 4: (1, 1, 1), 5: (1, 1, -1), 6: (1, -1, -1)}
    for _ in range(10):
        ay, ax = np.radians(rng.uniform(20, 60)), np.radians(rng.uniform(-50, -20))
        Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
        M = Rx @ Ry
        if not all((M @ CANON[f])[2] < 0 for f in "URF"):
            M = Rx.T @ Ry.T
        if not all((M @ CANON[f])[2] < 0 for f in "URF"):
            continue
        p = np.array([(M @ np.array(corner[k], float))[:2] * 100 + 500 for k in range(7)])
        assert np.allclose(cubecheck.hold_matrix(p), M, atol=1e-6)


def test_cubecheck_faces_get_cube_cams_names():
    """Whatever faces CubeCheck calls U, R and F, a sticker ends on the face pointing its way."""
    centres = "".join(c * 9 for c in "WRGYOB")
    for k, q in enumerate(cubecheck._ROTS):
        lab, m = cubecheck.as_held(centres, q)
        assert np.allclose(m, np.eye(3))
        for f in "URFDLB":
            was = next(g for g in "URFDLB" if np.allclose(q @ CANON[g], CANON[f]))  # pointed where f points
            assert lab["URFDLB".index(f) * 9 + 4] == "WRGYOB"["URFDLB".index(was)]


def test_unsure_and_covered_stickers_are_left_out():
    probs = np.zeros((27, 7), np.float32)
    probs[:, 0] = 0.95
    probs[0] = [0.6, 0.4, 0, 0, 0, 0, 0]
    probs[1] = [0, 0, 0, 0, 0, 0, 1]
    lab = cubecheck.labels_from(probs, np.array([True, False, True]))
    assert lab[:9] == "??" + "W" * 7 and lab[9:18] == "?" * 9 and lab[18:27] == "W" * 9 and lab[27:] == "?" * 27


def test_other_frames_are_tried_until_the_cube_is_solved(monkeypatch):
    tried = []

    class Fake:
        def __init__(self, *a, shift=0.0, **k):
            self.shift = shift

        def run(self, progress=None):
            tried.append(self.shift)
            return Decoded([], len(tried) == 2, None, [], 1.0)

    monkeypatch.setattr(decode, "Decoder", Fake)
    assert decode.decode("", [], [], FPS).joined and len(tried) == 2


def test_the_better_reader_is_kept(monkeypatch):
    scr, cube, moves = short(5)
    good, motion = film(cube, moves)
    junk, _ = film(Cube(SOLVED_COLORS), ["R", "U"] * 6)
    scan = lambda obs: VideoScan(FPS, len(motion) / FPS, 640, 480, len(motion), obs, list(motion))
    reads = []

    def own(path, *a, **k):
        reads.append(path)
        return scan(good)

    monkeypatch.setattr(cubecheck, "available", lambda: True)
    monkeypatch.setattr(decode, "BEAM", 40)
    monkeypatch.setattr(jobs, "scan_video", own)
    monkeypatch.setattr(cubecheck, "scan", lambda *a, **k: (scan(good), list(motion)))
    r = jobs.guessed_result(jobs.Job("a", scr), "x.mp4")
    assert r["solved"] and not reads and not r["warnings"]  # CubeCheck found it: the slower reader isn't needed
    monkeypatch.setattr(cubecheck, "scan", lambda *a, **k: (scan(junk), list(motion)))
    r = jobs.guessed_result(jobs.Job("b", scr), "x.mp4")
    assert r["solved"] and reads
    assert Cube(SOLVED_COLORS).move(parse(scr)).move([m["move"] for m in r["moves"]]).is_solved()


def test_the_wrong_scramble_is_pointed_out(monkeypatch):
    scr, cube, moves = short(7)
    obs, motion = film(cube, moves)
    scan = VideoScan(FPS, len(motion) / FPS, 640, 480, len(motion), obs, list(motion))
    monkeypatch.setattr(cubecheck, "available", lambda: True)
    monkeypatch.setattr(cubecheck, "scan", lambda *a, **k: (scan, list(motion)))
    monkeypatch.setattr(decode, "BEAM", 40)
    monkeypatch.setattr(jobs, "scan_video", lambda *a, **k: scan)
    r = jobs.guessed_result(jobs.Job("a", "D L2 F' R2 B U' L D2 R F2 U B' L2 D' F R' U2 B2"), "x.mp4")
    assert any("scramble" in w for w in r["warnings"])


def test_cubecheck_failing_doesnt_stop_the_analysis(monkeypatch):
    scr, cube, moves = short(6)
    good, motion = film(cube, moves)

    def broken(*a, **k):
        raise RuntimeError("no graphics card")

    monkeypatch.setattr(cubecheck, "available", lambda: True)
    monkeypatch.setattr(cubecheck, "scan", broken)
    monkeypatch.setattr(decode, "BEAM", 40)
    monkeypatch.setattr(jobs, "scan_video", lambda *a, **k: VideoScan(FPS, len(motion) / FPS, 640, 480, len(motion), good, list(motion)))
    assert jobs.guessed_result(jobs.Job("a", scr), "x.mp4")["solved"]

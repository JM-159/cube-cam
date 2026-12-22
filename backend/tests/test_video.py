"""Solve-video analysis: tracker, top face, the job API and checking edited moves."""

import os
import random
import tempfile
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cubecam.api.main import app
from cubecam.cube.model import SOLVED_COLORS, Cube
from cubecam.cube.notation import fmt, parse
from cubecam.cube.rotations import FACE_MOVES
from cubecam.vision.faces import prepare, read_face, read_top
from cubecam.vision.jobs import check
from cubecam.vision.render3d import PAINT, Camera, draw_cube, render_video
from cubecam.vision.tracker import TrackedMove, tidy, track
from cubecam.vision.video import Observation

HEX = {k: "#%02x%02x%02x" % (v[2], v[1], v[0]) for k, v in PAINT.items()}


def views_for(scramble: str, moves: list[str], hide: set[int] = frozenset(), mirror: bool = False) -> list[Observation]:
    """Clean observations of the front and top faces after every move (no camera)."""
    c = Cube(SOLVED_COLORS).move(parse(scramble))
    out = []
    t = 0.5
    states = [c]
    for m in moves:
        c = c.move([m])
        states.append(c)
    for s in states:
        front = [HEX[x] for x in s.s[18:27]]
        top = [HEX[x] for x in s.s[0:9]]
        seen = [i not in hide for i in range(9)]
        if mirror:
            idx = [2, 1, 0, 5, 4, 3, 8, 7, 6]
            front, top, seen = [front[i] for i in idx], [top[i] for i in idx], [seen[i] for i in idx]
        out.append(Observation(t, front, seen, top, [True] * 9))
        out.append(Observation(t + 0.04, front, seen, top, [True] * 9))
        t += 0.4
    return out


def cfop_case(seed: int):
    from cubecam.solvers.cfop.solver import solve_cfop

    r = random.Random(seed)
    scr = fmt([r.choice(FACE_MOVES) for _ in range(20)])
    cube = Cube(SOLVED_COLORS).move(parse(scr))
    moves = [m for st in solve_cfop(cube).steps for m in st.moves]
    return scr, cube, moves


@pytest.mark.parametrize("seed", [1, 2])
def test_tracker_follows_a_clean_solve(seed):
    scr, cube, moves = cfop_case(seed)
    res = track(cube.s, views_for(scr, moves, hide={3, 6}))
    assert res.solved
    got = Cube(SOLVED_COLORS).move(parse(scr)).move([m.move for m in res.moves])
    assert got.is_solved()


def test_tracker_notices_a_mirrored_video():
    scr, cube, moves = cfop_case(3)
    res = track(cube.s, views_for(scr, moves, mirror=True))
    assert res.mirror and res.solved


def test_tidy_drops_undone_rotations_and_merges_turns():
    ms = [TrackedMove(m, i, 1.0) for i, m in enumerate("U U x2 R x2 y y'".split())]
    assert [m.move for m in tidy(ms)] == ["U2", "R"]


def test_top_face_is_read_above_the_front():
    rng = np.random.default_rng(0)
    right = total = missed = 0
    for i in range(12):
        r = random.Random(i)
        c = Cube(SOLVED_COLORS).move([r.choice(FACE_MOVES) for _ in range(20)])
        img = np.full((480, 640, 3), rng.uniform(70, 200, 3), np.uint8)
        draw_cube(img, c.s, Camera(azim=float(rng.uniform(8, 20)), elev=float(rng.uniform(16, 26))))
        img = prepare(img)
        f = read_face(img, guide=False)
        top = read_top(img, f.cells)
        if top is None:
            missed += 1
            continue
        near = lambda h: min(HEX, key=lambda k: sum((int(h[j : j + 2], 16) - int(HEX[k][j : j + 2], 16)) ** 2 for j in (1, 3, 5)))
        right += sum(near(h) == x for h, x in zip(top[0], c.s[0:9]))
        total += 9
    assert missed <= 2 and right / total > 0.9


def test_check_finds_where_moves_stop_matching():
    scr = "R U"
    c = Cube(SOLVED_COLORS).move(parse(scr))
    seen = lambda s: s
    after1 = c.move(["U'"])
    views = [
        {"t0": 0.0, "t1": 0.2, "labels": seen(c.s)},
        {"t0": 1.0, "t1": 1.2, "labels": seen(after1.s)},
        {"t0": 2.0, "t1": 2.2, "labels": seen(after1.move(["R'"]).s)},
    ]
    ok = check(scr, [("U'", 0.5), ("R'", 1.5)], views)
    assert ok["solved"] and ok["first_mismatch"] is None
    bad = check(scr, [("U", 0.5), ("R'", 1.5)], views)
    assert not bad["solved"] and bad["first_mismatch"] == 1.0


client = TestClient(app)


def test_video_job_end_to_end():
    scr = "R U F"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "solve.avi")
        render_video(path, scr, ["F'", "U'", "R'"], np.random.default_rng(1), tps=2.0, size=(480, 360))
        with open(path, "rb") as f:
            r = client.post("/api/video", files={"video": ("solve.avi", f, "video/x-msvideo")}, data={"scramble": scr})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    for _ in range(300):
        j = client.get(f"/api/video/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert j["status"] == "done", j
    res = j["result"]
    assert res["solved"]
    assert [m["move"] for m in res["moves"]] == ["F'", "U'", "R'"]
    assert res["start"] is not None and res["end"] > res["start"]
    chk = client.post("/api/video/check", json={"scramble": scr, "moves": res["moves"], "views": res["views"]}).json()
    assert chk["solved"] and chk["first_mismatch"] is None


def test_video_upload_is_validated():
    r = client.post("/api/video", files={"video": ("a.txt", b"x", "text/plain")}, data={"scramble": "R"})
    assert r.status_code == 422
    r = client.post("/api/video", files={"video": ("a.mp4", b"x", "video/mp4")}, data={"scramble": "Q"})
    assert r.status_code == 422
    assert client.get("/api/video/nope").status_code == 404



def test_typed_solve_is_timed_from_the_readings():
    from cubecam.vision.align import align

    scr, cube, moves = cfop_case(5)
    obs = views_for(scr, moves, hide={3, 6})
    a = align(scr, " ".join(moves), obs, duration=obs[-1].t + 1)
    assert a.solved and len(a.moves) == len(moves)
    times = [m.t for m in a.moves]
    assert times == sorted(times)
    # move j is first visible on the reading at 0.5 + 0.4 j; it must be timed in the gap before
    # it (one gap of slack: a rotation looks the same as the moment before it)
    for j, m in enumerate(a.moves, 1):
        if m.move[0] in "xyz":
            continue  # a rotation changes nothing the camera sees: its time can't be pinned down
        assert 0.5 + 0.4 * (j - 2) - 0.05 <= m.t <= 0.5 + 0.4 * j + 0.05, (j, m)
    assert not a.disagreements


def test_a_typo_shows_up():
    from cubecam.vision.align import align

    scr, cube, moves = cfop_case(6)
    obs = views_for(scr, moves)
    k = next(i for i, m in enumerate(moves) if m[0] not in "xyz" and i > 5)
    bad = list(moves)
    bad[k] = bad[k][0] + ("" if bad[k].endswith("'") else "'")
    a = align(scr, " ".join(bad), obs, duration=obs[-1].t + 1)
    assert not a.solved
    assert a.read_right < 0.95


def test_video_job_times_typed_moves_and_retimes():
    scr = "R U F"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "solve.avi")
        render_video(path, scr, ["F'", "U'", "R'"], np.random.default_rng(2), tps=2.0, size=(480, 360))
        with open(path, "rb") as f:
            r = client.post("/api/video", files={"video": ("solve.avi", f, "video/x-msvideo")},
                            data={"scramble": scr, "solution": "F' U' R' // the whole solve"})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    for _ in range(300):
        j = client.get(f"/api/video/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert j["status"] == "done", j
    res = j["result"]
    assert res["mode"] == "timed" and res["solved"]
    assert [m["move"] for m in res["moves"]] == ["F'", "U'", "R'"]
    ts = [m["t"] for m in res["moves"]]
    assert ts == sorted(ts) and res["start"] is not None
    r2 = client.post(f"/api/video/{jid}/align", json={"solution": "F'"})  # F2L not finished
    assert r2.status_code == 200 and not r2.json()["solved"]
    # F' U' finishes F2L (cross on the left face): the last layer (R') is filled in
    r3 = client.post(f"/api/video/{jid}/align", json={"solution": "F' U'"}).json()
    assert r3["solved"] and r3["last_layer"]["filled"]
    assert [m["guessed"] for m in r3["moves"] if m["move"][0] not in "xyz"] == [False, False, True]
    assert client.post("/api/video/nope/align", json={"solution": "R"}).status_code == 404


def test_moves_between_readings_go_where_the_picture_moves():
    import numpy as np

    from cubecam.vision.align import _spread

    fps = 30.0
    motion = np.zeros(90)
    motion[60:70] = 5.0  # still for 2 s, then a burst of turning
    times = _spread(0.0, 3.0, ["R", "U", "R'"], motion, fps)
    assert all(1.95 <= t <= 2.35 for t in times), times
    assert times == sorted(times)
    # without motion: evenly
    assert _spread(0.0, 3.0, ["R", "U", "R'"], None, fps) == [0.75, 1.5, 2.25]


def test_every_last_layer_option_solves_the_cube():
    from cubecam.analysis.lastlayer import f2l_end, options

    for seed in range(4):
        scr, cube, moves = cfop_case(20 + seed)
        k, color = f2l_end(cube, moves)
        after = cube.move(moves[:k])
        opts = options(after, color)
        assert opts, seed
        assert all(after.move(o.moves).is_solved() for o in opts)
        labels = {o.label for o in opts}
        assert any("one-look" in lab for lab in labels)


def test_last_layer_is_filled_in_and_checked_against_the_video():
    from cubecam.analysis.lastlayer import f2l_end
    from cubecam.vision.align import guess_last_layer

    scr, cube, moves = cfop_case(7)
    obs = views_for(scr, moves)
    k, _ = f2l_end(cube, moves)
    # only up to the end of F2L typed: the video picks the last layer that was done
    g = guess_last_layer(scr, " ".join(moves[:k]), obs, duration=obs[-1].t + 1)
    assert cube.move(moves[:k] + parse(g["best"]["moves"])).is_solved()
    # the solver used the library's one-look algorithms, so the guess is exactly what it did
    assert parse(g["best"]["moves"]) == moves[k:]
    assert g["best"]["fit"] > 0.95 and g["sure"]
    # everything typed: the typed last layer is confirmed by the video
    g2 = guess_last_layer(scr, " ".join(moves), obs, duration=obs[-1].t + 1)
    assert g2["typed_is_best"]


def test_upload_first_then_mark_the_solve_and_analyze():
    scr = "R U F"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "solve.avi")
        render_video(path, scr, ["F'", "U'", "R'"], np.random.default_rng(2), tps=2.0, size=(480, 360))
        with open(path, "rb") as f:
            r = client.post("/api/video/upload", files={"video": ("solve.avi", f, "video/x-msvideo")})
    assert r.status_code == 200, r.text
    uid = r.json()["id"]
    for _ in range(300):
        st = client.get(f"/api/video/upload/{uid}").json()
        if st["status"] in ("ready", "error"):
            break
        time.sleep(0.2)
    assert st["status"] == "ready", st
    assert st["duration"] and st["duration"] > 1
    clip = client.get(f"/api/video/upload/{uid}/file")
    assert clip.status_code == 200 and clip.headers["content-type"] == "video/mp4" and len(clip.content) > 1000
    # the copy can be played from any point (the browser asks for parts of it)
    part = client.get(f"/api/video/upload/{uid}/file", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    # analyze with the solve marked: the whole video here
    r = client.post("/api/video", data={"scramble": scr, "solution": "F' U' R'", "upload_id": uid,
                                         "start": "0", "end": str(st["duration"])})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    for _ in range(300):
        j = client.get(f"/api/video/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert j["status"] == "done", j
    res = j["result"]
    assert res["solved"] and res["start"] == 0 and res["end"] == st["duration"]
    # the copy stays for the editor after the analysis
    assert client.get(f"/api/video/upload/{uid}/file").status_code == 200
    bad = client.post("/api/video", data={"scramble": scr, "upload_id": uid, "start": "3", "end": "1"})
    assert bad.status_code == 422


def test_marked_solve_reads_only_that_part():
    from cubecam.vision.video import LEAD, TAIL, scan_video

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "solve.avi")
        render_video(path, "R U F", ["F'", "U'", "R'"], np.random.default_rng(1), tps=2.0, size=(480, 360))
        whole = scan_video(path, method="model")
        part = scan_video(path, method="model", start=2.0, end=2.6)
    assert len(part.motion) == len(whole.motion) and part.duration == whole.duration
    ts = [o.t for o in part.observations]
    assert ts and min(ts) >= 2.0 - LEAD - 0.05 and max(ts) <= 2.6 + TAIL + 0.05
    i0 = int((2.0 - LEAD) * part.fps)
    assert all(m == 0 for m in part.motion[: i0 - 1])  # never decoded
    # the same frames are read (seeking lands on the right frame); readings can differ a little
    # because the search area follows the cube from the first frame read
    whole_t = {o.t for o in whole.observations}
    assert all(t in whole_t for t in ts)
    seen = lambda obs: sum(sum(v[1]) for o in obs for v in o.faces.values())
    inside = [o for o in whole.observations if min(ts) <= o.t <= max(ts)]
    assert abs(seen(part.observations) - seen(inside)) <= 0.2 * seen(inside)


def test_hdr_video_is_tone_mapped_for_reading():
    from cubecam.vision.jobs import Picture, _picture, _quick_ways, _reading_filter

    assert "tonemap" not in _reading_filter(None)
    hlg = _reading_filter("arib-std-b67")
    assert "tin=arib-std-b67" in hlg and "tonemap=hable" in hlg and hlg.endswith("-2")
    # the copy that is only looked at is made on the graphics card if it can be, and turned upright
    ways = _quick_ways(Picture("arib-std-b67", turn=180, plain=True))
    assert len(ways) == 2 and "hflip,vflip" in ways[0][1] and ways[-1][0] == []
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "solve.avi")
        render_video(path, "R", ["R'"], np.random.default_rng(1), tps=2.0, size=(320, 240))
        assert _picture(path).hdr is None


def test_a_way_that_fails_is_followed_by_the_next():
    import cv2

    from cubecam.vision import jobs

    with tempfile.TemporaryDirectory() as d:
        path, out = os.path.join(d, "solve.avi"), os.path.join(d, "copy.mp4")
        render_video(path, "R", ["R'"], np.random.default_rng(1), tps=2.0, size=(320, 240))
        jobs._convert(path, out, [([], "nosuchfilter"), ([], "scale=160:-2")], ["-preset", "ultrafast"])
        cap = cv2.VideoCapture(out)
        assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 160
        cap.release()


def test_an_analysis_asked_for_early_waits_for_the_copy(monkeypatch):
    import threading
    import time

    from cubecam.vision import jobs

    go, read = threading.Event(), []

    def make(up):
        go.wait(5)
        up.preview, up.status = "copy.mp4", "ready"
        up.finished.set()

    monkeypatch.setattr(jobs, "_make_preview", make)
    monkeypatch.setattr(jobs, "guessed_result", lambda job, path: read.append(path) or {})
    up = jobs.prepare("original.mov")
    job = jobs.start(None, "R", upload_id=up.id)
    time.sleep(0.2)
    assert job.status == "preparing" and not read
    go.set()
    for _ in range(50):
        if job.status == "done":
            break
        time.sleep(0.05)
    assert job.status == "done" and read == ["copy.mp4"]


def test_colour_pick_prefers_the_references_that_fit_the_scramble():
    from cubecam.vision import tracker as T
    from cubecam.vision.video import Observation

    start = Cube(SOLVED_COLORS).move(parse("R U F")).s
    hexes = {k: "#%02x%02x%02x" % tuple(int(x) for x in v) for k, v in T.PROTOTYPES.items()}
    faces = {f: ([hexes[c] for c in start[9 * i: 9 * i + 9]], [True] * 9) for i, f in enumerate("URF")}
    obs = [Observation(0.1 * i, faces["F"][0], faces["F"][1], faces=faces) for i in range(10)]
    picked = T.colour_costs_picked(obs, False, start, merge=False)
    assert T._presolve_fit(picked, start) >= max(T._presolve_fit(T.colour_costs(obs, False, start, merge=False), start),
                                                 T._presolve_fit(T.colour_costs(obs, False, None, merge=False), start))
    assert T._presolve_fit(picked, start) > 0.9


def test_cube_finder_leaves_a_cube_picture_that_never_moves():
    import cv2

    import cubecam.tracking.detect as D
    from cubecam.vision.video import _small_gray, motion_map

    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "solve.avi")
        render_video(src, "R U F", ["F'", "U'", "R'"], np.random.default_rng(1), tps=2.0, size=(480, 360))
        cap = cv2.VideoCapture(src)
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
    # a wider picture: a still copy of the first frame on the left (like a colourful box on the
    # desk), the solve on the right
    wide = [np.hstack([frames[0], f]) for f in frames]
    change, prev = None, None
    for f in wide:
        g = _small_gray(f)
        if prev is not None:
            change = np.abs(g - prev).astype(np.float32) if change is None else change + np.abs(g - prev)
        prev = g
    mmap = motion_map(change, len(wide) - 1)
    assert mmap is not None
    on_picture = (240.0, 180.0, 300.0)  # the search area left on the still picture
    stuck = [D.find_stickers(f, on_picture)[3] for f in wide[60:110:5]]
    moved = [D.find_stickers(f, on_picture, mmap)[3] for f in wide[60:110:5]]
    assert all(h is not None and h[0] < 480 for h in stuck)  # without the map it stays on the picture
    assert all(h is None or h[0] > 480 for h in moved)  # with it, never on the picture...
    assert sum(h is not None for h in moved) >= len(moved) // 2  # ...and it finds the moving cube
    assert motion_map(None, 100) is None
    assert motion_map(np.full((90, 160), 0.5, np.float32) * 100, 100) is None  # noise only

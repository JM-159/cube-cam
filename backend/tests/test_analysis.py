import random

import pytest
from fastapi.testclient import TestClient

from cubecam.analysis.coach import analyze
from cubecam.analysis.example import example
from cubecam.analysis.parse import ParseError, parse_solution
from cubecam.analysis.phases import split
from cubecam.api.main import app
from cubecam.cube.model import Cube
from cubecam.cube.notation import fmt
from cubecam.cube.rotations import FACE_MOVES
from cubecam.solvers.cfop.solver import solve_cfop

client = TestClient(app)


def test_parse_times_comments_and_units():
    ms = parse_solution("x2 // hold\nR@120 U@340 R'@560")
    assert [m.move for m in ms] == ["x2", "R", "U", "R'"]
    assert ms[1].t == pytest.approx(0.12) and ms[0].t == pytest.approx(0.12)  # rotation takes next time
    s = parse_solution("R@0.5 U@0.75")
    assert s[1].t == 0.75
    assert parse_solution("R U R'")[0].t is None


def test_parse_errors():
    with pytest.raises(ParseError):
        parse_solution("R@0.5 U R'@1.0")  # a turn without time
    with pytest.raises(ParseError):
        parse_solution("R@1.0 U@0.5")  # time going down
    with pytest.raises(ParseError):
        parse_solution("R@abc")


def test_split_matches_solver_steps():
    rng = random.Random(8)
    for _ in range(25):
        c = Cube().move([rng.choice(FACE_MOVES) for _ in range(22)])
        sol = solve_cfop(c)
        ph = split(c, sol.moves)
        want, pos = [], 0
        for st in sol.steps:
            pos += len(st.moves)
            if st.phase in ("cross", "f2l") and not st.title.startswith("F2L: free"):
                want.append(pos)
        assert ph.solved and ph.cross_color == "W"
        assert [s.end for s in ph.segments if s.key in ("cross", "f2l")] == want


def test_xcross_detected():
    # undoing "D R U R' D'" finishes the cross and pairs on the same final move
    ph = split(Cube().move("D R U R' D'"), ["D", "R", "U'", "R'", "D'"])
    cross = next(s for s in ph.segments if s.key == "cross")
    assert "X" in cross.title and cross.slots


def test_example_report():
    ex = example()
    r = analyze(ex["scramble"], ex["solution"], ex["total_time"])
    s = r["summary"]
    assert s["solved"] and not r["errors"]
    assert 0 <= s["score"] <= 10 and len(s["score_parts"]) == 3
    titles = [p["title"] for p in r["phases"]]
    assert "OLL (2-look)" in titles and "PLL (2-look)" in titles
    keys = {t["key"] for t in r["tips"]}
    assert {"lookahead", "oll_full", "pll_full"} <= keys
    for p in r["phases"]:
        if p["alternative"]:
            assert p["alternative"]["verified"]
            if p["key"] == "f2l":
                assert p["alternative"]["move_count"] <= p["move_count"]
    assert len(r["top"]) == 3
    assert r["top"][0]["saves_s"] >= r["top"][1]["saves_s"] >= r["top"][2]["saves_s"]


def test_untimed_and_unsolved():
    c = Cube().move("F R U' L2 B D' R2 U F'")
    sol = solve_cfop(c)
    r = analyze("F R U' L2 B D' R2 U F'", fmt(sol.moves))
    assert r["summary"]["solved"] and r["summary"]["time"] is None
    assert len(r["summary"]["score_parts"]) == 1  # efficiency only
    # the solve time alone gives the turns per second
    t = analyze("F R U' L2 B D' R2 U F'", fmt(sol.moves), 20.0)["summary"]
    assert t["tps"] == round(t["moves"] / 20.0, 1) and [p["key"] for p in t["score_parts"]] == ["efficiency", "speed"]
    bad = analyze("F R U' L2 B D' R2 U F'", fmt(sol.moves[:-3]))
    assert not bad["summary"]["solved"] and bad["errors"] and bad["summary"]["score"] is None


def test_two_pairs_at_once_still_get_a_best_way():
    from cubecam.algs.library import default_library
    from cubecam.analysis.coach import _pairs_alt
    from cubecam.analysis.phases import status

    c = Cube().move("R U R' U' L' U' L U")
    pairs = [p for p in status(Cube(), "W").slots if p not in status(c, "W").slots]
    assert len(pairs) == 2
    alt = _pairs_alt(c, "W", pairs, default_library())
    assert status(c.move(alt["moves"]), "W").slots == status(Cube(), "W").slots


def test_api_analyze():
    ex = client.get("/api/analyze/example").json()
    assert "Example" in ex["note"]
    r = client.post("/api/analyze", json={"scramble": ex["scramble"], "solution": ex["solution"],
                                          "total_time": ex["total_time"]})
    assert r.status_code == 200 and r.json()["summary"]["solved"]
    r = client.post("/api/analyze", json={"scramble": "R U", "solution": "R@1 U"})
    assert r.status_code == 422 and r.json()["detail"]["errors"]


def test_pause_is_time_without_turning():
    # a turn takes about 0.2 s, so 0.3 s between two turn middles is no real pause...
    quick = analyze("R U", "U'@0.30 R'@0.60")
    assert quick["pauses"] == []
    # ...but 0.8 s is: 0.6 s with nothing turning, counted in the step it comes before
    slow = analyze("R U", "U'@0.30 R'@1.10")
    assert [p["gap"] for p in slow["pauses"]] == [0.6]
    step = next(p for p in slow["phases"] if p["start"] <= slow["pauses"][0]["index"] < p["end"])
    assert step["pause_time"] == 0.6 and step["pauses"] == 1


def test_history_saves_lists_opens_and_deletes(tmp_path, monkeypatch):
    from cubecam import history

    monkeypatch.setattr(history, "DB", str(tmp_path / "history.db"))
    body = {"scramble": "R U", "solution": "U'@0.30 R'@1.10", "total_time": None, "source": "typed"}
    saved = client.post("/api/history", json=body).json()
    assert saved["time"] == 1.1 and saved["moves"] == 2 and saved["pauses"] == 1 and saved["pause_time"] == 0.6
    listed = client.get("/api/history").json()["solves"]
    assert [s["id"] for s in listed] == [saved["id"]] and "solution" not in listed[0]
    assert client.get(f"/api/history/{saved['id']}").json()["solution"] == body["solution"]
    # unsolved moves are refused
    bad = client.post("/api/history", json={**body, "solution": "U'@0.30"})
    assert bad.status_code == 422
    assert client.delete(f"/api/history/{saved['id']}").status_code == 200
    assert client.get("/api/history").json()["solves"] == []
    assert client.get(f"/api/history/{saved['id']}").status_code == 404


def test_step_trends_use_the_typical_solve():
    from cubecam.history import trends

    def solve(i, pll, two_look):
        return {"time": 20.0 + (pll - 3.0), "splits": [
            {"title": "Cross", "key": "cross", "time": 2.0, "moves": 7, "pause_time": 0.3},
            *[{"title": f"F2L pair {k}", "key": "f2l", "time": 2.5 + (1.0 if k == 4 else 0.0), "moves": 8, "pause_time": 0.5 + (0.8 if k == 4 else 0)} for k in range(1, 5)],
            {"title": "OLL (2-look)" if two_look else "OLL", "key": "oll", "time": 3.0, "moves": 14, "pause_time": 0.6},
            {"title": "PLL", "key": "pll", "time": pll, "moves": 14, "pause_time": 0.5},
        ]}

    # newest first; one solve with a very slow PLL
    solves = [solve(0, 3.0, True), solve(1, 15.0, True), solve(2, 3.2, True), solve(3, 2.9, False)]
    t = trends(solves)
    pll = next(s for s in t["steps"] if s["key"] == "pll")
    assert pll["avg_time"] == 3.1  # the median: the one slow PLL doesn't count as typical
    oll = next(s for s in t["steps"] if s["key"] == "oll")
    assert oll["two_look"] == 3
    keys = [n["key"] for n in t["notes"]]
    assert "oll_2look" in keys and "pair" in keys
    assert trends(solves[:1]) is None  # needs at least two solves

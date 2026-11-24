from fastapi.testclient import TestClient

from cubecam.api.main import app
from cubecam.cube.model import SOLVED_COLORS, Cube
from cubecam.cube.notation import parse

client = TestClient(app)  # no lifespan: the two-phase tables are not loaded here


def test_from_scramble_and_validate():
    r = client.post("/api/cube/from-scramble", json={"scramble": "R U R' U'"})
    assert r.status_code == 200
    f = r.json()["facelets"]
    assert f == Cube().move("R U R' U'").s
    r = client.post("/api/cube/validate", json={"facelets": f})
    assert r.json()["valid"] is True


def test_bad_scramble():
    r = client.post("/api/cube/from-scramble", json={"scramble": "R Q"})
    assert r.status_code == 422


def test_cfop_route_and_setup_reproduces_cube():
    scr = "D2 B' R2 U F2 L' B D' R U2 F L2 D B2 R'"
    f = Cube().move(scr).s
    r = client.post("/api/solve/cfop", json={"facelets": f})
    assert r.status_code == 200, r.text
    d = r.json()
    assert Cube(f).move(d["moves"]).is_solved()
    # the player setup must reproduce the exact colours
    assert Cube(SOLVED_COLORS).move(parse(d["setup"])).s == f
    assert d["exact_colors"] is True
    assert {s["phase"] for s in d["steps"]} >= {"cross", "f2l"}


def test_cfop_route_rejects_invalid():
    bad = SOLVED_COLORS[:8] + "Y" + SOLVED_COLORS[9:]
    r = client.post("/api/solve/cfop", json={"facelets": bad})
    assert r.status_code == 422
    assert r.json()["detail"]["errors"]


def test_setup_for_rotated_cube():
    f = Cube().move("x y R U").s  # held in an unusual orientation
    d = client.post("/api/solve/cfop", json={"facelets": f}).json()
    assert Cube(SOLVED_COLORS).move(parse(d["setup"])).s == f


def test_random_scramble():
    s = client.get("/api/scramble/random").json()["scramble"]
    assert len(parse(s)) == 20


def test_algs():
    d = client.get("/api/algs").json()
    assert d["ok"] is True
    assert len(d["sets"]["OLL"]) == 57 and len(d["sets"]["PLL"]) == 21 and len(d["sets"]["F2L"]) == 41

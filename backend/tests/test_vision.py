"""Camera scan: grid finding, colour sharing-out, repairs and the API, on drawn test pictures."""

import random

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cubecam.api.main import app
from cubecam.cube.model import FACES, SOLVED_COLORS, Cube
from cubecam.cube.rotations import FACE_MOVES
from cubecam.vision.colors import _rotate_face, classify
from cubecam.vision.faces import read_face
from cubecam.vision.synth import render_face


def scrambled(seed: int) -> str:
    r = random.Random(seed)
    return Cube(SOLVED_COLORS).move([r.choice(FACE_MOVES) for _ in range(25)]).s


def read_cube(s: str, rng, photo=False, turn: dict[str, int] | None = None) -> dict[str, list[str]]:
    out = {}
    for fi, f in enumerate(FACES):
        letters = list(s[fi * 9 : fi * 9 + 9])
        if turn and f in turn:
            letters = _rotate_face(letters, turn[f])
        r = read_face(render_face("".join(letters), rng, photo=photo), guide=not photo)
        assert r is not None and r.grid_found
        out[f] = r.colors
    return out


@pytest.mark.parametrize("photo", [False, True])
def test_grid_is_found_and_cells_line_up(photo):
    rng = np.random.default_rng(5)
    for _ in range(15):
        r = read_face(render_face("WYGBROWYG", rng, photo=photo), guide=not photo)
        assert r is not None and r.grid_found
        assert len(r.colors) == 9 and len(r.cells) == 9
        # cells go left to right, top to bottom
        xs = [np.mean([p[0] for p in c]) for c in r.cells]
        ys = [np.mean([p[1] for p in c]) for c in r.cells]
        assert xs[0] < xs[1] < xs[2] and ys[0] < ys[3] < ys[6]


def test_guide_falls_back_and_photo_without_cube_is_refused():
    blank = np.full((400, 400, 3), 120, np.uint8)
    r = read_face(blank, guide=True)
    assert r is not None and not r.grid_found and r.warnings
    assert read_face(blank, guide=False) is None


@pytest.mark.parametrize("seed", range(8))
def test_whole_cube_is_read_exactly(seed):
    s = scrambled(seed)
    res = classify(read_cube(s, np.random.default_rng(seed), photo=seed % 2 == 1))
    assert res.complete and res.valid
    assert res.facelets == s


def test_face_held_a_quarter_turn_off_is_turned_back():
    s = scrambled(42)
    res = classify(read_cube(s, np.random.default_rng(42), turn={"U": 1}))
    assert res.valid and res.facelets == s
    assert res.repaired and any("white face" in n for n in res.notes)


def test_partial_scan_gives_a_preview():
    s = scrambled(3)
    faces = read_cube(s, np.random.default_rng(3))
    res = classify({"F": faces["F"], "R": faces["R"]})
    assert not res.complete and res.valid is None
    assert res.facelets[18:27] == s[18:27] or sum(a != b for a, b in zip(res.facelets[18:27], s[18:27])) <= 1
    assert res.facelets[:9] == "?" * 9


def test_wrong_face_shown_is_noticed():
    s = scrambled(4)
    faces = read_cube(s, np.random.default_rng(4))
    faces["F"], faces["B"] = faces["B"], faces["F"]  # showed blue when asked for green
    res = classify(faces)
    assert any("green face" in n for n in res.notes)


client = TestClient(app)


def test_scan_api():
    rng = np.random.default_rng(9)
    s = scrambled(9)
    faces = {}
    for fi, f in enumerate(FACES):
        ok, png = cv2.imencode(".png", render_face(s[fi * 9 : fi * 9 + 9], rng))
        r = client.post("/api/scan/face", files={"image": ("f.png", png.tobytes(), "image/png")}, data={"mode": "guide"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["grid_found"] and len(body["colors"]) == 9
        faces[f] = body["colors"]
    r = client.post("/api/scan/classify", json={"faces": faces})
    assert r.status_code == 200
    assert r.json()["facelets"] == s and r.json()["valid"]

    r = client.post("/api/scan/face", files={"image": ("x.png", b"not a picture", "image/png")})
    assert r.status_code == 422
    r = client.post("/api/scan/classify", json={"faces": {"U": ["red"] * 9}})
    assert r.status_code == 422

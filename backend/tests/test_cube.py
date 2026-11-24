import random

import pytest

from cubecam.cube.model import (
    SOLVED_COLORS,
    SOLVED_RELATIVE,
    Cube,
    cubies,
    from_cubies,
    move_perm,
    seq_perm,
    IDENTITY,
)
from cubecam.cube.notation import invert, mirror_lr, parse, simplify
from cubecam.cube.validate import validate

ALL_BASES = ["U", "D", "L", "R", "F", "B", "M", "E", "S", "Rw", "Lw", "Uw", "Dw", "Fw", "Bw", "x", "y", "z"]
FACE_MOVES = [f + s for f in "URFDLB" for s in ("", "'", "2")]


@pytest.mark.parametrize("base", ALL_BASES)
def test_quarter_turn_has_order_four(base):
    assert seq_perm([base] * 4) == IDENTITY
    assert seq_perm([base]) != IDENTITY
    assert seq_perm([base, base + "'"]) == IDENTITY


def test_sexy_move_order_six():
    assert seq_perm(parse("R U R' U'") * 6) == IDENTITY
    assert seq_perm(parse("R U R' U'") * 3) != IDENTITY


def test_known_move_effects():
    c = Cube().move("R")
    # R moves the front column of stickers up onto U
    assert c.s[2] == "G" and c.s[5] == "G" and c.s[8] == "G"  # U3,U6,U9 now green
    c = Cube().move("U")
    # U moves the front top row to the left face
    assert c.s[36:39] == "GGG"  # L1..L3
    c = Cube().move("F")
    # F moves the U bottom row onto R left column
    assert c.s[9] == "W" and c.s[12] == "W" and c.s[15] == "W"


def test_wide_and_rotation_identities():
    assert seq_perm(parse("r")) == seq_perm(parse("R M'"))
    assert seq_perm(parse("x")) == seq_perm(parse("R M' L'"))
    assert seq_perm(parse("y")) == seq_perm(parse("U E' D'"))
    assert seq_perm(parse("z")) == seq_perm(parse("F S B'"))


def test_relative_ignores_rotation():
    for rot in ["x", "y", "z", "x2 y", "z' y2"]:
        assert Cube().move(rot).relative() == SOLVED_RELATIVE
        assert Cube().move(rot).is_solved()


def test_parse_variants():
    assert parse("R U R' U'") == ["R", "U", "R'", "U'"]
    assert parse("(R U2' R') r Rw2 x’") == ["R", "U2", "R'", "r", "Rw2", "x'"]
    assert parse("R3 U4") == ["R'"]
    with pytest.raises(ValueError):
        parse("R Q")


def test_invert_and_simplify():
    alg = parse("R U R' U' r2 M' y")
    c = Cube().move(alg).move(invert(alg))
    assert c.s == SOLVED_COLORS
    assert simplify(parse("R R")) == ["R2"]
    assert simplify(parse("U U'")) == []
    assert simplify(parse("R L R")) == ["R2", "L"]
    assert simplify(parse("U R R' U")) == ["U2"]


def test_mirror():
    # mirror of a mirror is the original; mirror of a solving alg still returns to solved
    alg = parse("R U R' U R U2 R'")
    assert mirror_lr(mirror_lr(alg)) == alg
    assert mirror_lr(parse("R U R'")) == parse("L' U' L")
    m = parse("M2 U M U2 M' U M2")
    assert Cube().move(mirror_lr(m)).move(invert(mirror_lr(m))).is_solved()


def test_cubie_roundtrip_random():
    rng = random.Random(1)
    for _ in range(200):
        c = Cube().move([rng.choice(FACE_MOVES) for _ in range(25)])
        rel = c.relative()
        assert from_cubies(*cubies(rel)) == rel


def test_validate_good_cubes():
    rng = random.Random(2)
    assert validate(SOLVED_COLORS).valid
    for _ in range(100):
        c = Cube().move([rng.choice(FACE_MOVES) for _ in range(25)])
        assert validate(c.s).valid
    # validation is orientation independent
    assert validate(Cube().move("x y2 R U").s).valid


def _swap(s, i, j):
    s = list(s)
    s[i], s[j] = s[j], s[i]
    return "".join(s)


def test_validate_flipped_edge():
    # flip the UF edge: U8 <-> F2
    r = validate(_swap(SOLVED_COLORS, 7, 19))
    assert not r.valid and any("flipped" in e for e in r.errors)


def test_validate_twisted_corner():
    # twist URF corner: U9 -> R1 -> F3 -> U9
    s = list(SOLVED_COLORS)
    s[8], s[9], s[20] = s[20], s[8], s[9]
    r = validate("".join(s))
    assert not r.valid and any("twisted" in e for e in r.errors)


def test_validate_swapped_edges():
    rel = list(SOLVED_RELATIVE)
    cp, co, ep, eo = cubies(SOLVED_RELATIVE)
    ep[0], ep[1] = ep[1], ep[0]
    bad = from_cubies(cp, co, ep, eo)
    from cubecam.cube.model import to_colors

    r = validate(to_colors(bad))
    assert not r.valid and any("swapped" in e for e in r.errors)


def test_validate_wrong_counts():
    s = "W" + SOLVED_COLORS[1:9] + "W" + SOLVED_COLORS[10:]  # R1 painted white
    r = validate(s)
    assert not r.valid and any("10 white" in e for e in r.errors)


def test_validate_impossible_piece():
    # swap the white sticker of URF with the yellow sticker of DFR: colour counts stay 9 each,
    # but both corners now show their colours in a mirrored (impossible) order
    r = validate(_swap(SOLVED_COLORS, 8, 29))
    assert not r.valid
    assert any("impossible" in e for e in r.errors)
    assert r.bad_stickers

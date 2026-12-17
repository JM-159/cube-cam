"""Case pictures: every algorithm listed next to a picture must solve the pictured case."""

import pytest

from cubecam.algs.library import default_library
from cubecam.algs.pictures import _before, _last_layer_turns, _mask, pictures
from cubecam.algs.sets import ORDER
from cubecam.cube.notation import parse


@pytest.mark.parametrize("name", ORDER)
def test_every_line_solves_its_picture(name):
    lib = default_library()
    for case, row in zip(lib.cases[name], pictures(lib)[name], strict=True):
        same = _last_layer_turns(name, row["picture"])
        assert len(row["lines"]) == len(case.algs)
        for line in row["lines"]:
            moves = parse(line["turn"]) + parse(line["moves"])
            assert _mask(name, _before(moves)) in same, f"{case.id}: {line}"
        assert row["lines"][case.preferred]["turn"] == ""


@pytest.mark.parametrize("name", ORDER)
def test_pictures_tell_cases_apart(name):
    lib = default_library()
    pics = [r["picture"] for r in pictures(lib)[name]]
    assert len(set(pics)) == len(pics)


def test_known_pictures():
    lib = default_library()
    by_id = {c.id: r["picture"] for n in ("OLL", "PLL") for c, r in zip(lib.cases[n], pictures(lib)[n])}
    assert by_id["OLL 1"][:9] == "----U----"  # a dot: only the centre is right
    # T-perm moves four pieces, and swaps two corners on the right
    assert by_id["T"][:9] == "U" * 9
    assert sum(by_id["T"][i] != f for i, f in zip((9, 10, 11, 18, 19, 20, 36, 37, 38, 45, 46, 47), "RRRFFFLLLBBB")) == 6

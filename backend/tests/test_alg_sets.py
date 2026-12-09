import json

import pytest

from cubecam.algs import fluency, sets
from cubecam.algs.check import check_extra
from cubecam.algs.library import GENERATED_DIR, _load_set, default_library

SUNE = "R U R' U R U2 R'"
T_PERM = "R U R' U' R' F R2 U' R' U' R U R' F'"
OLL_45 = "F R U R' U' F'"


def start(name, alg):
    return sets.classify(name, sets.start_state(name, alg))


def test_classify_known_algorithms():
    assert start("COLL", SUNE) is not None
    assert start("ZBLL", SUNE) is not None
    assert start("COLL", T_PERM) is not None  # corners swapped, already oriented
    assert start("ZBLL", T_PERM) is None  # oriented corners: that's a PLL
    assert start("PLL", T_PERM) is not None
    assert start("COLL", OLL_45) is None  # flips edges
    assert start("OLLCP", OLL_45) is not None
    assert start("WV", "R U' R'") == (0, 0, 0, 0)
    assert start("SV", "R U R'") == (0, 0, 0, 0)
    assert start("WV", "R U R'") is None  # not a Winter Variation insert
    assert start("AF2L", "R' U R") is not None
    assert start("F2L", "R' U R") is None


def test_same_case_up_to_auf():
    assert start("ZBLL", SUNE) == start("ZBLL", "U " + SUNE + " U2")


@pytest.mark.parametrize("name", [n for n in sets.ORDER if n not in ("F2L", "OLL", "PLL")])
def test_generated_sets_are_complete_and_correct(name):
    path = GENERATED_DIR / f"{name.lower()}.json"
    if not path.exists():
        pytest.skip("not generated")
    cases = _load_set(name, path)
    assert check_extra(name, cases) == []
    assert len(cases) == sets.INFO[name][2]
    for c in cases:  # most fluent first
        scores = [fluency.score(a) for a in c.algs]
        assert scores == sorted(scores), c.id


@pytest.mark.parametrize("name", ["F2L", "OLL", "PLL"])
def test_generated_alternatives_solve_their_case(name):
    path = GENERATED_DIR / f"{name.lower()}.json"
    if not path.exists():
        pytest.skip("not generated")
    lib = default_library()
    known = {c.id: {sets.classify(name, sets.start_state(name, a)) for a in c.algs} for c in lib.cases[name]}
    for c in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        for a in c["algs"]:
            assert start(name, a) in known[c["id"]], (c["id"], a)


def test_fluency_prefers_home_grip():
    assert fluency.score("R U R' U'") < fluency.score("F U F' U'") < fluency.score("B U B' U'")


def test_supabase_fetch_reads_every_page(monkeypatch):
    """The REST API caps a response at 1000 rows; the fetch must keep asking until a short page."""
    from cubecam.algs import remote

    total = 2 * remote.PAGE + 7
    asked = []

    class Resp:
        def __init__(self, rows):
            self.body = json.dumps(rows).encode()

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        q = dict(p.split("=", 1) for p in req.full_url.split("?", 1)[1].split("&"))
        start, n = int(q["offset"]), int(q["limit"])
        asked.append(start)
        return Resp([{"i": i} for i in range(start, min(start + n, total))])

    monkeypatch.setattr(remote.urllib.request, "urlopen", fake_urlopen)
    rows = remote._fetch("https://example.invalid", "key")
    assert [r["i"] for r in rows] == list(range(total))
    assert asked == [0, remote.PAGE, 2 * remote.PAGE]

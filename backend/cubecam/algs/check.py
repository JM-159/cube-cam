"""Check the algorithm library: coverage of every case + invalid algorithms.

    python -m cubecam.algs.check              # report
    python -m cubecam.algs.check --fill-f2l   # also group F2L algs into cases and fill gaps

Coverage is measured against *every* possible position:
  F2L: 149 positions of one pair (41 cases x AUF)      -> 41 cases
  OLL: 216 orientation states of the last layer        -> 57 cases (+ solved)
  PLL: 288 permutation states of the last layer        -> 21 cases (+ solved)

The other sets (Advanced F2L, COLL, WV, SV, VLS, OLLCP, ZBLL) are checked algorithm by
algorithm with ``sets.classify``: each must start from a state of its set (e.g. a COLL keeps F2L
and the edge orientation), every algorithm of a case must solve the same case, no two cases may
be the same, and the set must have all its cases.
"""

from __future__ import annotations

import itertools
import json
import sys

from ..cube.model import SOLVED_RELATIVE, Cube, from_cubies
from ..cube.notation import fmt, parse, simplify
from .library import (
    AUFS,
    DATA_DIR,
    _load_set,
    build,
    f2l_solved,
    ll_oriented,
    oll_key,
    pair_key,
    pll_key,
    slot_solved,
)


def _ident():
    return list(range(8)), [0] * 8, list(range(12)), [0] * 12


def f2l_states():
    """All placements of the FR pair (corner in U or FR, edge in U or FR), rest solved."""
    for pc, oc, pe, oe in itertools.product([0, 1, 2, 3, 4], range(3), [0, 1, 2, 3, 8], range(2)):
        cp, co, ep, eo = _ident()
        cp[pc], cp[4] = cp[4], cp[pc]
        co[pc] = oc
        if pc != 4:
            co[4] = (-oc) % 3
        else:
            co[0] = (-oc) % 3
        ep[pe], ep[8] = ep[8], ep[pe]
        eo[pe] = oe
        if pe != 8:
            eo[8] = oe
        else:
            eo[0] = oe
        if (pc != 4) != (pe != 8):  # fix parity with two U edges not involved
            a, b = [q for q in range(4) if q != pe][:2]
            ep[a], ep[b] = ep[b], ep[a]
        rel = from_cubies(cp, co, ep, eo)
        if not slot_solved(rel, "FR"):
            yield rel


def oll_states():
    for co4 in itertools.product(range(3), repeat=4):
        if sum(co4) % 3:
            continue
        for eo4 in itertools.product(range(2), repeat=4):
            if sum(eo4) % 2:
                continue
            cp, co, ep, eo = _ident()
            co[:4] = co4
            eo[:4] = eo4
            yield from_cubies(cp, co, ep, eo)


def _parity(p):
    return sum(1 for i in range(len(p)) for j in range(i + 1, len(p)) if p[i] > p[j]) % 2


def pll_states():
    for c4 in itertools.permutations(range(4)):
        for e4 in itertools.permutations(range(4)):
            if _parity(c4) != _parity(e4):
                continue
            cp, co, ep, eo = _ident()
            cp[:4] = c4
            ep[:4] = e4
            yield from_cubies(cp, co, ep, eo)


def _auf_class(rel: str, keyfn):
    """Canonical id of a state up to a pre-AUF."""
    c = Cube(rel)
    return min(keyfn(c.move(a).relative() if a else rel) for a in AUFS)


_SIDE_CYCLE = "FLBR"  # a U turn moves F -> L -> B -> R


def _relabel(key: str, shift: int) -> str:
    m = {f: _SIDE_CYCLE[(_SIDE_CYCLE.index(f) + shift) % 4] for f in _SIDE_CYCLE}
    m["U"] = "U"
    return "".join(m[ch] for ch in key)


def _pll_canon(rel: str):
    """Canonical id of a PLL state up to pre-AUF (turning the layer) and post-AUF (relabelling)."""
    c = Cube(rel)
    out = []
    for a in AUFS:
        k = pll_key((c.move(a) if a else c).relative())
        out += [_relabel(k, sh) for sh in range(4)]
    return min(out)


def check_extra(name: str, cases) -> list[str]:
    """Problems with a set checked by ``sets.classify`` (empty when every algorithm is right)."""
    from . import sets

    problems, seen = [], {}
    for c in cases:
        keys = set()
        for a in c.algs:
            key = sets.classify(name, sets.start_state(name, a))
            if key is None:
                problems.append(f"{c.id}: '{fmt(a)}' is not a {sets.INFO[name][0]} algorithm")
            else:
                keys.add(key)
        if len(keys) > 1:
            problems.append(f"{c.id}: its algorithms solve {len(keys)} different cases")
        for k in keys:
            if k in seen and seen[k] != c.id:
                problems.append(f"{c.id} and {seen[k]} are the same case")
            seen.setdefault(k, c.id)
    want = sets.INFO[name][2]
    if len(seen) != want:
        problems.append(f"{len(seen)} of {want} cases")
    return problems


def report(lib):
    ok = not lib.problems and not any(lib.checks.values())
    out = []

    # F2L
    f2l_cls = lambda r: _auf_class(r, lambda x: pair_key(x, "FR"))  # noqa: E731
    states = list(f2l_states())
    missing_f2l, classes, covered = {}, set(), 0
    for rel in states:
        cls = f2l_cls(rel)
        classes.add(cls)
        if pair_key(rel, "FR") in lib.f2l["FR"]:
            covered += 1
        else:
            missing_f2l.setdefault(cls, rel)
    out.append(f"F2L: {len(classes) - len(missing_f2l)}/{len(classes)} cases covered "
               f"({covered}/{len(states)} positions)")

    # OLL
    missing_oll, classes, ids_by_class = {}, set(), {}
    for rel in oll_states():
        if ll_oriented(rel):
            continue
        cls = _auf_class(rel, oll_key)
        classes.add(cls)
        e = lib.oll.get(oll_key(rel))
        if e is None:
            missing_oll.setdefault(cls, rel)
        else:
            ids_by_class.setdefault(cls, set()).add(e.case.id)
    out.append(f"OLL: {len(classes) - len(missing_oll)}/{len(classes)} cases covered")

    # PLL
    solved_canon = _pll_canon(SOLVED_RELATIVE)
    missing_pll, classes, pll_ids = {}, set(), {}
    for rel in pll_states():
        cls = _pll_canon(rel)
        if cls == solved_canon:
            continue
        classes.add(cls)
        e = lib.pll.get(pll_key(rel))
        if e is None:
            missing_pll.setdefault(cls, rel)
        else:
            pll_ids.setdefault(cls, set()).add(e.case.id)
    out.append(f"PLL: {len(classes) - len(missing_pll)}/{len(classes)} cases covered")

    from .sets import INFO, ORDER

    for name in ORDER:
        if name in lib.checks:
            cases = lib.cases.get(name, [])
            n_algs = sum(len(c.algs) for c in cases)
            bad = lib.checks[name]
            out.append(f"{INFO[name][0]}: {len(cases)}/{INFO[name][2]} cases, {n_algs} algorithms "
                       + ("checked" if not bad else f"with {len(bad)} problems"))

    # The same case recognised under two different ids usually means one alg is wrong.
    dup = [f"OLL ids {sorted(i)} solve the same case" for i in ids_by_class.values() if len(i) > 1]
    dup += [f"PLL ids {sorted(i)} solve the same case" for i in pll_ids.values() if len(i) > 1]
    # Case ids that never got used (their alg solves a case already taken by a preferred alg)
    for name, used in (("OLL", ids_by_class), ("PLL", pll_ids)):
        all_ids = {c.id for c in lib.cases.get(name, [])}
        hit = set().union(*used.values()) if used else set()
        for cid in sorted(all_ids - hit):
            dup.append(f"{name} id {cid} is never used (its algorithm solves a case another id covers)")

    if lib.problems or any(lib.checks.values()):
        out.append("Problems:")
        out += ["  - " + p for p in lib.problems]
        out += [f"  - {name} {p}" for name, ps in lib.checks.items() for p in ps]
    if dup:
        ok = False
        out.append("Duplicates / unused:")
        out += ["  - " + d for d in dup]
    if missing_f2l or missing_oll or missing_pll:
        ok = False
    return ok, out, missing_f2l, missing_oll, missing_pll


def fill_f2l(lib, path=None):
    """Group the F2L algorithms into one entry per case, add search results for gaps, write JSON."""
    from ..solvers.cfop.f2l import search_pair

    path = path or DATA_DIR / "f2l.json"
    cases = _load_set("F2L", path)
    # classify every alg by the case class it solves
    by_class: dict = {}
    for c in cases:
        for a in c.algs:
            from .library import _f2l_alg_ok, invert

            if c.slot != "FR" or _f2l_alg_ok(a, "FR"):
                continue
            x = Cube(SOLVED_RELATIVE).move(invert(a)).relative()
            cls = _auf_class(x, lambda r: pair_key(r, "FR"))
            d = by_class.setdefault(cls, {"algs": [], "rep": x, "generated": True})
            # a case counts as generated only while it has no standard algorithm
            d["generated"] = d["generated"] and c.source == "generated"
            a = simplify(a)
            if a not in d["algs"]:
                d["algs"].append(a)
    # gaps
    for rel in f2l_states():
        cls = _auf_class(rel, lambda r: pair_key(r, "FR"))
        if cls in by_class:
            continue
        sol = search_pair(Cube(rel), "FR")
        if sol is None:
            raise RuntimeError(f"no search solution for {cls}")
        by_class[cls] = {"algs": [sol], "rep": rel, "generated": True}

    def category(rel):
        fc, fe = pair_key(rel, "FR")
        corner_in_slot = fc in (29, 26, 15)  # D3, F9, R7
        edge_in_slot = fe in (23, 12)  # F6, R4
        if not corner_in_slot and not edge_in_slot:
            return 0, "Both pieces in the top layer"
        if not corner_in_slot:
            return 1, "Corner in top, edge in slot"
        if not edge_in_slot:
            return 2, "Corner in slot, edge in top"
        return 3, "Both pieces in the slot"

    items = []
    for cls, d in by_class.items():
        d["algs"].sort(key=lambda a: (len(a), a))
        rank, group = category(d["rep"])
        items.append((rank, len(d["algs"][0]), group, d))
    items.sort(key=lambda t: (t[0], t[1], fmt(t[3]["algs"][0])))
    out_cases = []
    for i, (_, _, group, d) in enumerate(items, 1):
        out_cases.append({
            "id": f"F2L {i}",
            "name": group.split(",")[0] + f" #{i}",
            "group": group,
            "slot": "FR",
            "algs": [fmt(a) for a in d["algs"]],
            "preferred": 0,
            **({"source": "generated"} if d.get("generated") else {}),
        })
    data = {
        "set": "F2L",
        "description": (
            "First two layers: algorithms for the front-right (FR) slot. Standard public algorithms; "
            "cases marked source=generated were found by search. Replace with your own. Left slots use "
            "automatic mirrors; recognition is generated from the algorithms."
        ),
        "cases": out_cases,
    }
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return len(out_cases), sum(1 for c in out_cases if c.get("source") == "generated")


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    from .library import reload

    lib = reload()
    if "--fill-f2l" in argv:
        n, g = fill_f2l(lib)
        print(f"F2L normalised: {n} cases ({g} generated by search)")
        lib = reload()
    ok, lines, *_ = report(lib)
    print("\n".join(lines))
    print("OK" if ok else "NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

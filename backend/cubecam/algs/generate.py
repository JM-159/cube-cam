"""Generate algorithm sets by search, most fluent first.

    python -m cubecam.algs.generate            # writes data/generated/*.json
    python -m cubecam.algs.generate --quick    # smaller search, for trying things out

For each set we search sequences in comfortable faces (see ``CONFIGS``) with the
meet-in-the-middle search in ``search.py``, sort every algorithm found into its case with
``sets.classify`` and keep the most fluent few per case (``fluency.score``).  OLL and PLL keep
their existing cases and ids (from the library); the new algorithms are offered as alternatives.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..cube.model import SOLVED_RELATIVE
from ..cube.notation import fmt, invert, parse, simplify
from . import fluency, search, sets
from .library import DATA_DIR, SLOTS, pair_key

OUT_DIR = DATA_DIR / "generated"
SOLVED_ARR = np.frombuffer(SOLVED_RELATIVE.encode(), dtype=np.uint8)

# faces and half-depth (algorithms up to twice as long)
CONFIGS = {
    "LL": [("RU", 13), ("RUF", 8), ("RUD", 8), ("RUL", 8), ("RUFD", 6)],
    "F2L": [("RU", 8), ("RUF", 6), ("RUD", 6), ("RUL", 6)],
    "AF2L": [("RU", 8), ("RUB", 6), ("RUD", 6), ("RUF", 6), ("RUL", 6)],
}
QUICK = {
    "LL": [("RU", 9), ("RUF", 6), ("RUD", 6)],
    "F2L": [("RU", 6), ("RUF", 5)],
    "AF2L": [("RU", 6), ("RUB", 5)],
}
PER_CASE = {"OLL": 2, "PLL": 2, "F2L": 3, "AF2L": 3, "COLL": 3, "WV": 3, "SV": 3, "VLS": 2, "OLLCP": 2, "ZBLL": 2}


def harvest(configs, keep, start: str = "", slack: int = 2, cap: int = 24, log=print) -> dict[str, dict[str, float]]:
    """{start state: {algorithm: fluency}} for every algorithm found that keeps ``keep``.

    With ``start`` (an insert such as "R U' R'"), the algorithms X are those where
    inverse(start) + X keeps ``keep``; the state key is then the state *after* the insert."""
    found: dict[str, dict[str, float]] = defaultdict(dict)
    start_moves = invert(parse(start)) if start else None
    for faces, depth in configs:
        t = time.time()
        b = search.enumerate_half(faces, depth)
        a = search.enumerate_half(faces, depth, no_first="", start_moves=start_moves) if start else b
        ii, jj = search.matches(a, b, keep)
        face_a = np.array([ord(m[0]) for m in a.moves] + [0])
        face_b = np.array([ord(m[0]) for m in b.moves] + [1])
        la, lb = a.last[ii].astype(int), b.last[jj].astype(int)
        ok = face_a[la] != face_b[lb]  # same face at the join: a shorter algorithm exists
        ii, jj = ii[ok], jj[ok]
        length = a.depth[ii].astype(int) + b.depth[jj].astype(int)
        inv_b = search.inverse_loc(b)
        hashes, reps = [], {}
        w = np.random.default_rng(3).integers(1, 2**63, size=54, dtype=np.uint64)
        for s in range(0, len(ii), 400_000):
            ci, cj = ii[s:s + 400_000], jj[s:s + 400_000]
            final = inv_b[cj[:, None], a.loc[ci].astype(np.intp)]
            rows = SOLVED_ARR[final]
            h = (rows.astype(np.uint64) * w).sum(axis=1, dtype=np.uint64)
            hashes.append(h)
            _, first = np.unique(h, return_index=True)
            for k in first:
                reps.setdefault(int(h[k]), rows[k].tobytes().decode())
        if not hashes:
            continue
        h = np.concatenate(hashes)
        order = np.lexsort((length, h))
        hs, ls = h[order], length[order]
        new_group = np.r_[True, hs[1:] != hs[:-1]]
        gid = np.cumsum(new_group) - 1
        gmin = ls[new_group][gid]
        rank = np.arange(len(order)) - np.flatnonzero(new_group)[gid]
        sel = order[(ls <= gmin + slack) & (rank < cap)]
        for k in sel.tolist():
            i, j = int(ii[k]), int(jj[k])
            moves = simplify(search.join(a, i, b, j))
            if not moves or moves[-1][0] == "U":  # a U turn at the end changes nothing that matters
                continue
            if not start and moves[0][0] == "U":  # ...and at the start it's just an AUF
                continue
            alg = fmt(moves)
            state = reps[int(h[k])]
            d = found[state]
            if alg not in d:
                d[alg] = fluency.score(alg)
        log(f"  {faces} depth {depth}: {len(a.loc):,} sequences, {len(ii):,} matches, "
            f"{len(found):,} states so far ({time.time() - t:.0f}s)")
    return found


REP: dict = {}  # (set, case key) -> one state of that case


def bucket(found: dict[str, dict[str, float]], names: list[str]) -> dict[str, dict]:
    """{set: {case key: {algorithm: fluency}}}; remembers one state per case in REP."""
    out = {n: defaultdict(dict) for n in names}
    for state, algs in found.items():
        for n in names:
            key = sets.classify(n, state)
            if key is not None:
                out[n][key].update(algs)
                REP.setdefault((n, key), state)
    return out


def ranked(algs: dict[str, float], n: int, skip=()) -> list[str]:
    items = sorted(algs.items(), key=lambda kv: (kv[1], len(parse(kv[0])), kv[0]))
    return [a for a, _ in items if a not in skip][:n]


# --- naming ------------------------------------------------------------------------------

_OCLL = {"OLL 21": "H", "OLL 22": "Pi", "OLL 23": "U", "OLL 24": "T", "OLL 25": "L", "OLL 26": "AS", "OLL 27": "S"}
_OCLL_ORDER = ["T", "U", "L", "H", "Pi", "S", "AS", "O"]


def _known(lib, name: str) -> dict:
    """Case key -> case id for a set the library already has (OLL, PLL, F2L)."""
    out = {}
    for c in lib.cases.get(name, []):
        for a in c.algs:
            k = sets.classify(name, sets.start_state(name, a))
            if k is not None:
                out.setdefault(k, c)
    return out


def _oll_id(oll_cases: dict, rel: str) -> str:
    return oll_cases[sets.classify("OLL", rel)].id


def _case(id_, name, group, algs, **extra):
    return {"id": id_, "name": name, "group": group, "algs": algs, "preferred": 0, "source": "generated", **extra}


def _slot_group(rel: str, slot: str) -> tuple[int, str]:
    from ..cube.model import CORNER_FACELETS, EDGE_FACELETS

    c, e, _ = SLOTS[slot]
    fc, fe = pair_key(rel, slot)
    corner_in = fc in CORNER_FACELETS[c]
    edge_in = fe in EDGE_FACELETS[e]
    if not corner_in and not edge_in:
        return 0, "Both pieces in the top layer"
    if not corner_in:
        return 1, "Corner in top, edge in slot"
    if not edge_in:
        return 2, "Corner in slot, edge in top"
    return 3, "Both pieces in the slot"


def build_sets(quick: bool = False, log=print) -> dict[str, dict]:
    from .library import reload

    lib = reload()
    cfg = QUICK if quick else CONFIGS
    result: dict[str, dict] = {}
    missing: dict[str, int] = {}

    # last layer: one search feeds OLL, PLL, COLL, ZBLL and OLLCP
    log("Last-layer algorithms")
    ll = harvest(cfg["LL"], sets.keep_stickers("OLL"), log=log)
    b = bucket(ll, ["OLL", "PLL", "COLL", "ZBLL", "OLLCP"])
    oll_known, pll_known = _known(lib, "OLL"), _known(lib, "PLL")

    for name, known in (("OLL", oll_known), ("PLL", pll_known)):
        extra = []
        for key, case in known.items():
            have = {fmt(a) for a in case.algs}
            algs = ranked(b[name].get(key, {}), PER_CASE[name], skip=have)
            if algs:
                extra.append({"id": case.id, "name": case.name, "group": case.group, "algs": algs})
        result[name] = {"set": name, "alternatives": True, "cases": extra}

    # COLL: shape from the OLL case, numbered by fluency within the shape
    shape_cases = defaultdict(list)
    for key, algs in b["COLL"].items():
        rel = REP[("COLL", key)]
        oid = _oll_id(oll_known, rel) if not sets.corners_oriented(rel) else None
        shape = _OCLL.get(oid, "O") if oid else "O"
        shape_cases[shape].append((ranked(algs, PER_CASE["COLL"]), key))
    coll_name = {}
    cases = []
    for shape in _OCLL_ORDER:
        items = sorted(shape_cases.get(shape, []), key=lambda t: (fluency.score(t[0][0]), t[0][0]))
        for n, (algs, key) in enumerate(items, 1):
            cid = f"{shape} {n}"
            coll_name[key] = cid
            cases.append(_case(cid, cid, shape if shape != "O" else "O (corners oriented)", algs))
    result["COLL"] = {"set": "COLL", "cases": cases}

    # ZBLL: shape, then COLL case, then fluency
    zb = defaultdict(list)
    for key, algs in b["ZBLL"].items():
        rel = REP[("ZBLL", key)]
        shape = _OCLL[_oll_id(oll_known, rel)]
        coll = coll_name.get(sets.classify("COLL", rel), "?")
        zb[shape].append((coll, ranked(algs, PER_CASE["ZBLL"])))
    cases = []
    for shape in _OCLL_ORDER:
        items = sorted(zb.get(shape, []), key=lambda t: (int(t[0].split()[-1]) if t[0][-1].isdigit() else 99,
                                                          fluency.score(t[1][0]), t[1][0]))
        for n, (coll, algs) in enumerate(items, 1):
            cases.append(_case(f"ZBLL {shape} {n}", f"{shape} {n} (COLL {coll})", shape, algs))
    result["ZBLL"] = {"set": "ZBLL", "cases": cases}

    # OLLCP: grouped by OLL case
    oc = defaultdict(list)
    for key, algs in b["OLLCP"].items():
        rel = REP[("OLLCP", key)]
        oc[oll_known[sets.classify("OLL", rel)].id].append(ranked(algs, PER_CASE["OLLCP"]))
    cases = []
    for oll_case in lib.cases["OLL"]:
        items = sorted(oc.get(oll_case.id, []), key=lambda a: (fluency.score(a[0]), a[0]))
        for n, algs in enumerate(items, 1):
            cases.append(_case(f"{oll_case.id}.{n}", f"{oll_case.name} · {n}", oll_case.id, algs))
    result["OLLCP"] = {"set": "OLLCP", "cases": cases}
    del ll, b

    # last slot
    for insert, names in (("R U' R'", ["WV", "VLS"]), ("R U R'", ["SV"])):
        log(f"Last-slot algorithms (insert {insert})")
        found = harvest(cfg["LL"][1:4] if not quick else cfg["LL"], sets.keep_stickers("WV"), start=insert, log=log)
        bb = bucket(found, names)
        for name in names:
            items = []
            for key, algs in bb[name].items():
                twists, flips = (key, (0, 0, 0, 0)) if name != "VLS" else key
                items.append((flips, twists, ranked(algs, PER_CASE[name])))
            cases = []
            counters = defaultdict(int)
            for flips, twists, algs in sorted(items, key=lambda t: (sum(t[0]), t[0], fluency.score(t[2][0]))):
                code = "".join(str(t) for t in twists)
                if name == "VLS":
                    flipped = [e for e, f in zip(("UR", "UF", "UL", "UB"), flips) if f]
                    group = "Edges oriented (WV)" if not flipped else "Flipped " + " ".join(flipped)
                else:
                    n_tw = sum(1 for t in twists if t)
                    group = "Corners oriented" if n_tw == 0 else f"{n_tw} corners twisted"
                counters[group] += 1
                cid = f"{name} {code}" if name != "VLS" else f"VLS {''.join(map(str, flips))}-{code}"
                cases.append(_case(cid, f"Corners {code}", group, algs))
            result[name] = {"set": name, "cases": cases}

    # F2L and back-slot F2L
    f2l_known = _known(lib, "F2L")
    for name in ("F2L", "AF2L"):
        slot = sets.SLOT[name]
        log(f"{sets.INFO[name][0]} ({slot})")
        found = harvest(cfg[name], sets.keep_stickers(name), log=log)
        bb = bucket(found, [name])[name]
        cases = []
        if name == "F2L":
            extra = []
            for key, case in f2l_known.items():
                have = {fmt(a) for a in case.algs}
                algs = ranked(bb.get(key, {}), PER_CASE[name], skip=have)
                if algs:
                    extra.append({"id": case.id, "name": case.name, "group": case.group, "algs": algs, "slot": slot})
            result[name] = {"set": name, "alternatives": True, "cases": extra}
            continue
        items = []
        for key, algs in bb.items():
            rel = REP[(name, key)]
            rank, group = _slot_group(rel, slot)
            best = ranked(algs, PER_CASE[name])
            items.append((rank, fluency.score(best[0]), group, best))
        for n, (_, _, group, algs) in enumerate(sorted(items, key=lambda t: (t[0], t[1], t[3][0])), 1):
            cases.append(_case(f"BR {n}", f"{group} #{n}", group, algs, slot=slot))
        result[name] = {"set": name, "cases": cases}

    for name, data in result.items():
        if data.get("alternatives"):
            continue
        want = sets.INFO[name][2]
        if len(data["cases"]) != want:
            missing[name] = want - len(data["cases"])
    if missing:
        log(f"Cases not found: {missing}")
    return result


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    quick = "--quick" in argv
    t = time.time()
    result = build_sets(quick=quick)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in result.items():
        title, text, _ = sets.INFO[name]
        data = {"set": name, "title": title, "description": text, **data}
        (OUT_DIR / f"{name.lower()}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {len(data['cases'])} cases, {sum(len(c['algs']) for c in data['cases'])} algorithms")
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()

"""SQL that adds the generated sets to the Supabase ``public.algorithms`` table.

    python -m cubecam.algs.to_sql OUT_DIR

Writes one or more ``.sql`` files per set.  Rows that are already there (same set, case and
algorithm) are skipped, and no existing row is changed: OLL and PLL get the new algorithms as
extra, non-preferred alternatives after the ones you have.  For F2L, which wasn't in Supabase
yet, each case gets the algorithms from ``data/f2l.json`` plus the generated ones, the most
fluent first and preferred.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import fluency
from .library import DATA_DIR
from .sets import ORDER

GEN = DATA_DIR / "generated"
COLUMNS = "alg_set, case_id, name, case_group, alg, preferred, slot, sort, source"
CHUNK = 450


def _q(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    return "'" + str(v).replace("'", "''") + "'"


def rows_for(name: str, oll_pll_sort: dict | None = None) -> list[tuple]:
    data = json.loads((GEN / f"{name.lower()}.json").read_text(encoding="utf-8"))
    rows = []
    if name in ("OLL", "PLL"):
        for c in data["cases"]:
            # the existing case's sort, name and group, so the new rows sit with it
            sort, cname, group = (oll_pll_sort or {}).get((name, c["id"]), (0, c["name"], c["group"]))
            for a in c["algs"]:
                rows.append((name, c["id"], cname, group, a, False, None, sort, "generated"))
        return rows
    if name == "F2L":
        alts = {c["id"]: c["algs"] for c in data["cases"]}
        base = json.loads((DATA_DIR / "f2l.json").read_text(encoding="utf-8"))
        for i, c in enumerate(base["cases"], 1):
            src = c.get("source", "standard")
            algs = [(a, src) for a in c["algs"]] + [(a, "generated") for a in alts.get(c["id"], [])]
            algs.sort(key=lambda t: (fluency.score(t[0]), len(t[0].split())))
            for r, (a, s) in enumerate(algs):
                rows.append(("F2L", c["id"], c["name"], c["group"], a, r == 0, c.get("slot", "FR"), i * 10 + r, s))
        return rows
    for i, c in enumerate(data["cases"], 1):
        for r, a in enumerate(c["algs"]):
            rows.append((name, c["id"], c["name"], c["group"], a, r == c.get("preferred", 0), c.get("slot"), i * 10 + r,
                         "generated"))
    return rows


def statements(rows: list[tuple], limit: int = 60_000) -> list[str]:
    """Compact inserts: one JSON array per case, unpacked in SQL (rows in the order given)."""
    cases: list[list] = []
    for set_, cid, name, group, alg, pref, slot, sort, source in rows:
        if not cases or cases[-1][0] != (set_, cid):
            cases.append([(set_, cid), [cid, name, group, slot, sort, -1, 0, source, [], []]])
        c = cases[-1][1]
        n = len(c[8])
        if pref:
            c[5] = n
        if n == 1:
            c[6] = sort - c[4]
        c[8].append(alg)
        c[9].append(source)
    out, chunk, size = [], [], 0
    for (set_, _), c in cases:
        if all(x == c[7] for x in c[9]):
            c[9] = None
        item = json.dumps(c, ensure_ascii=False, separators=(",", ":"))
        if chunk and (size + len(item) > limit or chunk[0][0] != set_):
            out.append(_insert(chunk))
            chunk, size = [], 0
        chunk.append((set_, item))
        size += len(item)
    if chunk:
        out.append(_insert(chunk))
    return out


def _insert(chunk) -> str:
    set_ = chunk[0][0]
    body = "[" + ",".join(item for _, item in chunk) + "]"
    # c = [case_id, name, group, slot, first sort, preferred index (-1 none), sort step, source, algs, sources|null]
    return (
        f"insert into public.algorithms ({COLUMNS})\n"
        f"select '{set_}', c->>0, c->>1, c->>2, a.alg, (c->>5)::int = a.n - 1, c->>3,"
        " (c->>4)::int + (c->>6)::int * (a.n - 1)::int, coalesce(c->9->>(a.n - 1)::int, c->>7)\n"
        f"from jsonb_array_elements($j${body}$j$::jsonb) c, jsonb_array_elements_text(c->8) with ordinality a(alg, n)\n"
        "order by (c->>4)::int, a.n\n"
        "on conflict (alg_set, case_id, alg) do nothing;\n"
    )


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    # the existing cases' sort, name and group, from a fresh copy of the table
    from . import remote

    _, origin = remote.load()
    if origin != "supabase":
        sys.exit("Couldn't read the algorithms table from Supabase (see remote.py)")
    sort = {}
    for r in json.loads(remote.CACHE.read_text(encoding="utf-8")):
        sort.setdefault((r["alg_set"], r["case_id"]), (r["sort"], r["name"], r.get("case_group") or ""))
    for name in ORDER:
        if not (GEN / f"{name.lower()}.json").exists():
            continue
        rows = rows_for(name, sort)
        for n, sql in enumerate(statements(rows), 1):
            (out / f"{name.lower()}_{n}.sql").write_text(sql, encoding="utf-8")
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()

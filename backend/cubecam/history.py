"""Saved solves: in the Cube Cam Supabase project (table ``public.solves``), with a copy on this
computer in a small SQLite file (data/history.db).

Supabase is used when ``CUBECAM_SUPABASE_URL`` and ``CUBECAM_SUPABASE_SECRET`` (the project's
secret key: the table is closed to the public keys) are set in the environment or in
``backend/.env``.  Every save goes to Supabase first; the local file keeps a copy, so the history
still shows offline.  A solve saved while Supabase can't be reached is kept here and sent the
next time the history is listed.  Without the secret key everything stays in the local file, as
before.

Each entry keeps what was typed (scramble, moves with times, solve time) and a snapshot of
the analysis numbers for the history list and chart.  Opening a saved solve runs the
analysis again, so it always shows with the current analysis.
"""

from __future__ import annotations

import json
import os
import sqlite3
import urllib.parse
import urllib.request
from datetime import datetime, timezone

DB = os.environ.get("CUBECAM_HISTORY") or os.path.join(os.path.dirname(__file__), "..", "data", "history.db")
TIMEOUT = 5.0

_SCHEMA = """
create table if not exists solves (
    id integer primary key autoincrement,
    created_at text not null,
    source text not null,
    scramble text not null,
    solution text not null,
    total_time real,
    time real,
    moves integer,
    tps real,
    rotations integer,
    pause_time real,
    pauses integer,
    score real,
    splits text not null,
    synced integer not null default 0
)
"""

SOURCES = ("typed", "video")
COLS = ("created_at", "source", "scramble", "solution", "total_time", "time", "moves", "tps", "rotations",
        "pause_time", "pauses", "score", "splits")


class StoreError(RuntimeError):
    """Supabase couldn't be reached for a change that must happen there (deleting a saved solve)."""


def _db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(DB)), exist_ok=True)
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute(_SCHEMA)
    if "synced" not in [r[1] for r in con.execute("pragma table_info(solves)")]:
        # files from before Supabase: their solves count as not sent yet (sending skips any
        # already there, so nothing is doubled)
        con.execute("alter table solves add column synced integer not null default 0")
    return con


# ---------------------------------------------------------------------------------------
# Supabase


def _remote() -> tuple[str, str] | None:
    if os.environ.get("CUBECAM_HISTORY_REMOTE") == "off":  # tests: never the network
        return None
    from .algs.remote import setting

    url, key = setting("CUBECAM_SUPABASE_URL"), setting("CUBECAM_SUPABASE_SECRET")
    return (url.rstrip("/"), key) if url and key else None


def _call(cfg: tuple[str, str], method: str, path: str, body=None, prefer: str | None = None):
    url, key = cfg
    headers = {"apikey": key, "Accept": "application/json", "Content-Type": "application/json"}
    if key.startswith("eyJ"):  # an older JWT-style key also goes in Authorization
        headers["Authorization"] = f"Bearer {key}"
    if prefer:
        headers["Prefer"] = prefer
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(f"{url}/rest/v1/{path}", data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        text = r.read().decode("utf-8")
    return json.loads(text) if text.strip() else None


def _to_remote(row: dict) -> dict:
    out = {k: row[k] for k in COLS}
    out["splits"] = json.loads(row["splits"]) if isinstance(row["splits"], str) else row["splits"]
    return out


def _store_local(con: sqlite3.Connection, row: dict, synced: bool, solve_id: int | None = None) -> int:
    vals = [row[k] if k != "splits" or isinstance(row[k], str) else json.dumps(row[k]) for k in COLS]
    if solve_id is None:
        cur = con.execute(f"insert into solves ({', '.join(COLS)}, synced) values ({', '.join('?' * (len(COLS) + 1))})",
                          (*vals, int(synced)))
        return cur.lastrowid
    con.execute(f"insert or replace into solves (id, {', '.join(COLS)}, synced) values ({', '.join('?' * (len(COLS) + 2))})",
                (solve_id, *vals, int(synced)))
    return solve_id


def _sync(con: sqlite3.Connection, cfg: tuple[str, str]) -> None:
    """Send solves saved while offline (unless already there), then refresh the local copy."""
    for r in con.execute("select * from solves where synced = 0").fetchall():
        q = urllib.parse.urlencode({"select": "id", "created_at": f"eq.{r['created_at']}", "scramble": f"eq.{r['scramble']}",
                                    "solution": f"eq.{r['solution']}"})
        if not _call(cfg, "GET", f"solves?{q}"):
            _call(cfg, "POST", "solves", _to_remote(dict(r)), prefer="return=minimal")
        con.execute("delete from solves where id = ?", (r["id"],))
    rows = _call(cfg, "GET", "solves?select=*&order=id")
    con.execute("delete from solves where synced = 1")
    for r in rows:
        _store_local(con, r, True, r["id"])


def where() -> str:
    """Where the history lives: "supabase" (with a copy here) or "local" (this computer only)."""
    return "supabase" if _remote() else "local"


# ---------------------------------------------------------------------------------------
# saving and reading


def _moves_of(solution: str) -> tuple[str, ...] | None:
    """The moves without times and comments, to tell whether two entries are the same solve."""
    from .analysis.parse import ParseError, parse_solution

    try:
        return tuple(m.move for m in parse_solution(solution))
    except (ParseError, ValueError):
        return None


def _detail(r) -> int:
    """How much an entry knows: nothing, the solve time, or the time of every move."""
    return 2 if r["pause_time"] is not None else 1 if r["time"] is not None else 0


def _same_solve(con: sqlite3.Connection, row: dict) -> sqlite3.Row | None:
    """A saved solve with this scramble, these moves and no other time.  Doing the same scramble
    the same way again in another time is another solve."""
    moves = _moves_of(row["solution"])
    for r in con.execute("select * from solves where scramble = ? order by id desc", (row["scramble"],)):
        if r["solution"] != row["solution"] and (moves is None or _moves_of(r["solution"]) != moves):
            continue
        if r["time"] is None or row["time"] is None or abs(r["time"] - row["time"]) < 0.005:
            return r
    return None


def _change(con: sqlite3.Connection, cfg: tuple[str, str] | None, old: sqlite3.Row, row: dict) -> None:
    """Put new moves, times and numbers in a saved solve; it keeps its number and date."""
    row = {**row, "created_at": old["created_at"], "source": "video" if old["source"] == "video" else row["source"]}
    if cfg and old["synced"]:
        try:
            _call(cfg, "PATCH", f"solves?id=eq.{int(old['id'])}", _to_remote(row), prefer="return=minimal")
        except Exception as exc:
            raise StoreError("Supabase can't be reached, so the saved solve wasn't changed. Try again when you're online.") from exc
    _store_local(con, row, bool(old["synced"]), old["id"])


def save(scramble: str, solution: str, total_time: float | None, source: str, analysis: dict,
         replace: int | None = None) -> dict:
    """Save a solve.  ``replace`` is a saved solve this one corrects (its moves were fixed, or its
    time added).  A solve that is already saved isn't saved twice.  ``saved`` in the result says
    what happened: "new", "updated" or "same"."""
    s = analysis["summary"]
    pauses = analysis.get("pauses") or []
    splits = [
        {"title": p["title"], "key": p["key"], "time": p["time"], "moves": p["move_count"], "pause_time": p.get("pause_time")}
        for p in analysis["phases"]
        if p["key"] != "inspection"
    ]
    row = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source if source in SOURCES else "typed",
        "scramble": scramble.strip(),
        "solution": solution.strip(),
        "total_time": total_time,
        "time": s.get("time"),
        "moves": s.get("moves"),
        "tps": s.get("tps"),
        "rotations": s.get("rotations"),
        "pause_time": round(sum(p["gap"] for p in pauses), 2) if s.get("timed") else None,
        "pauses": len(pauses) if s.get("timed") else None,
        "score": s.get("score"),
        "splits": json.dumps(splits),
    }
    cfg = _remote()
    with _db() as con:
        old = con.execute("select * from solves where id = ?", (replace,)).fetchone() if replace is not None else None
        fix = old is not None
        old = old or _same_solve(con, row)
        if old is not None:
            unchanged = old["solution"] == row["solution"] and old["total_time"] == row["total_time"]
            if not unchanged and (fix or _detail(row) > _detail(old)):
                _change(con, cfg, old, row)
                unchanged = False
            else:
                unchanged = True
            con.commit()
            return {**get(old["id"]), "saved": "same" if unchanged else "updated"}
        new_id = None
        if cfg:
            try:
                got = _call(cfg, "POST", "solves", _to_remote(row), prefer="return=representation")
                new_id = _store_local(con, got[0], True, got[0]["id"])
            except Exception:  # offline or paused: keep it here, send it later
                new_id = None
        if new_id is None:
            new_id = _store_local(con, row, False)
    return {**get(new_id), "saved": "new"}


def _out(r: sqlite3.Row, full: bool) -> dict:
    d = dict(r)
    d.pop("synced", None)
    d["splits"] = json.loads(d["splits"])
    if not full:
        d.pop("solution")
    return d


def list_all() -> list[dict]:
    cfg = _remote()
    with _db() as con:
        if cfg:
            try:
                _sync(con, cfg)
            except Exception:  # offline: show the local copy
                pass
        return [_out(r, False) for r in con.execute("select * from solves order by created_at desc, id desc")]


def recent(limit: int = 200) -> list[tuple[str, str]]:
    """(scramble, moves) of the latest saved solves, from this computer's copy."""
    with _db() as con:
        rows = con.execute("select scramble, solution from solves order by created_at desc, id desc limit ?", (limit,)).fetchall()
    return [(r["scramble"], " ".join(m)) for r in rows if (m := _moves_of(r["solution"]))]


def get(solve_id: int) -> dict | None:
    with _db() as con:
        r = con.execute("select * from solves where id = ?", (solve_id,)).fetchone()
    return _out(r, True) if r else None


def delete(solve_id: int) -> bool:
    """Deletes a saved solve.  Raises StoreError when it is in Supabase and Supabase can't be reached."""
    cfg = _remote()
    with _db() as con:
        r = con.execute("select synced from solves where id = ?", (solve_id,)).fetchone()
        gone = False
        if cfg and (r is None or r["synced"]):
            try:
                gone = bool(_call(cfg, "DELETE", f"solves?id=eq.{int(solve_id)}", prefer="return=representation"))
            except Exception as exc:
                raise StoreError("Supabase can't be reached, so the solve wasn't deleted. Try again when you're online.") from exc
        return con.execute("delete from solves where id = ?", (solve_id,)).rowcount > 0 or gone


# ---------------------------------------------------------------------------------------
# step trends

TREND_SOLVES = 10  # the last this many timed solves
STEPS = [("cross", "Cross"), ("f2l", "F2L"), ("oll", "OLL"), ("pll", "PLL")]


def _steps_of(solve: dict) -> dict:
    """One solve's splits grouped: cross, f2l (all pairs, plus each pair in the order solved),
    oll, pll (with the final AUF); and whether OLL/PLL were done in two looks."""
    out = {k: {"time": 0.0, "pause": 0.0, "moves": 0} for k, _ in STEPS}
    pairs, two_look = [], {"oll": False, "pll": False}
    for p in solve["splits"]:
        k = "pll" if p["key"] == "auf" else p["key"]
        if k not in out or p["time"] is None:
            continue
        out[k]["time"] += p["time"]
        out[k]["pause"] += p.get("pause_time") or 0.0
        out[k]["moves"] += p.get("moves") or 0
        if k == "f2l":
            pairs.append({"time": p["time"], "pause": p.get("pause_time") or 0.0})
        if k in two_look and "2-look" in p["title"]:
            two_look[k] = True
    return {"steps": out, "pairs": pairs, "two_look": two_look}


def trends(solves: list[dict]) -> dict | None:
    """Per step over the last timed solves: the typical (median) time, share and pauses, against
    typical CFOP shares, and the few things that stand out.  Medians, so one bad solve doesn't
    decide the advice.  ``solves`` newest first, as list_all returns them."""
    from statistics import median

    from .analysis.coach import rules

    # only solves with a time on their steps: a solve time alone says nothing about the steps
    timed = [s for s in solves if s.get("time") and any(p.get("time") is not None for p in s.get("splits") or [])]
    timed = timed[:TREND_SOLVES][::-1]  # oldest first
    if len(timed) < 2:
        return None
    R = rules()
    typical = R["typical_share"]
    per = [_steps_of(s) for s in timed]
    n = len(timed)
    avg_total = median(s["time"] for s in timed)
    rows = []
    for k, title in STEPS:
        times = [round(p["steps"][k]["time"], 2) for p in per]
        avg = median(times)
        row = {
            "key": k,
            "title": title,
            "times": times,
            "avg_time": round(avg, 2),
            "share": round(avg / avg_total, 3),
            "typical_share": typical[k],
            "avg_pause": round(median(p["steps"][k]["pause"] for p in per), 2),
            "avg_moves": round(median(p["steps"][k]["moves"] for p in per), 1),
            "two_look": sum(p["two_look"][k] for p in per) if k in ("oll", "pll") else None,
        }
        rows.append(row)
    pair_rows = []
    for i in range(4):
        got = [p["pairs"][i] for p in per if len(p["pairs"]) > i]
        if got:
            pair_rows.append({"title": f"Pair {i + 1}", "avg_time": round(median(g["time"] for g in got), 2),
                              "avg_pause": round(median(g["pause"] for g in got), 2)})

    notes = []
    # the step that takes the most more than usual
    over = max(rows, key=lambda r: r["avg_time"] - r["typical_share"] * avg_total)
    extra = over["avg_time"] - over["typical_share"] * avg_total
    if extra >= 0.4:
        notes.append({"key": "share", "step": over["key"],
                      "title": f"{over['title']} is where most time goes",
                      "detail": f"It typically takes {over['avg_time']:.1f} s, {over['share'] * 100:.0f}% of your solve; "
                                f"about {over['typical_share'] * 100:.0f}% is typical for CFOP. Bringing it to that saves "
                                f"about {extra:.1f} s a solve."})
    # two-look last layer
    for r in rows:
        if r["two_look"] and r["two_look"] >= max(2, n // 2):
            notes.append({"key": f"{r['key']}_2look", "step": r["key"],
                          "title": f"Mostly 2-look {r['title']}",
                          "detail": f"You did {r['title']} in two looks in {r['two_look']} of {n} solves. Learning the "
                                    f"one-look cases you meet most removes a recognition pause and several moves each time."})
    # where the pauses are
    worst = max(rows, key=lambda r: r["avg_pause"])
    total_pause = sum(r["avg_pause"] for r in rows)
    if total_pause > 0 and worst["avg_pause"] >= 1.0:
        notes.append({"key": "pause", "step": worst["key"],
                      "title": f"Most pauses are in {worst['title']}",
                      "detail": f"Typically {worst['avg_pause']:.1f} s of your {total_pause:.1f} s of pauses in a solve are there."
                                + (" Slower turning while you look for the next pair helps more than turning faster."
                                   if worst["key"] == "f2l" else "")})
    if pair_rows:
        slow = max(pair_rows, key=lambda r: r["avg_time"])
        fast = min(pair_rows, key=lambda r: r["avg_time"])
        if slow["avg_time"] - fast["avg_time"] >= 0.8:
            notes.append({"key": "pair", "step": "f2l",
                          "title": f"{slow['title']} is your slowest pair",
                          "detail": f"Typically {slow['avg_time']:.1f} s against {fast['avg_time']:.1f} s for "
                                    f"{fast['title'].lower()}, with {slow['avg_pause']:.1f} s of pauses: finding "
                                    f"that pair takes longest."})
    return {"solves": n, "avg_time": round(avg_total, 2), "steps": rows, "pairs": pair_rows, "notes": notes}

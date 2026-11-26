"""Saved solves, kept on this computer in a small SQLite file (data/history.db).

Each entry keeps what was typed (scramble, moves with times, solve time) and a snapshot of
the analysis numbers for the history list and chart.  Opening a saved solve runs the
analysis again, so it always shows with the current analysis.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone

DB = os.environ.get("CUBECAM_HISTORY") or os.path.join(os.path.dirname(__file__), "..", "data", "history.db")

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
    splits text not null
)
"""

SOURCES = ("typed", "video")


def _db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(DB)), exist_ok=True)
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute(_SCHEMA)
    return con


def save(scramble: str, solution: str, total_time: float | None, source: str, analysis: dict) -> dict:
    s = analysis["summary"]
    pauses = analysis.get("pauses") or []
    splits = [
        {"title": p["title"], "key": p["key"], "time": p["time"], "moves": p["move_count"], "pause_time": p.get("pause_time")}
        for p in analysis["phases"]
        if p["key"] != "inspection"
    ]
    row = (
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source if source in SOURCES else "typed",
        scramble.strip(),
        solution.strip(),
        total_time,
        s.get("time"),
        s.get("moves"),
        s.get("tps"),
        s.get("rotations"),
        round(sum(p["gap"] for p in pauses), 2) if s.get("timed") else None,
        len(pauses) if s.get("timed") else None,
        s.get("score"),
        json.dumps(splits),
    )
    with _db() as con:
        cur = con.execute(
            "insert into solves (created_at, source, scramble, solution, total_time, time, moves, tps, rotations,"
            " pause_time, pauses, score, splits) values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            row,
        )
        new_id = cur.lastrowid
    return get(new_id)


def _out(r: sqlite3.Row, full: bool) -> dict:
    d = dict(r)
    d["splits"] = json.loads(d["splits"])
    if not full:
        d.pop("solution")
    return d


def list_all() -> list[dict]:
    with _db() as con:
        return [_out(r, False) for r in con.execute("select * from solves order by id desc")]


def get(solve_id: int) -> dict | None:
    with _db() as con:
        r = con.execute("select * from solves where id = ?", (solve_id,)).fetchone()
    return _out(r, True) if r else None


def delete(solve_id: int) -> bool:
    with _db() as con:
        return con.execute("delete from solves where id = ?", (solve_id,)).rowcount > 0

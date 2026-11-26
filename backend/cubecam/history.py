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

    timed = [s for s in solves if s.get("time") and s.get("splits")][:TREND_SOLVES][::-1]  # oldest first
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

"""Background video analysis jobs: upload -> read frames -> track moves -> result.

Jobs live in memory (they're gone after a server restart).  The uploaded file is deleted
as soon as it has been read, so videos are never kept.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from dataclasses import dataclass, field

from ..cube.model import SOLVED_COLORS, Cube
from ..cube.notation import parse
from .tracker import colour_costs, track
from .video import VideoError, scan_video

UPLOADS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "uploads")
KEEP_JOBS = 20


@dataclass
class Job:
    id: str
    scramble: str
    solution: str | None = None  # typed moves to time from the video (else: guess the moves)
    status: str = "queued"  # queued | reading | tracking | done | error
    progress: float = 0.0
    error: str | None = None
    result: dict | None = None
    created: float = field(default_factory=time.time)
    scan: object | None = None  # the readings, kept (in memory) to re-time edited moves


JOBS: dict[str, Job] = {}
_LOCK = threading.Lock()


def new_upload_path(ext: str) -> str:
    os.makedirs(UPLOADS, exist_ok=True)
    return os.path.abspath(os.path.join(UPLOADS, f"{uuid.uuid4().hex}{ext}"))


def start(path: str, scramble: str, solution: str | None = None) -> Job:
    job = Job(uuid.uuid4().hex[:12], scramble, solution or None)
    with _LOCK:
        JOBS[job.id] = job
        for old in sorted(JOBS.values(), key=lambda j: j.created)[:-KEEP_JOBS]:
            JOBS.pop(old.id, None)
    threading.Thread(target=_run, args=(job, path), daemon=True).start()
    return job


def _run(job: Job, path: str) -> None:
    try:
        job.status = "reading"

        def prog(p: float) -> None:
            job.progress = round(0.9 * p, 3)

        from ..tracking import detect

        # the sticker model reads hand-held videos; without it, the front-face reader
        scan = scan_video(path, prog, method="model" if os.path.exists(detect.MODEL_PATH) else "classic")
    except VideoError as exc:
        job.status, job.error = "error", str(exc)
        return
    except Exception as exc:  # pragma: no cover - unexpected decoder trouble
        job.status, job.error = "error", f"The video couldn't be read ({type(exc).__name__})."
        return
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    job.scan = scan
    if job.solution:
        try:
            job.status = "tracking"
            job.progress = 0.95
            job.result = timed_result(job)
            job.progress = 1.0
            job.status = "done"
        except Exception as exc:
            job.status, job.error = "error", str(exc)
        return
    try:
        job.status = "tracking"
        job.progress = 0.9
        start_state = Cube(SOLVED_COLORS).move(parse(job.scramble)).s
        tr = track(start_state, scan.observations)
        views = colour_costs(scan.observations, tr.mirror)
        turns = [m for m in tr.moves if m.move[0] not in "xyz"]
        solve_start = solve_end = None
        if turns:
            before = [v.t1 for v in views if v.t1 < turns[0].t]
            solve_start = round(before[-1] if before else max(0.0, turns[0].t - 0.3), 2)
            after = [v.t0 for v in views if v.t0 > turns[-1].t]
            solve_end = round(after[0] if after else turns[-1].t + 0.3, 2)
        step = max(1, int(round(scan.fps / 10)))
        job.result = {
            "mode": "guessed",
            "scramble": job.scramble,
            "fps": round(scan.fps, 2),
            "duration": round(scan.duration, 2),
            "width": scan.width,
            "height": scan.height,
            "moves": [{"move": m.move, "t": m.t, "confidence": m.confidence} for m in tr.moves],
            "solved": tr.solved,
            "mirror": tr.mirror,
            "start": solve_start,
            "end": solve_end,
            "views": [{"t0": v.t0, "t1": v.t1, "labels": v.labels} for v in views],
            "motion": [max(scan.motion[i : i + step]) for i in range(0, len(scan.motion), step)],
            "motion_step": round(step / scan.fps, 4),
            "warnings": scan.warnings,
        }
        job.progress = 1.0
        job.status = "done"
    except Exception as exc:  # pragma: no cover
        job.status, job.error = "error", f"Tracking the moves failed ({type(exc).__name__}: {exc})."


def _last_layer(job: Job, sol: str) -> tuple[dict | None, str, int]:
    """OLL and PLL worked out from the algorithms and checked against the video.

    Moves typed only up to the end of F2L: the last layer the video fits best is added (filled).
    A typed last layer: says whether the video agrees with it.  Returns (report, the moves to
    time, how many of them were typed)."""
    from ..analysis.lastlayer import f2l_end
    from .align import AlignError, guess_last_layer

    text = " ".join(line.split("//")[0] for line in sol.splitlines())
    try:
        moves = parse(text)
        scr = Cube(SOLVED_COLORS).move(parse(job.scramble))
    except ValueError:
        return None, sol, 10**9
    n = len(moves)
    if not moves or f2l_end(scr, moves) is None:
        return None, sol, n
    scan = job.scan
    try:
        g = guess_last_layer(job.scramble, sol, scan.observations, scan.duration, scan.motion, scan.fps)
    except AlignError:
        return None, sol, n
    opts = g["options"]
    if not opts:
        return None, sol, n
    typed = next((o for o in opts if o.get("typed")), None)
    others = [o for o in opts if not o.get("typed")]
    fits = {round(o["fit"], 3) for o in opts}
    report = {"f2l_end_time": g["f2l_end_time"], "readings": g["readings"], "best": others[0] if others else None,
              "second": others[1] if len(others) > 1 else None, "typed_fit": typed["fit"] if typed else None}
    if g["readings"] < 15 or len(fits) == 1:
        report["mode"] = "unclear"  # the video doesn't show the last layer well enough to tell
    elif typed:
        report["mode"] = "verified" if opts[0] is typed else "mismatch"
        report["margin"] = round(typed["fit"] - others[0]["fit"], 3) if others else None
    elif g["f2l_end_move"] == n:
        report["mode"] = "filled"
        report["margin"] = g["margin"]
        report["sure"] = g["sure"]
    else:
        report["mode"] = "suggest"  # last-layer moves typed, but they don't solve the cube
    if report["mode"] == "filled" or (report["mode"] == "unclear" and g["f2l_end_move"] == n and others):
        report["filled"] = True
        return report, sol.rstrip() + "\n" + others[0]["moves"], n
    return report, sol, n


def timed_result(job: Job, solution: str | None = None) -> dict:
    """Time typed moves from the job's readings (align.py) and package them like a guess."""
    from .align import align

    scan = job.scan
    sol = solution or job.solution or ""
    ll, sol, n_typed = _last_layer(job, sol)
    a = align(job.scramble, sol, scan.observations, scan.duration, scan.motion, scan.fps)
    views = colour_costs(scan.observations, False, Cube(SOLVED_COLORS).move(parse(job.scramble)).s)
    step = max(1, int(round(scan.fps / 10)))
    return {
        "mode": "timed",
        "scramble": job.scramble,
        "fps": round(scan.fps, 2),
        "duration": round(scan.duration, 2),
        "width": scan.width,
        "height": scan.height,
        "moves": [
            {"move": m.move, "t": m.t, "confidence": 0.0 if m.confidence is None else m.confidence,
             "seen": m.confidence is not None, "guessed": i >= n_typed}
            for i, m in enumerate(a.moves)
        ],
        "last_layer": ll,
        "solved": a.solved,
        "mirror": False,
        "start": None if a.start is None else round(max(0.0, a.start - 0.1), 2),
        "end": None if a.end is None else round(a.end + 0.1, 2),
        "views": [{"t0": v.t0, "t1": v.t1, "labels": v.labels} for v in views],
        "disagreements": [{"t0": t0, "t1": t1, "move": k} for t0, t1, k in a.disagreements],
        "read_right": a.read_right,
        "motion": [max(scan.motion[i : i + step]) for i in range(0, len(scan.motion), step)],
        "motion_step": round(step / scan.fps, 4),
        "warnings": scan.warnings,
    }


def _holds():
    from .tracker import _rotations

    return _rotations()[1]


def check(scramble: str, moves: list[tuple[str, float]], views: list[dict]) -> dict:
    """Replay edited moves against what the camera saw.  Returns whether they solve the cube,
    and every view whose colours disagree with the cube at that moment."""
    cube = Cube(SOLVED_COLORS).move(parse(scramble))
    seq = sorted(moves, key=lambda m: m[1])
    timeline: list[tuple[float, str]] = []  # (time from which this front face holds, front)
    c = cube
    timeline.append((-1.0, c.s))
    for m, t in seq:
        c = c.move([m])
        timeline.append((t, c.s))
    solved = c.is_solved()
    bad = []
    for v in views:
        mid = (v["t0"] + v["t1"]) / 2
        cells = [f for t, f in timeline if t <= mid][-1]
        seen = [i for i, a in enumerate(v["labels"]) if a != "?"]
        # the cube may be held any way in the picture: take the hold that fits best
        wrong = min(([i for i in seen if v["labels"][i] != cells[p[i]]] for p in _holds()), key=len)
        front = sum(18 <= i < 27 for i in wrong)  # the face towards the camera is read most reliably
        if front >= 2 or len(wrong) >= 4:
            bad.append({"t0": v["t0"], "t1": v["t1"], "cells": wrong})
    # where the moves stop matching for good: the first of two mismatching views in a row
    times = [v["t0"] for v in views]
    starts = {b["t0"] for b in bad}
    first_bad = None
    for i, t in enumerate(times[:-1]):
        if t in starts and times[i + 1] in starts:
            first_bad = t
            break
    return {"solved": solved, "mismatches": bad, "first_mismatch": first_bad}

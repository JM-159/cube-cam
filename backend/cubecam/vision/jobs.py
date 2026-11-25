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
    status: str = "queued"  # queued | reading | tracking | done | error
    progress: float = 0.0
    error: str | None = None
    result: dict | None = None
    created: float = field(default_factory=time.time)


JOBS: dict[str, Job] = {}
_LOCK = threading.Lock()


def new_upload_path(ext: str) -> str:
    os.makedirs(UPLOADS, exist_ok=True)
    return os.path.abspath(os.path.join(UPLOADS, f"{uuid.uuid4().hex}{ext}"))


def start(path: str, scramble: str) -> Job:
    job = Job(uuid.uuid4().hex[:12], scramble)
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

        scan = scan_video(path, prog)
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


def check(scramble: str, moves: list[tuple[str, float]], views: list[dict]) -> dict:
    """Replay edited moves against what the camera saw.  Returns whether they solve the cube,
    and every view whose colours disagree with the cube at that moment."""
    cube = Cube(SOLVED_COLORS).move(parse(scramble))
    seq = sorted(moves, key=lambda m: m[1])
    timeline: list[tuple[float, str]] = []  # (time from which this front face holds, front)
    c = cube
    seen_cells = lambda s: s[18:27] + s[0:9]  # front face, then top face (as in the views)
    timeline.append((-1.0, seen_cells(c.s)))
    for m, t in seq:
        c = c.move([m])
        timeline.append((t, seen_cells(c.s)))
    solved = c.is_solved()
    bad = []
    for v in views:
        mid = (v["t0"] + v["t1"]) / 2
        cells = [f for t, f in timeline if t <= mid][-1]
        wrong = [i for i, (a, b) in enumerate(zip(v["labels"], cells)) if a != "?" and a != b]
        front = sum(i < 9 for i in wrong)  # the front face is read more reliably than the top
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

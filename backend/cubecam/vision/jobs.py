"""Background video analysis jobs: upload -> read frames -> track moves -> result.

Jobs live in memory (they're gone after a server restart).  A video sent with the analysis is
deleted as soon as it has been read.  A video uploaded first, to mark the solve on it
(``prepare``), is turned into a small 1080p copy every browser can play (phones record HEVC);
the original is deleted, and the copy is kept only while its analysis may still be open: it
goes when the job is dropped (after KEEP_JOBS newer ones) and at the next server start.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from dataclasses import dataclass, field

from ..cube.model import SOLVED_COLORS, Cube
from ..cube.notation import parse
from .tracker import colour_costs, colour_costs_picked, track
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
    start: float | None = None  # the solve as the person marked it (seconds)
    end: float | None = None
    upload_id: str | None = None  # a prepared upload: its copy is read, and kept for the editor


JOBS: dict[str, Job] = {}
_LOCK = threading.Lock()


# ---------------------------------------------------------------------------------------
# uploads prepared for marking the solve


PREVIEW_WIDTH = 1920


@dataclass
class Upload:
    id: str
    path: str                    # the original, until the copy is made
    preview: str | None = None   # the playable copy
    status: str = "preparing"    # preparing | ready | error
    progress: float = 0.0
    duration: float | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)


UPLOADS_DONE: dict[str, Upload] = {}


def clean_uploads(max_age: float = 0.0) -> None:
    """Delete leftover upload files (at server start: all of them)."""
    if not os.path.isdir(UPLOADS):
        return
    now = time.time()
    for name in os.listdir(UPLOADS):
        p = os.path.join(UPLOADS, name)
        try:
            if now - os.path.getmtime(p) >= max_age:
                os.remove(p)
        except OSError:
            pass


def _ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _hdr_transfer(path: str) -> str | None:
    """The video's HDR transfer ("arib-std-b67" = HLG, as iPhones record; "smpte2084" = PQ), or
    None for ordinary video.  Read from ffmpeg's description of the file."""
    import subprocess

    ff = _ffmpeg()
    if ff is None:
        return None
    try:
        info = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True, timeout=30).stderr
    except Exception:
        return None
    for line in info.splitlines():
        if "Video:" in line:
            for t in ("arib-std-b67", "smpte2084"):
                if t in line:
                    return t
            return None
    return None


def _needs_copy(path: str) -> tuple[bool, float, str | None]:
    import cv2

    hdr = _hdr_transfer(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return True, 0.0, hdr
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    four = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((four >> (8 * i)) & 0xFF) for i in range(4)).lower()
    wide = cap.get(cv2.CAP_PROP_FRAME_WIDTH) > PREVIEW_WIDTH
    cap.release()
    playable = codec in ("avc1", "h264") and path.lower().endswith(".mp4")
    return (wide or not playable or hdr is not None), dur, hdr


def _video_filter(hdr: str | None) -> str:
    """Scale to at most PREVIEW_WIDTH; HDR video is first tone-mapped to ordinary (SDR) colours.
    Read without this, HDR colours come out washed out: the sticker reader kept a fifth fewer
    stickers and misread more (backend/research/NOTES.md, step 3)."""
    scale = f"scale='min({PREVIEW_WIDTH},iw)':-2"
    if hdr is None:
        return scale
    return (f"zscale=tin={hdr}:pin=bt2020:min=bt2020nc:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            f"tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p,{scale}")


def _make_preview(up: Upload) -> None:
    import subprocess

    try:
        copy, up.duration, hdr = _needs_copy(up.path)
        if not copy:
            up.preview, up.status, up.progress = up.path, "ready", 1.0
            return
        ff = _ffmpeg()
        if ff is None:
            raise RuntimeError("the video converter (imageio-ffmpeg) isn't installed")
        out = os.path.splitext(up.path)[0] + "_1080p.mp4"
        cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-i", up.path,
               "-vf", _video_filter(hdr), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", out]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in proc.stdout:  # out_time_us=...
            if line.startswith("out_time_us=") and up.duration:
                try:
                    up.progress = min(0.99, int(line.split("=")[1]) / 1e6 / up.duration)
                except ValueError:
                    pass
        if proc.wait() != 0:
            raise RuntimeError(proc.stderr.read()[-300:] or "conversion failed")
        up.preview, up.status, up.progress = out, "ready", 1.0
        os.remove(up.path)
    except Exception as exc:
        up.status, up.error = "error", f"The video couldn't be prepared ({exc})."


def prepare(path: str) -> Upload:
    """Start making a playable copy of an uploaded video (for marking the solve on it)."""
    up = Upload(uuid.uuid4().hex[:12], path)
    with _LOCK:
        UPLOADS_DONE[up.id] = up
    threading.Thread(target=_make_preview, args=(up,), daemon=True).start()
    return up


def _drop_upload(upload_id: str | None) -> None:
    up = UPLOADS_DONE.pop(upload_id, None) if upload_id else None
    if up:
        for p in {up.path, up.preview}:
            try:
                if p:
                    os.remove(p)
            except OSError:
                pass


def new_upload_path(ext: str) -> str:
    os.makedirs(UPLOADS, exist_ok=True)
    return os.path.abspath(os.path.join(UPLOADS, f"{uuid.uuid4().hex}{ext}"))


def start(path: str, scramble: str, solution: str | None = None, t_start: float | None = None,
          t_end: float | None = None, upload_id: str | None = None) -> Job:
    job = Job(uuid.uuid4().hex[:12], scramble, solution or None, start=t_start, end=t_end, upload_id=upload_id)
    with _LOCK:
        JOBS[job.id] = job
        for old in sorted(JOBS.values(), key=lambda j: j.created)[:-KEEP_JOBS]:
            JOBS.pop(old.id, None)
            _drop_upload(old.upload_id)
    threading.Thread(target=_run, args=(job, path), daemon=True).start()
    return job


def _run(job: Job, path: str) -> None:
    try:
        job.status = "reading"

        def prog(p: float) -> None:
            job.progress = round(0.9 * p, 3)

        from ..tracking import detect

        # the sticker model reads hand-held videos; without it, the front-face reader
        scan = scan_video(path, prog, method="model" if os.path.exists(detect.MODEL_PATH) else "classic",
                          start=job.start, end=job.end)
    except VideoError as exc:
        job.status, job.error = "error", str(exc)
        return
    except Exception as exc:  # pragma: no cover - unexpected decoder trouble
        job.status, job.error = "error", f"The video couldn't be read ({type(exc).__name__})."
        return
    finally:
        if not job.upload_id:  # a prepared upload's copy stays for the editor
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
            "start": getattr(job, "start", None) if getattr(job, "start", None) is not None else solve_start,
            "end": getattr(job, "end", None) if getattr(job, "end", None) is not None else solve_end,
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
    views = colour_costs_picked(scan.observations, False, Cube(SOLVED_COLORS).move(parse(job.scramble)).s)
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
        "start": getattr(job, "start", None) if getattr(job, "start", None) is not None else (None if a.start is None else round(max(0.0, a.start - 0.1), 2)),
        "end": getattr(job, "end", None) if getattr(job, "end", None) is not None else (None if a.end is None else round(a.end + 0.1, 2)),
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

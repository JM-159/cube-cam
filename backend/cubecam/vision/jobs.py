"""Background video analysis jobs: upload -> read frames -> track moves -> result.

Jobs live in memory (they're gone after a server restart).  A video sent with the analysis is
deleted as soon as it has been read.  A video uploaded first, to mark the solve on it
(``prepare``), is turned into a small 1080p copy for the readers, in the background: the page
plays the person's own file meanwhile (or a ``quick_copy``, in a browser that can't), and an
analysis asked for early waits for the copy.  Then the original is deleted, and the copy is kept
only while its analysis may still be open: it goes when the job is dropped (after KEEP_JOBS newer
ones) and at the next server start.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field

from ..cube.model import SOLVED_COLORS, Cube
from ..cube.notation import parse
from ..cube.rotations import orientations
from .align import AlignError
from .tracker import colour_costs, colour_costs_picked, mirrored, track
from .video import VideoError, scan_video

log = logging.getLogger(__name__)
UPLOADS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "uploads")
KEEP_JOBS = 20
SURE = 0.85  # below this chance that every move is right, the person is told where to look
SCRAMBLE_FITS = 0.6  # share of the stickers seen before the solve that should match the scramble (chance: about 0.5)


@dataclass
class Job:
    id: str
    scramble: str
    solution: str | None = None  # typed moves to time from the video (else: guess the moves)
    status: str = "queued"  # queued | preparing (its upload) | reading | tracking | done | error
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
QUICK_WIDTH = 960


@dataclass
class Upload:
    id: str
    path: str                    # the original, until the copy is made
    preview: str | None = None   # the copy that is read
    quick: str | None = None     # a small copy, made only for a browser that can't play the original
    status: str = "preparing"    # preparing | ready | error
    progress: float = 0.0
    duration: float | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: threading.Event = field(default_factory=threading.Event)  # ready, or given up
    lock: threading.Lock = field(default_factory=threading.Lock)  # held while the quick copy is made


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


@dataclass
class Picture:
    """What ffmpeg says about a file's video."""

    hdr: str | None = None  # HDR transfer: "arib-std-b67" = HLG, as iPhones record; "smpte2084" = PQ
    turn: int = 0           # degrees clockwise to turn the stored picture to see it upright
    plain: bool = False     # ordinary 4:2:0 colour, which the graphics card can decode


def _picture(path: str) -> Picture:
    import re
    import subprocess

    ff = _ffmpeg()
    if ff is None:
        return Picture()
    try:
        info = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=30).stderr
    except Exception:
        return Picture()
    line = next((x for x in info.splitlines() if "Video:" in x), "")
    hdr = next((t for t in ("arib-std-b67", "smpte2084") if t in line), None)
    turned = re.search(r"rotation of (-?[\d.]+) degrees", info)
    turn = round(-float(turned.group(1))) % 360 if turned else 0
    return Picture(hdr, turn, "yuv420p" in line or "yuvj420p" in line)


def _needs_copy(path: str) -> tuple[bool, float, Picture]:
    import cv2

    pic = _picture(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return True, 0.0, pic
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    four = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((four >> (8 * i)) & 0xFF) for i in range(4)).lower()
    wide = cap.get(cv2.CAP_PROP_FRAME_WIDTH) > PREVIEW_WIDTH
    cap.release()
    playable = codec in ("avc1", "h264") and path.lower().endswith(".mp4")
    return (wide or not playable or pic.hdr is not None), dur, pic


def _to_sdr(hdr: str) -> str:
    """Tone-map HDR video to ordinary (SDR) colours.  Read without this, HDR colours come out
    washed out: the sticker reader kept a fifth fewer stickers and misread more
    (backend/research/NOTES.md, step 3)."""
    return (f"zscale=tin={hdr}:pin=bt2020:min=bt2020nc:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            f"tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


TURNS = {0: "", 90: ",transpose=clock", 180: ",hflip,vflip", 270: ",transpose=cclock"}


def _reading_filter(hdr: str | None) -> str:
    """For the copy that is read: ordinary colours first, then at most PREVIEW_WIDTH wide.  Shrinking
    first is 3x faster and looks the same, but sample 11 was then read with 17 wrong turns instead of
    none (backend/research/NOTES.md, "Faster uploads"); nobody waits for this copy, so it stays."""
    scale = f"scale='min({PREVIEW_WIDTH},iw)':-2"
    return scale if hdr is None else f"{_to_sdr(hdr)},{scale}"


def _quick_ways(pic: Picture) -> list[tuple[list[str], str]]:
    """(input options, filter) to make a copy QUICK_WIDTH wide, only to look at, the fastest way first:
    decoded and shrunk by the graphics card.  The last way needs no graphics card."""
    ways = [([], f"scale='min({QUICK_WIDTH},iw)':-2,format=yuv420p")]
    if pic.plain and pic.turn in TURNS:
        # frames on the card are not turned upright by ffmpeg, so the stored side that ends up
        # as the width is the one to limit, and the turn is made here
        size = f"w='min({QUICK_WIDTH},iw)':h=-2" if pic.turn % 180 == 0 else f"w=-2:h='min({QUICK_WIDTH},ih)'"
        ways.insert(0, (["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
                        f"scale_cuda={size}:format=nv12,hwdownload,format=nv12{TURNS[pic.turn]},format=yuv420p"))
    return ways


def _convert(src: str, out: str, ways: list[tuple[list[str], str]], encoder: list[str], progress=None) -> None:
    """Make a copy of a video, trying each way until one works."""
    import subprocess

    ff = _ffmpeg()
    if ff is None:
        raise RuntimeError("the video converter (imageio-ffmpeg) isn't installed")
    error = ""
    for options, vf in ways:
        cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", *options, "-i", src, "-vf", vf,
               "-c:v", "libx264", *encoder, "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
               "-progress", "pipe:1", "-nostats", out]
        # errors go to the same pipe: a second one, left unread, could fill up and stop ffmpeg
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        said: list[str] = []
        for line in proc.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.isdigit():
                if progress:
                    progress(int(value) / 1e6)
            elif not value or " " in key:
                said = (said + [line.strip()])[-5:]
        if proc.wait() == 0:
            return
        error = " ".join(said)[-300:]
        log.warning("a way to copy the video failed: %s", error)
    raise RuntimeError(error or "conversion failed")


def _remove(path: str | None) -> None:
    try:
        if path:
            os.remove(path)
    except OSError:
        pass


def _make_preview(up: Upload) -> None:
    try:
        copy, up.duration, pic = _needs_copy(up.path)
        if not copy:
            up.preview, up.status, up.progress = up.path, "ready", 1.0
            return
        out = os.path.splitext(up.path)[0] + "_1080p.mp4"

        def progress(t: float) -> None:
            if up.duration:
                up.progress = min(0.99, t / up.duration)

        _convert(up.path, out, [([], _reading_filter(pic.hdr))], ["-preset", "veryfast", "-crf", "23"], progress)
        up.preview, up.status, up.progress = out, "ready", 1.0
        with up.lock:  # the quick copy may still be reading the original
            _remove(up.path)
    except Exception as exc:
        up.status, up.error = "error", f"The video couldn't be prepared ({exc})."
    finally:
        up.finished.set()


def quick_copy(up: Upload) -> str:
    """A small copy to mark the solve on, in seconds, for a browser that can't play the original.
    Its colours are not corrected: it is only looked at, never read."""
    with up.lock:
        if up.status == "ready" and up.preview:
            return up.preview
        if up.quick is None:
            out = os.path.splitext(up.path)[0] + "_quick.mp4"
            _convert(up.path, out, _quick_ways(_picture(up.path)), ["-preset", "ultrafast", "-crf", "24"])
            up.quick = out
        return up.quick


def prepare(path: str) -> Upload:
    """Start making the copy of an uploaded video that is read (the solve can be marked meanwhile)."""
    up = Upload(uuid.uuid4().hex[:12], path)
    with _LOCK:
        UPLOADS_DONE[up.id] = up
    threading.Thread(target=_make_preview, args=(up,), daemon=True).start()
    return up


def _drop_upload(upload_id: str | None) -> None:
    up = UPLOADS_DONE.pop(upload_id, None) if upload_id else None
    if up:
        for p in {up.path, up.preview, up.quick}:
            _remove(p)


def new_upload_path(ext: str) -> str:
    os.makedirs(UPLOADS, exist_ok=True)
    return os.path.abspath(os.path.join(UPLOADS, f"{uuid.uuid4().hex}{ext}"))


def start(path: str | None, scramble: str, solution: str | None = None, t_start: float | None = None,
          t_end: float | None = None, upload_id: str | None = None) -> Job:
    """Analyze the video at ``path``, or the prepared upload ``upload_id`` as soon as its copy is made."""
    job = Job(uuid.uuid4().hex[:12], scramble, solution or None, start=t_start, end=t_end, upload_id=upload_id)
    with _LOCK:
        JOBS[job.id] = job
        for old in sorted(JOBS.values(), key=lambda j: j.created)[:-KEEP_JOBS]:
            JOBS.pop(old.id, None)
            _drop_upload(old.upload_id)
    threading.Thread(target=_run, args=(job, path), daemon=True).start()
    return job


def _prepared(job: Job) -> str:
    """The copy of the job's upload, once it is made."""
    up = UPLOADS_DONE.get(job.upload_id)
    if up is None:
        raise VideoError("That video is no longer on the server. Upload it again.")
    if not up.finished.is_set():
        job.status = "preparing"
        up.finished.wait()
    if up.status != "ready" or not up.preview:
        raise VideoError(up.error or "The video couldn't be prepared.")
    return up.preview


def _run(job: Job, path: str | None) -> None:
    try:
        if job.upload_id:
            path = _prepared(job)
        if job.solution:
            _read(job, path, 0.0, 0.9)
            job.status, job.progress = "tracking", 0.95
            job.result = timed_result(job)
        else:
            job.result = guessed_result(job, path)
        job.progress = 1.0
        job.status = "done"
    except (VideoError, AlignError) as exc:  # already worded for the person
        job.status, job.error = "error", str(exc)
    except Exception as exc:  # pragma: no cover - unexpected decoder trouble
        log.exception("video job failed")
        what = "The video couldn't be read" if job.status == "reading" else "Working out the moves failed"
        job.status, job.error = "error", f"{what} ({type(exc).__name__})."
    finally:
        if not job.upload_id:  # a prepared upload's copy stays for the editor
            try:
                os.remove(path)
            except OSError:
                pass


def _at(job: Job, lo: float, hi: float):
    """Progress of one part of the job, as a share of the whole (it never goes back)."""

    def set_(p: float) -> None:
        job.progress = max(job.progress, round(lo + (hi - lo) * min(1.0, p), 3))

    return set_


def _read(job: Job, path: str, lo: float, hi: float, every: bool = False) -> None:
    """The app's own reader."""
    from ..tracking import detect

    job.status = "reading"
    # the sticker model reads hand-held videos; without it, the front-face reader
    job.scan = scan_video(path, _at(job, lo, hi), method="model" if os.path.exists(detect.MODEL_PATH) else "classic",
                          start=job.start, end=job.end, every=every)


def _same(a, b) -> bool:
    """Do two answers make the same turns?"""
    from .decode import turns_in_time

    return [m[0] for m in turns_in_time(a)] == [m[0] for m in turns_in_time(b)]


def _algorithms():
    """The last-layer algorithms in the library, and those in the person's saved solves."""
    from .. import history
    from ..algs.library import default_library
    from .endings import from_library, from_solve

    algs = from_library(default_library())
    try:
        for scramble, moves in history.recent():
            algs = algs + from_solve(scramble, moves)
    except Exception:  # only a help for the search
        log.exception("the saved solves couldn't be read")
    return algs


def guessed_result(job: Job, path: str) -> dict:
    """Guess the moves from the video and the scramble.

    Two readers read every frame: CubeCheck and Cube Cam's own.  The search through all frames
    (wholesolve.py) runs on CubeCheck's readings and again on both together, which got solves right
    that either alone did not (backend/research/NOTES.md).  When the two answers agree, the surer
    counts; when not, the one from both.  The older searches are for videos where that finds nothing."""
    from ..tracking import cubecheck
    from . import wholesolve
    from .decode import decode

    scrambled = Cube(SOLVED_COLORS).move(parse(job.scramble))
    # a scramble with rotations or wide turns leaves the cube held another way: the search starts upright
    upright = next(r for r in orientations().values() if scrambled.move(r.split()).s[4::9] == SOLVED_COLORS[4::9])
    start = scrambled.move(upright.split()).s
    solve = (job.start, job.end) if job.start is not None and job.end is not None else None
    cc = own = first = both = None
    cube_motion, looks = None, []
    if cubecheck.available():
        job.status = "reading"
        try:
            cc, cube_motion, looks = cubecheck.scan(path, _at(job, 0.0, 0.3), job.start, job.end)
            job.status = "tracking"
            first = wholesolve.solve(start, cc.observations, looks, cube_motion, cc.fps, solve, _at(job, 0.3, 0.4), quick=True)
        except VideoError:
            raise
        except Exception:  # the graphics card is busy, say: Cube Cam's own reader still works
            log.exception("CubeCheck couldn't read the video")
    _read(job, path, 0.4, 0.8, every=True)
    own = job.scan
    job.status = "tracking"
    motion = cube_motion or own.motion
    seen = any(o.faces for o in own.observations)
    if seen:
        try:
            more = wholesolve.own_looks(own.observations, start, wholesolve.OWN_WEIGHT if looks else 1.0)
            # known algorithms only when it can't be read without them: they find more, but were wrong at times
            for way, part in (("usual", (0.8, 0.86)), ("wide", (0.86, 0.91)), ("known", (0.91, 0.95))):
                d = wholesolve.solve(start, (cc or own).observations, looks + more, motion, own.fps, solve, _at(job, *part),
                                     way == "wide", _algorithms() if way == "known" else None)
                if d is not None and first is not None and _same(first, d) and first.sure > d.sure:
                    d = first
                if d is not None and (both is None or d.sure > both.sure):
                    both = d
                if both is not None and both.sure >= SURE:
                    break
        except Exception:
            log.exception("the search through both readings failed")
    if both is None and looks:  # only CubeCheck to go by: now with more care where hands hide the cube
        try:
            first = wholesolve.solve(start, cc.observations, looks, cube_motion, cc.fps, solve, _at(job, 0.95, 0.96))
        except Exception:
            log.exception("the search through CubeCheck's readings failed")
    found = both or first
    tried = [(cc or own, found)] if found is not None else []  # (readings, moves found)
    if not tried:
        for scan in [x for x in (cc, own if seen else None) if x is not None and x.observations]:
            tried.append((scan, decode(start, scan.observations, motion, scan.fps, solve, _at(job, 0.96, 0.98))))
    if (found is None or (found.sure or 0.0) < SURE) and not any(d.joined and d.sure is None for _, d in tried):
        # the older, much slower search: front-face readings, and videos a selfie camera saved mirrored
        fits = max((d.fit or 0.0 for _, d in tried), default=0.0)
        lost = not any(d.steps for _, d in tried)
        if lost or (fits < SCRAMBLE_FITS and mirrored(scrambled.s, own.observations)):
            tr = track(scrambled.s, own.observations)
            if tr.solved or lost:
                job.scan = own
                moves = [(m.move, m.t, m.confidence) for m in tr.moves]
                return _guess(job, moves, tr.solved, tr.mirror, colour_costs(own.observations, tr.mirror), [])
    job.scan, d = max(tried, key=lambda x: (x[1].joined, bool(x[1].steps), x[1].sure or 0.0, x[1].fit or 0.0))
    return _package(job, d, max((x.fit for _, x in tried if x.fit is not None), default=None), upright)


def _package(job: Job, d, fit: float | None, upright: str = "") -> dict:
    """``fit``: how well the cube before the solve was seen to match the scramble.  ``upright``: the
    rotation from how the scramble leaves the cube to white on top and green in front."""
    from .decode import write

    warnings = []
    # a whole solve that fits from the scramble to solved shows the scramble is right, however badly the start was read
    if fit is not None and fit < SCRAMBLE_FITS and (d.sure or 0.0) < SURE:
        warnings.append("The cube at the start of the video doesn't look like this scramble. Check the scramble you typed.")
    if not d.joined:
        where = "" if d.gap is None else f" Moves around {d.gap:.1f} s are the least certain."
        warnings.append(f"Cube Cam couldn't follow the whole solve: these moves don't end with a solved cube, and some are missing or wrong.{where}")
    elif d.sure is not None and d.sure < SURE:
        where = "" if d.gap is None else f" It is least sure around {d.gap:.1f} s: check the moves there."
        warnings.append(f"These moves solve the cube, but Cube Cam is only {d.sure:.0%} sure that every one is what you did.{where}")
    moves = write(d)
    moves = [(r, moves[0][1], moves[0][2]) for r in upright.split()] + moves if moves else []
    return {**_guess(job, moves, d.joined, False, d.views, warnings), "sure": d.sure}


def _guess(job: Job, moves: list[tuple[str, float, float]], solved: bool, mirror: bool, views, warnings: list[str]) -> dict:
    scan = job.scan
    turns = [t for m, t, _ in moves if m[0] not in "xyz"]
    solve_start = solve_end = None
    if turns:
        before = [v.t1 for v in views if v.t1 < turns[0]]
        solve_start = round(before[-1] if before else max(0.0, turns[0] - 0.3), 2)
        after = [v.t0 for v in views if v.t0 > turns[-1]]
        solve_end = round(after[0] if after else turns[-1] + 0.3, 2)
    step = max(1, int(round(scan.fps / 10)))
    return {
        "mode": "guessed",
        "scramble": job.scramble,
        "fps": round(scan.fps, 2),
        "duration": round(scan.duration, 2),
        "width": scan.width,
        "height": scan.height,
        "moves": [{"move": m, "t": t, "confidence": c} for m, t, c in moves],
        "solved": solved,
        "mirror": mirror,
        "start": job.start if job.start is not None else solve_start,
        "end": job.end if job.end is not None else solve_end,
        "views": [{"t0": v.t0, "t1": v.t1, "labels": v.labels} for v in views],
        "motion": [max(scan.motion[i : i + step]) for i in range(0, len(scan.motion), step)],
        "motion_step": round(step / scan.fps, 4),
        "warnings": scan.warnings + warnings,
    }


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
    # before the first turn no move can be wrong: what doesn't fit there was misread
    first_turn = next((t for m, t in seq if m[0] not in "xyz"), float("inf"))
    views = [v for v in views if (v["t0"] + v["t1"]) / 2 >= first_turn]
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

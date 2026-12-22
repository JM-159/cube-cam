"""HTTP API for the Cube Cam web app.

Run:  uvicorn cubecam.api.main:app --reload --port 8000   (from the backend folder)
"""

from __future__ import annotations

import random
from dataclasses import asdict
from typing import Annotated
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..algs.library import default_library, reload as reload_library
from ..cube.model import SOLVED_COLORS, Cube
from ..cube.notation import fmt, invert, parse
from ..cube.rotations import FACE_MOVES, rotation_for_centers
from ..cube.validate import validate
from ..solvers import optimal
from ..solvers.cfop.solver import solve_cfop


@asynccontextmanager
async def lifespan(app: FastAPI):
    default_library()
    from ..solvers.cfop.cross import distance_table
    from ..vision.jobs import clean_uploads

    clean_uploads()  # videos from a previous run aren't kept

    distance_table()
    optimal.warm_up_async()
    yield


app = FastAPI(title="Cube Cam API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ScrambleIn(BaseModel):
    scramble: str = Field(..., max_length=2000)


class FaceletsIn(BaseModel):
    facelets: str = Field(..., min_length=54, max_length=54, description="54 colour letters, URFDLB order")


class AnalyzeIn(BaseModel):
    scramble: str = Field(..., max_length=2000)
    solution: str = Field(..., max_length=20000, description="moves, optional move@seconds, // comments")
    total_time: float | None = Field(None, gt=0, le=3600)


class SolveIn(FaceletsIn):
    cross_color: str | None = Field(None, description="W/Y/G/B/R/O, 'best', or null for white")
    optimal_timeout: float = Field(2.0, ge=0.2, le=10)


def _check(facelets: str) -> Cube:
    res = validate(facelets)
    if not res.valid:
        raise HTTPException(422, detail={"errors": res.errors, "bad_stickers": res.bad_stickers})
    return Cube(facelets)


def _setup_for(cube: Cube, solution: list[str]) -> tuple[str, bool]:
    """Moves that turn a standard solved cube into ``cube`` (for the 3D player).

    Returns (setup, exact) where exact=False means the colour scheme is not the standard one,
    so the player shows the same position in standard colours.
    """
    end = cube.move(solution) if solution else cube
    centers = "".join(end.s[i] for i in (4, 13, 22, 31, 40, 49))
    rot = rotation_for_centers(centers)
    setup = ([rot] if rot else []) + invert(solution)
    return fmt(setup), rot is not None


@app.get("/api/health")
def health():
    return {"ok": True, "optimal_ready": optimal.is_ready()}


@app.post("/api/cube/from-scramble")
def from_scramble(body: ScrambleIn):
    try:
        moves = parse(body.scramble)
    except ValueError as exc:
        raise HTTPException(422, detail={"errors": [str(exc)]})
    cube = Cube(SOLVED_COLORS).move(moves)
    return {"facelets": cube.s, "scramble": fmt(moves)}


@app.post("/api/cube/validate")
def validate_cube(body: FaceletsIn):
    r = validate(body.facelets)
    return {"valid": r.valid, "errors": r.errors, "bad_stickers": r.bad_stickers}


@app.get("/api/scramble/random")
def random_scramble(length: int = 20):
    """Random-move scramble (no two turns of the same face or same axis back to back)."""
    rng = random.SystemRandom()
    axis = {"U": 0, "D": 0, "R": 1, "L": 1, "F": 2, "B": 2}
    out: list[str] = []
    while len(out) < max(5, min(length, 40)):
        m = rng.choice(FACE_MOVES)
        if out:
            if out[-1][0] == m[0]:
                continue
            if len(out) >= 2 and axis[out[-1][0]] == axis[m[0]] == axis[out[-2][0]]:
                continue
        out.append(m)
    return {"scramble": fmt(out)}


@app.post("/api/solve/optimal")
def solve_optimal(body: SolveIn):
    cube = _check(body.facelets)
    if not optimal.is_ready():
        raise HTTPException(503, detail={"errors": ["The shortest-solution tables are still being prepared (first start only). Try again in a few minutes."]})
    if cube.is_solved():
        return {"moves": [], "length": 0, "setup": "", "exact_colors": True}
    moves = optimal.solve_optimal(cube.relative(), timeout=body.optimal_timeout)
    setup, exact = _setup_for(cube, moves)
    return {"moves": moves, "length": len(moves), "setup": setup, "exact_colors": exact}


@app.post("/api/solve/cfop")
def solve_cfop_route(body: SolveIn):
    cube = _check(body.facelets)
    cc = body.cross_color
    if cc not in (None, "best") and cc not in cube.center_colors().values():
        raise HTTPException(422, detail={"errors": [f"No centre has colour {cc!r}."]})
    if cube.is_solved():
        return {"steps": [], "moves": [], "total_moves": 0, "total_rotations": 0, "setup": "",
                "exact_colors": True, "cross_color": cc}
    sol = solve_cfop(cube, cross_color=cc)
    d = sol.to_dict()
    d["setup"], d["exact_colors"] = _setup_for(cube, sol.moves)
    return d


@app.get("/api/algs")
def algorithms():
    from ..algs.check import report
    from ..algs.pictures import pictures

    lib = default_library()
    drawn = pictures(lib)
    ok, lines, *_ = report(lib)
    sets = {
        name: [
            {"id": c.id, "name": c.name, "group": c.group, "algs": [fmt(a) for a in c.algs],
             "preferred": c.preferred, "source": c.source, **pic}
            for c, pic in zip(cases, drawn[name])
        ]
        for name, cases in lib.cases.items()
    }
    from ..algs.library import CFOP_SETS, SOURCES
    from ..algs.sets import INFO, ORDER

    info = {n: {"title": INFO[n][0], "text": INFO[n][1], "cases": INFO[n][2], "solver": n in CFOP_SETS}
            for n in ORDER if n in sets}
    return {"ok": ok, "report": lines, "sets": sets, "origin": dict(SOURCES), "order": [n for n in ORDER if n in sets],
            "info": info}


@app.post("/api/algs/reload")
def algorithms_reload():
    """Re-read the algorithms (Supabase and the files) after you edit them."""
    lib = reload_library()
    return {"problems": lib.problems}


@app.post("/api/analyze")
def analyze_solve(body: AnalyzeIn):
    from ..analysis.coach import AnalysisError, analyze
    from ..analysis.parse import ParseError

    try:
        return analyze(body.scramble, body.solution, body.total_time)
    except (AnalysisError, ParseError) as exc:
        raise HTTPException(422, detail={"errors": [str(exc)]})


@app.get("/api/analyze/example")
def analyze_example():
    from ..analysis.example import example

    return example()


# ---------------------------------------------------------------------------------------
# solve history (in Supabase when the secret key is set, with a copy on this computer)


class HistoryIn(AnalyzeIn):
    source: str = Field("typed", pattern="^(typed|video)$")
    replace: int | None = Field(None, description="a saved solve this one corrects (moves fixed, time added)")


@app.get("/api/history")
def history_list():
    from .. import history

    solves = history.list_all()
    return {"solves": solves, "trends": history.trends(solves), "stored": history.where()}


@app.post("/api/history")
def history_save(body: HistoryIn):
    from .. import history
    from ..analysis.coach import AnalysisError, analyze
    from ..analysis.parse import ParseError

    try:
        a = analyze(body.scramble, body.solution, body.total_time)
    except (AnalysisError, ParseError) as exc:
        raise HTTPException(422, detail={"errors": [str(exc)]})
    if not a["summary"]["solved"]:
        raise HTTPException(422, detail={"errors": ["Only solves that end solved can be saved. Check the moves first."]})
    try:
        return history.save(body.scramble, body.solution, body.total_time, body.source, a, body.replace)
    except history.StoreError as exc:
        raise HTTPException(503, detail={"errors": [str(exc)]})


@app.get("/api/history/{solve_id}")
def history_get(solve_id: int):
    from .. import history

    s = history.get(solve_id)
    if s is None:
        raise HTTPException(404, detail={"errors": ["That saved solve doesn't exist any more."]})
    return s


@app.delete("/api/history/{solve_id}")
def history_delete(solve_id: int):
    from .. import history

    try:
        gone = history.delete(solve_id)
    except history.StoreError as exc:
        raise HTTPException(503, detail={"errors": [str(exc)]})
    if not gone:
        raise HTTPException(404, detail={"errors": ["That saved solve doesn't exist any more."]})
    return {"deleted": solve_id}


# ---------------------------------------------------------------------------------------
# camera scan

MAX_IMAGE_BYTES = 12 * 1024 * 1024
HEX = r"^#[0-9a-fA-F]{6}$"


class ScanClassifyIn(BaseModel):
    faces: dict[str, list[Annotated[str, Field(pattern=HEX)]] | None] = Field(
        ..., description="U/R/F/D/L/B -> nine '#rrggbb' colours row by row, or null if not scanned"
    )


@app.post("/api/scan/face")
async def scan_face(image: UploadFile = File(...), mode: str = Form("guide")):
    """Read one face from a picture: the camera guide square (mode=guide) or any photo (mode=photo)."""
    import cv2
    import numpy as np

    from ..vision.faces import read_face

    data = await image.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, detail={"errors": ["That picture is too large (over 12 MB). Use a smaller one."]})
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(422, detail={"errors": ["Cube Cam can't open that file. Use a JPEG or PNG picture."]})
    r = read_face(img, guide=mode != "photo")
    if r is None:
        raise HTTPException(
            422,
            detail={"errors": ["Cube Cam couldn't find a cube face in that photo. Take it straight on, with the face filling most of the picture."]},
        )
    return asdict(r)


@app.post("/api/scan/classify")
def scan_classify(body: ScanClassifyIn):
    """Turn the colours read on the scanned faces into sticker letters (all six: a full cube)."""
    from ..vision.colors import classify

    bad = [f for f in body.faces if f not in "URFDLB" or len(f) != 1]
    if bad:
        raise HTTPException(422, detail={"errors": [f"Unknown face {bad[0]!r}; use U R F D L B."]})
    try:
        return asdict(classify(body.faces))
    except ValueError as exc:
        raise HTTPException(422, detail={"errors": [str(exc)]})


# ---------------------------------------------------------------------------------------
# solve video

MAX_VIDEO_BYTES = 1024 * 1024 * 1024  # phone originals in 4K run to several hundred MB
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


async def _save_video(video: UploadFile) -> str:
    import os

    from ..vision import jobs

    ext = os.path.splitext(video.filename or "")[1].lower() or ".mp4"
    if ext not in VIDEO_EXT:
        raise HTTPException(422, detail={"errors": ["Use an MP4, MOV or WebM video."]})
    path = jobs.new_upload_path(ext)
    size = 0
    with open(path, "wb") as f:
        while chunk := await video.read(1 << 20):
            size += len(chunk)
            if size > MAX_VIDEO_BYTES:
                f.close()
                os.remove(path)
                raise HTTPException(413, detail={"errors": ["That video is over 1 GB. Trim it to the solve, or record at a lower resolution."]})
            f.write(chunk)
    return path


@app.post("/api/video/upload")
async def video_prepare(video: UploadFile = File(...)):
    """Upload a video to mark the solve on it first.  Cube Cam makes the copy it reads in the
    background (poll GET /api/video/upload/{id}; play .../file); an analysis can be asked for
    before that is done.  .../quick is for a browser that can't play the original."""
    from ..vision import jobs

    up = jobs.prepare(await _save_video(video))
    return {"id": up.id}


def _upload(upload_id: str):
    from ..vision import jobs

    up = jobs.UPLOADS_DONE.get(upload_id)
    if up is None:
        raise HTTPException(404, detail={"errors": ["That video is no longer on the server. Upload it again."]})
    return up


@app.get("/api/video/upload/{upload_id}")
def video_prepare_status(upload_id: str):
    up = _upload(upload_id)
    return {"id": up.id, "status": up.status, "progress": round(up.progress, 3), "duration": up.duration, "error": up.error}


@app.get("/api/video/upload/{upload_id}/file")
def video_prepare_file(upload_id: str):
    from fastapi.responses import FileResponse

    up = _upload(upload_id)
    if up.status != "ready" or not up.preview:
        raise HTTPException(409, detail={"errors": ["The video is still being prepared."]})
    return FileResponse(up.preview, media_type="video/mp4")


@app.get("/api/video/upload/{upload_id}/quick")
def video_quick_file(upload_id: str):
    """A small copy every browser can play (phones record HEVC), made when first asked for."""
    from fastapi.responses import FileResponse

    from ..vision import jobs

    up = _upload(upload_id)
    try:
        return FileResponse(jobs.quick_copy(up), media_type="video/mp4")
    except Exception as exc:
        raise HTTPException(422, detail={"errors": [f"The video couldn't be prepared ({exc})."]})


@app.post("/api/video")
async def video_upload(
    scramble: str = Form(...),
    solution: str = Form(""),
    video: UploadFile | None = File(None),
    upload_id: str = Form(""),
    start: float | None = Form(None),
    end: float | None = Form(None),
):
    """Analyze a solve video with its scramble; returns a job id to poll.  Send the ``video``,
    or the ``upload_id`` of one prepared with /api/video/upload.  With ``solution`` (the moves
    the person typed), each move is timed from the video; without, the moves are guessed.
    ``start``/``end``: the solve as the person marked it, in seconds (only that part is read)."""
    import os

    from ..vision import jobs

    try:
        parse(scramble)
    except ValueError as exc:
        raise HTTPException(422, detail={"errors": [f"The scramble can't be read: {exc}"]})
    if not scramble.strip():
        raise HTTPException(422, detail={"errors": ["Type the scramble you used for this solve."]})
    if start is not None and end is not None and end <= start:
        raise HTTPException(422, detail={"errors": ["The solve has to end after it starts. Mark the start and end again."]})
    solution = " ".join(line.split("//")[0] for line in solution.splitlines())
    if solution.strip():
        try:
            parse(solution)
        except ValueError as exc:
            raise HTTPException(422, detail={"errors": [f"Your moves can't be read: {exc}"]})
    if upload_id:
        up = _upload(upload_id)
        if up.status == "error":
            raise HTTPException(422, detail={"errors": [up.error or "The video couldn't be prepared."]})
        job = jobs.start(None, scramble, solution.strip() or None, start, end, upload_id=up.id)
        return {"id": job.id}
    if video is None:
        raise HTTPException(422, detail={"errors": ["Choose a video of your solve."]})
    path = await _save_video(video)
    job = jobs.start(path, scramble, solution.strip() or None, start, end)
    return {"id": job.id}


@app.get("/api/video/{job_id}")
def video_status(job_id: str):
    from ..vision import jobs

    job = jobs.JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, detail={"errors": ["That analysis isn't here any more (the server may have restarted). Upload the video again."]})
    progress = job.progress
    if job.status == "preparing" and (up := jobs.UPLOADS_DONE.get(job.upload_id)):
        progress = round(up.progress, 3)
    return {"id": job.id, "status": job.status, "progress": progress, "error": job.error, "result": job.result}


class RetimeIn(BaseModel):
    solution: str = Field(..., max_length=20000)


@app.post("/api/video/{job_id}/align")
def video_retime(job_id: str, body: RetimeIn):
    """Time (edited) typed moves again from the video's readings, without reading it again."""
    from ..vision import jobs
    from ..vision.align import AlignError

    job = jobs.JOBS.get(job_id)
    if job is None or job.scan is None:
        raise HTTPException(404, detail={"errors": ["That video's readings aren't here any more (the server may have restarted). Upload the video again."]})
    try:
        parse(" ".join(line.split("//")[0] for line in body.solution.splitlines()))
        return jobs.timed_result(job, body.solution)
    except (AlignError, ValueError) as exc:
        raise HTTPException(422, detail={"errors": [str(exc)]})


class TimedMoveIn(BaseModel):
    move: str
    t: float


class ViewIn(BaseModel):
    t0: float
    t1: float
    labels: str = Field(..., min_length=54, max_length=54)


class VideoCheckIn(BaseModel):
    scramble: str = Field(..., max_length=2000)
    moves: list[TimedMoveIn] = Field(..., max_length=2000)
    views: list[ViewIn] = Field(default_factory=list, max_length=20000)


@app.post("/api/video/check")
def video_check(body: VideoCheckIn):
    """Replay edited moves: do they solve the cube, and where do they disagree with the video?"""
    from ..vision.jobs import check

    try:
        for m in body.moves:
            parse(m.move)
        return check(body.scramble, [(m.move, m.t) for m in body.moves], [v.model_dump() for v in body.views])
    except ValueError as exc:
        raise HTTPException(422, detail={"errors": [str(exc)]})

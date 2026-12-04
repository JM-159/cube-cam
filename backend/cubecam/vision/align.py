"""Time a typed solve from its video.

The person types the moves they did; the video gives readings of the cube (stickers seen,
in whatever hold).  Every reading is compared with the cube after each prefix of the typed
moves, in any of the 24 holds, and a best path through the solve that only moves forward is
found (dynamic programming).  How much the picture moves tells when turns can have happened:
moves are cheap while it moves and costly while it is still.  Each move is then timed between
the last reading before it and the first reading after it, at the bursts of motion there, and
moves the video contradicts are reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..cube.model import SOLVED_COLORS, Cube
from ..cube.notation import fmt, parse
from .tracker import LETTERS, _rotations, colour_costs_picked as colour_costs
from .video import Observation

STEP_COST = 0.02     # small cost per move passed, so progress isn't rushed
BAD_SHARE = 0.35     # a reading with more than this share of stickers wrong disagrees
BAD_RUN = 5          # ...and this many in a row make a "video disagrees" spot (fewer: false alarms)
MIN_STICKERS = 4     # readings with fewer stickers say too little to count
TURN_GAP = 0.25      # seconds per turn assumed where the video shows nothing (before/after)
STILL_COST = 0.3     # extra cost per move passed while the picture stays still (with motion)
SPEED_COST = 0.5     # cost per move beyond what a person can turn in the time (with motion)
MAX_TPS = 12.0
USE_MOTION_PATH = True
HALF_TURN = 1.6      # a half turn moves the picture about this much more than a quarter turn


@dataclass
class TimedMove:
    move: str
    t: float
    confidence: float | None  # how clearly the video shows this move happened (None: not seen)


@dataclass
class Alignment:
    moves: list[TimedMove]
    solved: bool
    disagreements: list[tuple[float, float, int]]  # (from, to, move index) where the video disagrees
    readings: int
    read_right: float      # share of stickers that fit the typed moves where they were seen
    start: float | None    # first turn
    end: float | None      # last turn
    path: list[tuple[float, float, int]] | None = None  # each reading (from, to, moves done by then)
    costs: list[float] | None = None  # each reading: share of its stickers that don't fit


class AlignError(ValueError):
    pass


def _weight(move: str) -> float:
    return HALF_TURN if move.endswith("2") else 1.0


def _spread(t0: float, t1: float, moves: list[str], motion: np.ndarray | None, fps: float) -> list[float]:
    """Times for moves done between t0 and t1.  Every turn moves the picture and a pause keeps
    it still, so the moves are placed where the motion is: move k goes where the motion added up
    since t0 reaches its share.  Without motion (or with a still picture), evenly."""
    n = len(moves)
    even = [t0 + (t1 - t0) * (k + 1) / (n + 1) for k in range(n)]
    if motion is None or not fps:
        return even
    a, b = int(np.floor(t0 * fps)) + 1, int(np.ceil(t1 * fps))  # motion[i]: change from frame i-1 to i
    b = min(b, len(motion) - 1)
    if b - a < 2:
        return even
    m = motion[a : b + 1]
    if m.sum() <= 1e-6:
        return even
    edges = np.concatenate([[0.0], np.cumsum(m)]) / m.sum()  # at times (a - 1 + k) / fps
    times = (a - 1 + np.arange(len(edges))) / fps
    w = np.array([_weight(mv) for mv in moves])
    share = (np.cumsum(w) - w / 2) / w.sum()
    out = np.interp(share, edges, times)
    return [float(np.clip(t, t0, t1)) for t in out]



def align(
    scramble: str,
    solution: str,
    observations: list[Observation],
    duration: float,
    motion: list[float] | None = None,
    fps: float | None = None,
) -> Alignment:
    """``motion``/``fps``: how much the picture changes at each frame (VideoScan.motion).  With
    it, moves are cheap where the picture moves and costly where it stays still or faster than a
    person can turn, which decides on which side of a stretch without readings each move falls;
    and moves between two readings are placed where the picture moves instead of evenly."""
    solution = " ".join(line.split("//")[0] for line in solution.splitlines())  # comments allowed
    try:
        scr = parse(scramble)
        moves = parse(solution)
    except ValueError as exc:
        raise AlignError(str(exc)) from exc
    if not moves:
        raise AlignError("Type the moves of your solve.")
    start_cube = Cube(SOLVED_COLORS).move(scr)
    states = [start_cube]
    for m in moves:
        states.append(states[-1].move([m]))
    solved = states[-1].is_solved()
    S = np.array([[LETTERS.index(ch) for ch in c.s] for c in states])  # (N+1) x 54
    N = len(S)

    held = colour_costs(observations, False, start_cube.s, merge=False)
    keep = [i for i, v in enumerate(held) if (v.weight > 0).sum() >= MIN_STICKERS]
    held = [held[i] for i in keep]
    V = len(held)
    if V == 0:
        raise AlignError("Cube Cam couldn't read the cube in this video, so it can't time the moves.")
    _, R, _ = _rotations()
    cost = np.ones((V, N))
    for i, v in enumerate(held):
        seen = np.nonzero(v.weight > 0)[0]
        lab = np.array([LETTERS.index(v.labels[j]) for j in seen])
        m = np.stack([(S[:, R[ri][seen]] != lab[None, :]).sum(axis=1) for ri in range(len(R))])  # 24 x N
        cost[i] = m.min(axis=0) / len(seen)

    times = [v.t0 for v in held]
    mot = None
    step = np.full(V, STEP_COST)  # cost per move passed between reading i-1 and i
    cap = np.full(V, np.inf)      # moves a person can do between them
    if motion is not None and fps:
        mot = np.asarray(motion, float)
        read = mot[mot > 0] if (mot > 0).sum() >= 10 else mot  # 0: outside the part of the video read
        floor = float(np.mean(np.sort(read)[: max(3, len(read) // 5)]))  # camera noise when nothing moves
        mot = np.clip(mot - floor, 0, None)
        if USE_MOTION_PATH:
            cum = np.concatenate([[0.0], np.cumsum(mot)])
            at = lambda t: cum[int(np.clip(round(t * fps), 0, len(mot)))]
            per_turn = max(1e-6, (at(times[-1]) - at(times[0])) / max(1, len(moves)))  # motion of a typical turn
            for i in range(1, V):
                amount = at(times[i]) - at(times[i - 1])
                step[i] = STEP_COST + STILL_COST * float(np.exp(-amount / per_turn))
                cap[i] = 1 + MAX_TPS * (times[i] - times[i - 1])

    # best forward-only path through the solve
    kk = np.arange(N)
    diff = kk[None, :] - kk[:, None]  # moves passed: to k (column) from k' (row)
    back = np.where(diff < 0, np.inf, 0.0)
    D = np.full((V, N), np.inf)
    B = np.zeros((V, N), int)
    D[0] = cost[0] + STEP_COST * kk
    for i in range(1, V):
        C = D[i - 1][:, None] + back + step[i] * diff + SPEED_COST * np.clip(diff - cap[i], 0, None)
        B[i] = C.argmin(axis=0)
        D[i] = cost[i] + C[B[i], kk]
    k = int(D[-1].argmin())
    path = [k]
    for i in range(V - 1, 0, -1):
        k = int(B[i, k])
        path.append(k)
    path = path[::-1]

    # time each move between the last reading before it and the first reading after it;
    # moves passed between the same two readings share that gap evenly
    timed: list[TimedMove] = []
    j = 1
    while j <= len(moves):
        before = [t for t, p in zip(times, path) if p < j]
        after = [t for t, p in zip(times, path) if p >= j]
        t0 = before[-1] if before else 0.0
        t1 = after[0] if after else duration
        # all moves sharing this gap
        group = [j]
        while group[-1] < len(moves):
            nxt = group[-1] + 1
            if [t for t, p in zip(times, path) if p < nxt][-1:] == before[-1:] and [t for t, p in zip(times, path) if p >= nxt][:1] == after[:1]:
                group.append(nxt)
            else:
                break
        # before the first or after the last reading: space them at a usual turning speed
        if not after:
            t1 = min(duration, t0 + TURN_GAP * (len(group) + 1))
        if not before:
            t0 = max(0.0, t1 - TURN_GAP * (len(group) + 1))
        placed = _spread(t0, t1, [moves[mj - 1] for mj in group], mot if (before and after) else None, fps or 0.0)
        for g_i, mj in enumerate(group):
            t = placed[g_i]
            # evidence: readings sitting right after this move fit it better than the cube before it
            here = [i for i, p in enumerate(path) if p == mj]
            if here:
                gain = float(np.mean([cost[i, mj - 1] - cost[i, mj] for i in here]))
                conf: float | None = round(float(np.clip(0.5 + 2.5 * gain, 0, 1)), 2)
            else:
                conf = None
            timed.append(TimedMove(moves[mj - 1], round(t, 3), conf))
        j = group[-1] + 1

    # where the video disagrees with the typed moves
    disagree: list[tuple[float, float, int]] = []
    run: list[int] = []
    for i in range(V + 1):
        bad = i < V and cost[i, path[i]] > BAD_SHARE
        if bad:
            run.append(i)
            continue
        if len(run) >= BAD_RUN:
            disagree.append((round(times[run[0]], 2), round(held[run[-1]].t1, 2), int(path[run[0]])))
        run = []
    right = float(np.mean([1 - cost[i, path[i]] for i in range(V)]))
    turns = [m for m in timed if m.move[0] not in "xyz"]
    return Alignment(
        timed,
        solved,
        disagree,
        V,
        round(right, 3),
        turns[0].t if turns else None,
        turns[-1].t if turns else None,
        [(v.t0, v.t1, int(p)) for v, p in zip(held, path)],
        [round(float(cost[i, path[i]]), 4) for i in range(V)],
    )


def guess_last_layer(
    scramble: str,
    solution: str,
    observations: list[Observation],
    duration: float,
    motion: list[float] | None = None,
    fps: float | None = None,
) -> dict:
    """With moves typed at least through F2L: which way of doing OLL and PLL the video shows.

    Every option from analysis/lastlayer.py (already checked to solve the cube) is lined up with
    the readings after F2L; the one whose cube states fit the readings best wins.  If the typed
    moves already include the last layer, they compete too, so the answer says whether the
    video agrees with them.
    """
    from ..analysis.lastlayer import f2l_end, options

    solution = " ".join(line.split("//")[0] for line in solution.splitlines())
    try:
        scr = Cube(SOLVED_COLORS).move(parse(scramble))
        moves = parse(solution)
    except ValueError as exc:
        raise AlignError(str(exc)) from exc
    end = f2l_end(scr, moves)
    if end is None:
        raise AlignError("Type your moves at least up to the end of F2L, so the last layer can be worked out.")
    k, color = end
    f2l_moves, typed_ll = moves[:k], moves[k:]
    typed_solves = bool(typed_ll) and scr.move(moves).is_solved()

    # when F2L ended in the video: time a whole solve, the typed one when it solves the cube, else
    # the typed F2L completed with the shortest guess (without a last layer to explain the
    # readings after F2L, the last F2L moves drift late)
    opts = options(scr.move(f2l_moves), color)
    whole = moves if typed_solves else f2l_moves + (opts[0].moves if opts else [])
    a0 = align(scramble, fmt(whole), observations, duration, motion, fps)
    turns = [m for m in a0.moves[:k] if m.move[0] not in "xyz"]
    t_f2l = turns[-1].t if turns else 0.0
    after = [o for o in observations if o.t >= t_f2l - 0.1]
    base = scramble + " " + fmt(f2l_moves)

    cands = [(o.describe(), o.moves) for o in opts]
    if typed_solves:
        cands.append(({"label": "Your typed moves", "oll": [], "pll": [], "moves": fmt(typed_ll),
                       "move_count": len([m for m in typed_ll if m[0] not in "xyz"]), "typed": True}, typed_ll))
    out = []
    for desc, mv in cands:
        try:
            a = align(base, fmt(mv), after, duration, motion, fps)
        except AlignError:
            continue
        fit = 1.0 - float(np.mean(a.costs)) if a.costs else 0.0
        out.append({**desc, "fit": round(fit, 3), "readings": a.readings, "flags": len(a.disagreements)})
    out.sort(key=lambda d: (-d["fit"], not d.get("typed")))  # a tie goes to what was typed
    readings = out[0]["readings"] if out else 0
    margin = round(out[0]["fit"] - out[1]["fit"], 3) if len(out) > 1 else None
    sure = readings >= 15 and (margin is None or margin >= 0.02)
    typed = next((d for d in out if d.get("typed")), None)
    return {
        "f2l_end_move": k,
        "f2l_end_time": round(t_f2l, 2),
        "best": out[0] if out else None,
        "options": out,
        "readings": readings,
        "margin": margin,
        "sure": sure,
        "typed_fit": typed["fit"] if typed else None,
        "typed_is_best": bool(typed and out and out[0] is typed),
    }

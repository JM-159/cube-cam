"""Time a typed solve from its video.

The person types the moves they did; the video gives readings of the cube (stickers seen,
in whatever hold).  Every reading is compared with the cube after each prefix of the typed
moves, in any of the 24 holds, and a best path through the solve that only moves forward is
found (dynamic programming).  Each move is then timed between the last reading before it and
the first reading after it, and moves the video contradicts are reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..cube.model import SOLVED_COLORS, Cube
from ..cube.notation import parse
from .tracker import LETTERS, _rotations, colour_costs
from .video import Observation

STEP_COST = 0.02     # small cost per move passed, so progress isn't rushed
BAD_SHARE = 0.35     # a reading with more than this share of stickers wrong disagrees
BAD_RUN = 5          # ...and this many in a row make a "video disagrees" spot (fewer: false alarms)
MIN_STICKERS = 4     # readings with fewer stickers say too little to count
TURN_GAP = 0.25      # seconds per turn assumed where the video shows nothing (before/after)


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


class AlignError(ValueError):
    pass


def align(scramble: str, solution: str, observations: list[Observation], duration: float) -> Alignment:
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

    # best forward-only path through the solve
    D = np.full((V, N), np.inf)
    B = np.zeros((V, N), int)
    D[0] = cost[0] + STEP_COST * np.arange(N)
    for i in range(1, V):
        best, bi = np.inf, 0
        for k in range(N):
            cand = D[i - 1, k] + 0.0
            if cand < best:
                best, bi = cand, k
            B[i, k] = bi
            D[i, k] = cost[i, k] + best + STEP_COST * (k - bi)
    k = int(D[-1].argmin())
    path = [k]
    for i in range(V - 1, 0, -1):
        k = int(B[i, k])
        path.append(k)
    path = path[::-1]
    times = [v.t0 for v in held]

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
        for g_i, mj in enumerate(group):
            t = t0 + (t1 - t0) * (g_i + 1) / (len(group) + 1)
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
    )

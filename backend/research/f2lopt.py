"""Step 7 of BRIEF-video-decoding.md: the shortest way to solve each F2L pair (IDA*).

For a cube with the cross done, finds the fewest face turns (HTM, <R,U,L,F,B,D>) that solve one
given pair while keeping the cross and the pairs already solved. Rotations are free (a y turn only
changes how the same turns are written), so the answer is also given written for the hold that
uses the most R and U turns.

Pruning: for each slot, a table of moves needed for (pair corner, pair edge, one cross edge) to all
be home (24^3 entries, one per cross edge), plus the app's cross distance table. The largest of
these is a lower bound, so the first solution found at a depth is optimal.

    .venv/Scripts/python research/f2lopt.py          # advice for samples 3-8 (typed moves)
"""

from __future__ import annotations

import os
import sys
import time
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from cubecam.cube.model import CORNER_FACELETS, EDGE_FACELETS, Cube, move_perm  # noqa: E402
from cubecam.cube.notation import count_moves, fmt, parse  # noqa: E402
from cubecam.cube.rotations import FACE_MOVES, conjugate, down_rotation, to_frame  # noqa: E402
from cubecam.solvers.cfop import cross as X  # noqa: E402

CS = [k for c in CORNER_FACELETS for k in c]   # 24 corner stickers
ES = X.EDGE_STICKERS                           # 24 edge stickers
CPOS = {f: i for i, f in enumerate(CS)}
EPOS = {f: i for i, f in enumerate(ES)}
SLOT_PIECES = {"FR": (4, 8), "FL": (5, 9), "BL": (6, 10), "BR": (7, 11)}  # corner, edge index
MAX_DEPTH = 12
NM = len(FACE_MOVES)
FACE_OF = [m[0] for m in FACE_MOVES]
OPPOSITE = {"U": "D", "D": "U", "R": "L", "L": "R", "F": "B", "B": "F"}


@lru_cache(maxsize=1)
def tables():
    """Where a tracked sticker goes for each move: corner (18 x 24) and edge (18 x 24) tables."""
    ct = np.zeros((NM, 24), int)
    et = np.zeros((NM, 24), int)
    for mi, m in enumerate(FACE_MOVES):
        perm = move_perm(m)
        dest = [0] * 54
        for i, j in enumerate(perm):
            dest[j] = i
        for p, f in enumerate(CS):
            ct[mi, p] = CPOS[dest[f]]
        for p, f in enumerate(ES):
            et[mi, p] = EPOS[dest[f]]
    return ct, et


def home(slot: str) -> tuple[int, int]:
    ci, ei = SLOT_PIECES[slot]
    return CPOS[CORNER_FACELETS[ci][0]], EPOS[EDGE_FACELETS[ei][0]]


@lru_cache(maxsize=None)
def prune(slot: str, xi: int) -> np.ndarray:
    """Moves needed to bring the slot's corner, its edge and cross edge xi home (BFS)."""
    ct, et = tables()
    xt = X.move_table()
    c0, e0 = home(slot)
    x0 = X.SOLVED_POS[xi]
    dist = np.full(24 ** 3, -1, np.int8)
    enc = lambda c, e, x: (c * 24 + e) * 24 + x  # noqa: E731
    start = enc(c0, e0, x0)
    dist[start] = 0
    frontier = np.array([start])
    d = 0
    while frontier.size:
        c, rem = np.divmod(frontier, 576)
        e, x = np.divmod(rem, 24)
        nxt = np.unique(np.concatenate([enc(ct[m, c], et[m, e], xt[m, x]) for m in range(NM)]))
        nxt = nxt[dist[nxt] == -1]
        d += 1
        dist[nxt] = d
        frontier = nxt
    return dist


def locate(cube: Cube, slot: str) -> tuple[int, int]:
    """Where the slot's corner (its D sticker) and edge (its first sticker) are now."""
    rel = cube.relative()
    ci, ei = SLOT_PIECES[slot]
    cw = [rel_home for rel_home in (CORNER_FACELETS[ci])]
    want_c = {"D", *[ch for ch in ("F", "R", "B", "L") if any(_home_letter(f) == ch for f in cw)]}
    want_e = {_home_letter(f) for f in EDGE_FACELETS[ei]}
    c = e = None
    for fl in CORNER_FACELETS:
        if {rel[f] for f in fl} == want_c:
            c = CPOS[next(f for f in fl if rel[f] == "D")]
    lead = _home_letter(EDGE_FACELETS[ei][0])
    for fl in EDGE_FACELETS:
        if {rel[f] for f in fl} == want_e:
            e = EPOS[next(f for f in fl if rel[f] == lead)]
    return c, e


def _home_letter(f: int) -> str:
    return "URFDLB"[f // 9]


def slot_done(cube: Cube, slot: str) -> bool:
    return locate(cube, slot) == home(slot)


def solve_pair(cube: Cube, slot: str, max_depth: int = MAX_DEPTH, keep: set | None = None, faces: str = "URFDLB") -> list[str] | None:
    """Fewest face turns that solve ``slot`` keeping the cross and the ``keep`` slots (cube with
    the cross on D, as held after down_rotation). None if longer than max_depth."""
    ct, et = tables()
    xt = X.move_table()
    xdist = X.distance_table()
    keep = sorted(keep or set())
    slots = [slot] + keep
    homes = [home(s) for s in slots]
    pieces0 = [locate(cube, s) for s in slots]
    cross0 = list(X.cross_state(cube))
    pr = {s: [prune(s, i) for i in range(4)] for s in slots}

    def h(cr, pcs):
        best = int(xdist[X._encode(*cr)])
        for s, (c, e) in zip(slots, pcs):
            for i in range(4):
                v = int(pr[s][i][(c * 24 + e) * 24 + cr[i]])
                if v > best:
                    best = v
        return best

    path: list[int] = []
    allowed = [m for m in range(NM) if FACE_OF[m] in faces]

    def dfs(cr, pcs, g, bound, last):
        hv = h(cr, pcs)
        if g + hv > bound:
            return False
        if hv == 0 and all(p == hm for p, hm in zip(pcs, homes)) and list(cr) == list(X.SOLVED_POS):
            return True
        for m in allowed:
            f = FACE_OF[m]
            if last is not None:
                lf = FACE_OF[last]
                if f == lf or (OPPOSITE[f] == lf and f > lf):
                    continue
            ncr = [int(xt[m, x]) for x in cr]
            npcs = [(int(ct[m, c]), int(et[m, e])) for c, e in pcs]
            path.append(m)
            if dfs(ncr, npcs, g + 1, bound, m):
                return True
            path.pop()
        return False

    for bound in range(h(cross0, pieces0), max_depth + 1):
        if dfs(cross0, pieces0, 0, bound, None):
            return [FACE_MOVES[m] for m in path]
    return None


def friendly(moves: list[str]) -> list[str]:
    """The same turns written after the y rotation that gives the most R/U turns."""
    best = None
    for r in ("", "y", "y2", "y'"):
        mv = conjugate(moves, r) if r else list(moves)
        score = sum(m[0] in "RU" for m in mv) * 2 - sum(m[0] in "BD" for m in mv)
        if best is None or score > best[0]:
            best = (score, ([r] if r else []) + mv)
    return best[1]


HAND_SETS = ("RU", "RUL", "RUF", "RULF")  # finger-friendly turn sets, best first
HAND_EXTRA = 2                            # extra turns allowed for a friendlier solution


def hand_friendly(c2: Cube, slot: str, keep: set, optimal_len: int) -> list[str] | None:
    """The shortest solution using only R, U (then L, F) turns in any of the 4 y holds, at most
    HAND_EXTRA turns longer than optimal; written with its y rotation."""
    best = None
    for faces in HAND_SETS:
        for r in ("", "y", "y2", "y'"):
            cr = c2.move(r) if r else c2
            # slots are named by position: after a y turn the slot sits elsewhere
            cc = cr.center_colors()
            want = {frozenset((c2.center_colors()[a], c2.center_colors()[b])) for a, b in [{"FR": ("F", "R"), "FL": ("F", "L"), "BL": ("B", "L"), "BR": ("B", "R")}[slot]]}
            pos = {frozenset((cc[a], cc[b])): s for s, (a, b) in {"FR": ("F", "R"), "FL": ("F", "L"), "BL": ("B", "L"), "BR": ("B", "R")}.items()}
            target = pos[next(iter(want))]
            kept = set()
            for k in keep:
                a, b = {"FR": ("F", "R"), "FL": ("F", "L"), "BL": ("B", "L"), "BR": ("B", "R")}[k]
                kept.add(pos[frozenset((c2.center_colors()[a], c2.center_colors()[b]))])
            limit = optimal_len + HAND_EXTRA if best is None else len(best) - 1 - (1 if best[0][0] == "y" else 0)
            sol = solve_pair(cr, target, max_depth=limit, keep=kept, faces=faces)
            if sol is not None:
                cand = ([r] if r else []) + sol
                if best is None or count_moves(cand) < count_moves(best):
                    best = cand
        if best is not None:
            return best
    return best


def check(c2: Cube, moves: list[str], slot: str, keep: set) -> bool:
    """The moves really solve the pair and keep the cross and the other solved pairs."""
    from cubecam.solvers.cfop.cross import cross_distance

    after = c2.move(moves)
    # re-hold upright after any y turns in the moves
    from cubecam.cube.rotations import down_rotation as dr
    return cross_distance(after) == 0 and all(_solved_by_colours(c2, after, s) for s in {slot, *keep})


def _solved_by_colours(before: Cube, after: Cube, slot: str) -> bool:
    a, b = {"FR": ("F", "R"), "FL": ("F", "L"), "BL": ("B", "L"), "BR": ("B", "R")}[slot]
    cc = before.center_colors()
    want = frozenset((cc[a], cc[b]))
    ca = after.center_colors()
    for s, (x, y) in {"FR": ("F", "R"), "FL": ("F", "L"), "BL": ("B", "L"), "BR": ("B", "R")}.items():
        if frozenset((ca[x], ca[y])) == want:
            return slot_done(after, s)
    return False


def advise(scramble: str, solution: str) -> list[dict]:
    """For each F2L pair of a typed solve: your moves, the optimal ones, and whether another
    free pair was cheaper to do first."""
    from cubecam.analysis.phases import split

    start = Cube().move(parse(scramble))
    mv = parse(solution)
    ph = split(start, mv)
    out = []
    for seg in ph.segments:
        if seg.key != "f2l" or len(seg.slots) != 1:
            continue
        state = ph.states[seg.start]
        rot = down_rotation(state, ph.cross_color)
        c2 = state.move(rot) if rot else state
        cc = c2.center_colors()
        name = {frozenset((cc[a], cc[b])): s for s, (a, b) in {"FR": ("F", "R"), "FL": ("F", "L"), "BL": ("B", "L"), "BR": ("B", "R")}.items()}
        done = {s for s in SLOT_PIECES if slot_done(c2, s)}
        mine = name[frozenset(seg.slots[0])]
        t = time.time()
        opt = solve_pair(c2, mine, keep=done)
        dt = time.time() - t
        others = {}
        for s in SLOT_PIECES:
            if s in done or s == mine:
                continue
            o = solve_pair(c2, s, keep=done, max_depth=len(opt) - 1 if opt else MAX_DEPTH)
            if o is not None:
                others[s] = o
        hand = hand_friendly(c2, mine, done, len(opt)) if opt else None
        verified = bool(opt) and check(c2, opt, mine, done) and (hand is None or check(c2, hand, mine, done))
        yours = mv[seg.start:seg.end]
        best_other = min(others.items(), key=lambda kv: len(kv[1])) if others else None
        out.append({
            "pair": seg.title,
            "colours": "-".join(sorted(seg.slots[0])),
            "yours": fmt(yours),
            "your_turns": count_moves(yours),
            "optimal": fmt(to_frame(friendly(opt), rot)) if opt else None,
            "optimal_turns": len(opt) if opt else None,
            "saves": count_moves(yours) - len(opt) if opt else None,
            "hand": fmt(to_frame(hand, rot)) if hand else None,
            "hand_turns": count_moves(hand) if hand else None,
            "verified": verified,
            "cheaper_first": (best_other[0], len(best_other[1]), fmt(to_frame(friendly(best_other[1]), rot))) if best_other else None,
            "search_s": round(dt, 2),
        })
    return out


if __name__ == "__main__":
    sys.path.insert(0, "D:/Claude/Cube Cam/Sample Video/scans")
    from cases import CASES

    for n, c in CASES.items():
        t = time.time()
        res = advise(c["scramble"], " ".join(m for _, m in c["steps"]))
        print(f"sample {n} ({time.time()-t:.1f}s)")
        for r in res:
            extra = f"; {r['cheaper_first'][0]} first would take {r['cheaper_first'][1]}" if r["cheaper_first"] else ""
            print(f"  {r['pair']}: yours {r['your_turns']} | optimal {r['optimal_turns']} [{r['optimal']}] | hand-friendly {r['hand_turns']} [{r['hand']}] | checked {r['verified']} | {r['search_s']}s{extra}")

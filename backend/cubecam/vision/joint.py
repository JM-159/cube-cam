"""Tracking a hand-held solve video: how the cube is held and which turns were made, decided
together.

The sticker model gives, each frame, the stickers of the faces it sees and the cube's 3D
orientation, but it can't tell which face is which (a cube looks the same a quarter turn round).
The search keeps, for every candidate history, both the cube (in its own frame, as scrambled)
and how it is held; a hold is paid for by how far the faces would have to jump since the last
view, and by centre colours that don't fit.  So tilting the cube in the hand is never mistaken
for a turn, and a hold that only fits with invented turns loses.  The turns are finally written
the way the person held the cube, with rotations where the hold changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..cube.model import FACES, Cube
from .tracker import (
    LETTERS,
    NCELL,
    Seen,
    Track,
    TrackedMove,
    _front_table,
    _rotations,
    _same,
    _sequences,
    colour_costs_picked as colour_costs,
    combine_rotations,
    tidy,
)
from . import tracker as _T
from .video import Observation

HOLD_CHOICES = 3     # holds tried per view and history (by continuity, and again by fit)
TURN_WEIGHT = 4.0    # cost of the cube's faces suddenly pointing elsewhere (per face, 1 - cos)
TURN_CAP = 0.4      # ...but at most this: holds are cheap (they never change the cube itself)
MOVE_COST = 1.0      # one face turn
VIEW_CAP = 3.0       # one reading can't cost more than this
BEAM = 60            # histories kept after each view
SMALL_VIEW = 4.0     # readings of n stickers count n / (n + this)
MAX_ODD = 99         # skip readings with this many stickers pointing between face directions


@dataclass
class FNode:
    parent: "FNode | None"
    state: np.ndarray        # the cube in its own frame (as scrambled), 54 colour indices
    cost: float
    hold: int                # how it is held (index into _rotations())
    dirs: np.ndarray | None  # where each cube face pointed (camera terms), 6 x 3
    moves: tuple[str, ...]   # face turns in the cube's own frame
    t0: float
    t1: float
    margin: float
    prev: int = 18           # last turn as held (index into FACE_MOVES; 18 = none yet)


USE_PRIOR = False    # (tried: no gain on videos 3 and 4) cost turns by how usual they are in CFOP (movemodel) instead of a flat cost
PRIOR_A = 0.1        # turn cost = PRIOR_A + PRIOR_B * (-log probability given the previous turn)
PRIOR_B = 0.45


@lru_cache(maxsize=1)
def _seq_index() -> np.ndarray:
    """Every searched sequence as face-turn indices (cube frame), padded with -1: K x 4."""
    from ..cube.rotations import FACE_MOVES

    seqs, _, _ = _sequences()
    out = -np.ones((len(seqs), 4), int)
    for k, sq in enumerate(seqs):
        for j, m in enumerate(sq):
            out[k, j] = FACE_MOVES.index(m)
    return out


@lru_cache(maxsize=1)
def _held_turns() -> np.ndarray:
    """conv[ri, m]: cube-frame face turn m written as the person holds the cube under hold ri."""
    from ..cube.rotations import FACE_MOVES, conjugate

    rots, _, _ = _rotations()
    conv = np.zeros((len(rots), 18), int)
    for ri, r in enumerate(rots):
        for m, name in enumerate(FACE_MOVES):
            conv[ri, m] = FACE_MOVES.index(conjugate([name], r)[0]) if r else m
    return conv


@lru_cache(maxsize=None)
def _prior(ri: int, prev: int) -> tuple[np.ndarray, np.ndarray]:
    """(cost of every sequence, last held turn of every sequence) under hold ri after turn prev."""
    from .movemodel import bigram_nll

    nll = bigram_nll()
    idx = _seq_index()
    held = np.where(idx >= 0, _held_turns()[ri][np.maximum(idx, 0)], -1)
    cost = np.zeros(len(idx))
    last = np.full(len(idx), prev)
    for j in range(4):
        ok = held[:, j] >= 0
        cost[ok] += PRIOR_A + PRIOR_B * nll[last[ok], held[ok, j]]
        last[ok] = held[ok, j]
    return cost, last


def _hold_faces() -> np.ndarray:
    """H[ri, c]: the held face that shows cube face c under hold ri."""
    _, R, _ = _rotations()
    H = np.zeros((len(R), 6), int)
    for ri in range(len(R)):
        for hk in range(6):
            H[ri, R[ri][hk * 9 + 4] // 9] = hk
    return H


def _search(start: str, views: list[Seen], mats: list, beam: int | None = None, per_parent: int = 6) -> tuple[FNode, bool]:
    from ..tracking.faces3d import CANON

    beam = beam or BEAM
    seqs, P, _ = _sequences()
    _, R, _ = _rotations()
    H = _hold_faces()
    canon = np.array([CANON[f] for f in FACES])
    rows = np.arange(NCELL)[None, :]
    st0 = np.array([LETTERS.index(c) for c in start], np.int8)
    nodes = [FNode(None, st0, 0.0, 0, None, (), 0.0, 0.0, 1.0)]
    last_t = 0.0
    for s, M in zip(views, mats):
        dirs_now = None if M is None else (np.asarray(M) @ canon.T).T  # held face directions now
        held_c = [hk * 9 + 4 for hk in range(6) if s.weight[hk * 9 + 4] > 0]
        seen = s.weight > 0
        cand: list[FNode] = []
        for n in nodes:
            hc = np.zeros(len(R))
            for ri in range(len(R)):
                for ci in held_c:
                    hc[ri] += 1.5 * s.cost[ci, n.state[R[ri][ci]]]
            if dirs_now is not None and n.dirs is not None:
                gap = max(0.0, s.t0 - last_t)
                wgt = TURN_WEIGHT / (1.0 + gap / 0.25)
                hc += np.minimum(wgt * (1 - (dirs_now[H] * n.dirs[None, :, :]).sum(axis=2)).sum(axis=1), TURN_CAP)
            elif n.dirs is None:  # first views: before the solve the cube is the scrambled one
                for ri in range(len(R)):
                    hc[ri] += 0.5 * float((s.cost[np.arange(54), n.state[R[ri]]] * seen).sum())
            # Every hold with up to three turns (the right hold may only fit after the turns),
            # then four turns for the few most promising holds.
            outs = []
            best_per_hold = []
            for ri in range(len(R)):
                ccost = np.zeros_like(s.cost)
                ccost[R[ri]] = s.cost * s.weight[:, None]  # the reading in the cube's own frame
                Pf, idx_sub, lens = _front_table(3)
                turn_cost = _prior(int(ri), n.prev)[0][idx_sub] if USE_PRIOR else MOVE_COST * lens
                c = np.minimum(ccost[rows, n.state[Pf]].sum(axis=1), VIEW_CAP) + turn_cost + hc[ri]
                top = np.argpartition(c, min(per_parent, len(c) - 1))[:per_parent]
                for k in top:
                    outs.append((float(c[k]), int(ri), int(idx_sub[k])))
                best_per_hold.append((float(c[top].min() - hc[ri]), ri, ccost))
            best_per_hold.sort(key=lambda x: x[0])
            for resid, ri, ccost in best_per_hold[:HOLD_CHOICES]:
                if resid <= 1.5:
                    continue
                Pf, idx_sub, lens = _front_table(4)
                turn_cost = _prior(int(ri), n.prev)[0][idx_sub] if USE_PRIOR else MOVE_COST * lens
                c = np.minimum(ccost[rows, n.state[Pf]].sum(axis=1), VIEW_CAP) + turn_cost + hc[ri]
                top = np.argpartition(c, min(per_parent, len(c) - 1))[:per_parent]
                for k in top:
                    outs.append((float(c[k]), int(ri), int(idx_sub[k])))
            outs.sort()
            for j, (c, ri, k) in enumerate(outs[:per_parent]):
                margin = (outs[1][0] - c) if (j == 0 and len(outs) > 1) else 0.0
                nd = n.dirs if dirs_now is None else dirs_now[H[ri]]
                prev = int(_prior(int(ri), n.prev)[1][k]) if USE_PRIOR else n.prev
                cand.append(FNode(n, n.state[P[k]], n.cost + c, ri, nd, seqs[k], last_t, s.t0, margin, prev))
        if not cand:
            continue
        cand.sort(key=lambda x: x.cost)
        keep: list[FNode] = []
        keys: set = set()
        for c in cand:
            key = c.state.tobytes()  # one hold per cube state: holds are cheap, don't let them crowd out turns
            if key in keys:
                continue
            keys.add(key)
            keep.append(c)
            if len(keep) >= beam:
                break
        nodes = keep
        last_t = s.t1
    solved = [n for n in nodes if Cube("".join(LETTERS[i] for i in n.state)).is_solved()]
    return (solved[0], True) if solved else (nodes[0], False)


def _views(start: str, observations: list[Observation], held: list[Seen] | None = None) -> tuple[list[Seen], list]:
    """Held-frame readings, repeated views merged (keeping the first orientation of each run).
    ``held``: one per observation, when the colours are already known."""
    if held is None:
        observations = [o for o in observations if getattr(o, "odd", 0) < MAX_ODD]  # skip layers mid-turn
        held = colour_costs(observations, False, start, merge=False)
    views: list[Seen] = []
    mats: list = []
    for v, o in zip(held, observations):
        if views and _same(views[-1].labels, v.labels):
            m = views[-1]
            m.t1 = v.t0
            m.cost = np.where(m.weight[:, None] > 0, (m.cost + v.cost) / 2, v.cost)
            m.weight = np.maximum(m.weight, v.weight)  # repeated frames confirm a reading, they don't make it count more
            m.labels = "".join(a if a != "?" else b for a, b in zip(m.labels, v.labels))
            m.frames += 1
        else:
            views.append(Seen(v.t0, v.t1, v.cost.copy(), v.weight.copy(), v.labels, 1))
            mats.append(o.rotation)
    # Plain counts: a sticker read as another colour costs 1 (red/orange, which the light mixes
    # up, half), whatever the exact shades; graded scores of right stickers otherwise add up.
    ro = {LETTERS.index("R"), LETTERS.index("O")}
    for v in views:
        hard = np.ones((54, 6))
        for i, ch in enumerate(v.labels):
            if ch == "?":
                continue
            k = LETTERS.index(ch)
            hard[i, k] = 0.0
            if k in ro:
                hard[i, list(ro - {k})[0]] = 0.5
        v.cost = hard
        n_seen = sum(c != "?" for c in v.labels)
        # small partial readings are the least reliable: a 5-sticker reading counts about half
        v.weight = (np.array([c != "?" for c in v.labels])).astype(float) * (n_seen / (n_seen + SMALL_VIEW))
    if _T.MIN_FRAMES > 1 and sum(m.frames >= _T.MIN_FRAMES for m in views) >= 10:
        pairs = [(v, M) for v, M in zip(views, mats) if v.frames >= _T.MIN_FRAMES]
        views, mats = [p[0] for p in pairs], [p[1] for p in pairs]
    return views, mats


def track_joint(start: str, observations: list[Observation]) -> Track:
    from ..cube.notation import fmt, invert, parse
    from ..cube.rotations import conjugate

    rots, _, _ = _rotations()
    views, mats = _views(start, observations)
    node, solved = _search(start, views, mats)
    chain = []
    n = node
    while n is not None and n.parent is not None:
        chain.append(n)
        n = n.parent
    out: list[TrackedMove] = []
    cur = 0
    for n in reversed(chain):
        conf = float(np.clip(n.margin / 2.0, 0, 1))
        if n.hold != cur and n.moves:  # write a rotation only when turns follow it
            step = combine_rotations(fmt(invert(parse(rots[cur]))) if rots[cur] else "", rots[n.hold])
            for tok in step.split():
                out.append(TrackedMove(tok, round(n.t0, 3), round(conf, 2)))
            cur = n.hold
        span = max(n.t1 - n.t0, 0.05)
        for j, m in enumerate(n.moves):
            mh = conjugate([m], rots[cur])[0] if rots[cur] else m
            out.append(TrackedMove(mh, round(n.t0 + span * (j + 1) / (len(n.moves) + 1), 3), round(conf, 2)))
    return Track(tidy(out), solved, round(node.cost, 2), False, len(views))


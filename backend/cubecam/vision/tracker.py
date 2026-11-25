"""Work out the moves of a solve from what the camera saw.

We know where the solve starts (the scramble) and, at still moments, the colours of the face
turned to the camera.  A beam search keeps the most likely move histories: between two
observations it tries every short sequence of face turns (up to four), together with a cube
rotation when the front centre changed, and scores how well the predicted front face matches
what was seen, plus a small cost per move so that the simplest explanation wins.

Only one face is seen, so some moves are invisible (a B turn, say) until later; the result
is a first guess with a confidence per move, meant to be checked and fixed by the person.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..cube.model import FACES, Cube, move_perm, seq_perm
from ..cube.notation import _base_power, _make
from ..cube.rotations import FACE_MOVES, combine_rotations, orientations, to_frame
from .colors import PROTOTYPES, dist, hex_to_rgb, to_lab
from .video import Observation

LETTERS = "WYGBRO"
# every sticker of the cube as held (54, in facelet order); a view fills in those it saw
FRONT = np.arange(54)
NCELL = 54
TOP_WEIGHT = 0.5  # the slanted top face read by the classic reader is less reliable
CENTRES = (4, 13, 22, 31, 40, 49)
_MIRROR = np.array([FACES.index({"R": "L", "L": "R"}.get(f, f)) * 9 + r * 3 + (2 - c) for f in FACES for r in range(3) for c in range(3)])
MOVE_COST = 0.55
ROT_COST = 0.4      # per rotation token; z rotations (rare in CFOP) cost more
Z_COST = 0.8
VIEW_CAP = 3.0      # one view can't cost more than this: a misread view shouldn't force moves
REJECT = 45.0  # Lab distance beyond which a cell is not a sticker colour (a hand, a shadow)


# ---------------------------------------------------------------------------------------
# what was seen


@dataclass
class Seen:
    t0: float          # first and last time this view was seen without change
    t1: float
    cost: np.ndarray   # 54 x 6: how badly each colour letter fits each sticker (0 good .. 1 bad)
    weight: np.ndarray  # 54: how much each sticker counts (0 = not seen)
    labels: str        # best letter per cell ("?" unknown), for display / merging
    frames: int = 1    # how many frames in a row showed this view


def colour_costs(observations: list[Observation], mirror: bool = False) -> list[Seen]:
    """Turn raw colours into per-letter costs, with references learnt from the whole video."""
    if not observations:
        return []
    cells = [_cells(o) for o in observations]
    rgb = np.array([[hex_to_rgb(h) for h in c[0]] for c in cells], np.float64)  # N x 54 x 3
    lab = to_lab(rgb.reshape(-1, 3)).reshape(len(observations), NCELL, 3)
    seen = np.array([c[1] > 0 for c in cells])
    cw = np.array([c[1] for c in cells])
    refs = to_lab(np.array([PROTOTYPES[c] for c in LETTERS]))
    pts = lab[seen]
    for _ in range(12):  # k-means from the typical colours, ignoring things that aren't stickers
        d = dist(pts[:, None, :], refs[None, :, :])
        a = d.argmin(axis=1)
        ok = d.min(axis=1) < REJECT
        for k in range(6):
            sel = ok & (a == k)
            if sel.sum() >= 3:
                refs[k] = pts[sel].mean(axis=0)
    out: list[Seen] = []
    for o, L, wc in zip(observations, lab, cw):
        d = dist(L[:, None, :], refs[None, :, :])  # 54 x 6
        dmin = d.min(axis=1)
        cost = np.clip((d - dmin[:, None]) / 20.0, 0, 1)
        w = wc * (dmin < REJECT)
        labels = "".join(LETTERS[k] if wi > 0 else "?" for k, wi in zip(d.argmin(axis=1), w))
        if mirror:
            cost, w, labels = cost[_MIRROR], w[_MIRROR], "".join(labels[i] for i in _MIRROR)
        out.append(Seen(o.t, o.t, cost, w, labels))
    # Merge runs of the same view (a cube at rest seen on several frames).
    merged: list[Seen] = []
    for s in out:
        if merged and _same(merged[-1].labels, s.labels):
            m = merged[-1]
            m.t1 = s.t0
            m.cost = np.where(m.weight[:, None] > 0, (m.cost + s.cost) / 2, s.cost)
            m.weight = np.minimum(m.weight + s.weight * 0.5, 2.0)
            m.labels = "".join(a if a != "?" else b for a, b in zip(m.labels, s.labels))
            m.frames += 1
        else:
            merged.append(s)
    return merged


def _cells(o: Observation) -> tuple[list[str], np.ndarray]:
    """All 54 stickers of a view: colours and weights (0 where not seen)."""
    cols = ["#808080"] * 54
    w = np.zeros(54)
    faces = o.faces if o.faces else {"F": (o.colors, o.seen), **({"U": (o.top, o.top_seen)} if o.top else {})}
    for name, (c9, s9) in faces.items():
        base = FACES.index(name) * 9
        weight = TOP_WEIGHT if (not o.faces and name == "U") else 1.0
        for k in range(9):
            cols[base + k] = c9[k]
            w[base + k] = weight if s9[k] else 0.0
    return cols, w


def _same(a: str, b: str) -> bool:
    both = [(x, y) for x, y in zip(a, b) if x != "?" and y != "?"]
    return len(both) >= 3 and all(x == y for x, y in both)


# ---------------------------------------------------------------------------------------
# move tables


@lru_cache(maxsize=1)
def _sequences(depth: int = 4):
    """Every distinct effect of up to ``depth`` face turns: (moves, perm), shortest first."""
    seen: dict[bytes, tuple[str, ...]] = {}
    perms: list[np.ndarray] = []
    seqs: list[tuple[str, ...]] = []
    axis = {"U": 0, "D": 0, "R": 1, "L": 1, "F": 2, "B": 2}
    frontier = [((), np.arange(54))]
    for level in range(depth + 1):
        nxt = []
        for moves, p in frontier:
            key = p.astype(np.int8).tobytes()
            if key in seen:
                continue
            seen[key] = moves
            perms.append(p)
            seqs.append(moves)
            if level == depth:
                continue
            for m in FACE_MOVES:
                if moves:
                    last = moves[-1][0]
                    if m[0] == last or (axis[m[0]] == axis[last] and "UDRLFB".index(m[0]) < "UDRLFB".index(last)):
                        continue
                nxt.append((moves + (m,), p[np.array(move_perm(m))]))
        frontier = nxt
    P = np.array(perms, np.int16)
    lengths = np.array([len(s) for s in seqs])
    return seqs, P, lengths


@lru_cache(maxsize=1)
def _rotations():
    rots = [""] + [r for r in orientations().values() if r]
    perms = np.array([seq_perm(r.split()) if r else tuple(range(54)) for r in rots], np.int16)
    costs = np.array([ROT_COST * len(r.split()) + (Z_COST if "z" in r else 0.0) for r in rots])
    return rots, perms, costs


# ---------------------------------------------------------------------------------------
# search


@dataclass
class Node:
    parent: "Node | None"
    state: np.ndarray  # 54 colour indices into LETTERS
    cost: float
    rot: str
    moves: tuple[str, ...]
    t0: float
    t1: float
    margin: float


@dataclass
class TrackedMove:
    move: str
    t: float
    confidence: float


@dataclass
class Track:
    moves: list[TrackedMove]
    solved: bool
    cost: float
    mirror: bool
    views: int


@lru_cache(maxsize=4)
def _front_table(max_depth: int):
    seqs, P, lengths = _sequences()
    sub = lengths <= max_depth
    return P[sub][:, FRONT], np.nonzero(sub)[0], lengths[sub].astype(np.float64)


def _expand(node: Node, s: Seen, seqs, P, lengths, rots, R, RC, per_parent: int, max_depth: int, centres: bool = True) -> list[Node]:
    seen_c = [c for c in CENTRES if centres and s.weight[c] > 0]  # centres seen
    out: list[tuple[float, int, int]] = []
    Pf, idx_sub, lens = _front_table(max_depth)
    rows = np.arange(NCELL)[None, :]
    wcost = s.cost * s.weight[:, None]  # 54 x 6
    for ri, rot in enumerate(rots):
        st = node.state[R[ri]]
        fits = all(s.cost[c, st[c]] <= 0.5 for c in seen_c)
        if not fits or (ri and not seen_c):
            continue  # a rotation only when a centre shows the cube was turned
        front = st[Pf]  # K x 54
        c = np.minimum(wcost[rows, front].sum(axis=1), VIEW_CAP)
        c = c + MOVE_COST * lens + RC[ri]
        top = np.argpartition(c, min(per_parent, len(c) - 1))[:per_parent]
        for k in top:
            out.append((float(c[k]), ri, int(idx_sub[k])))
    if not out and centres:  # a misread centre ruled out every turn of the cube: ignore centres
        return _expand(node, s, seqs, P, lengths, rots, R, RC, per_parent, max_depth, centres=False)
    out.sort()
    children = []
    for j, (c, ri, k) in enumerate(out[:per_parent]):
        margin = (out[1][0] - c) if (j == 0 and len(out) > 1) else 0.0
        st = node.state[R[ri]][P[k]]
        children.append(Node(node, st, node.cost + c, rots[ri], seqs[k], 0, s.t0, margin))
    return children


def _run(start: str, views: list[Seen], beam: int = 20, per_parent: int = 6) -> tuple[Node, bool]:
    seqs, P, lengths = _sequences()
    rots, R, RC = _rotations()
    st = np.array([LETTERS.index(c) for c in start], np.int8)
    nodes = [Node(None, st, 0.0, "", (), 0.0, 0.0, 1.0)]
    last_t = 0.0
    for s in views:
        cand: list[Node] = []
        for n in nodes:
            kids = _expand(n, s, seqs, P, lengths, rots, R, RC, per_parent, 3)
            if kids and kids[0].cost - n.cost > 1.5:  # nothing short explains it: look deeper
                kids = _expand(n, s, seqs, P, lengths, rots, R, RC, per_parent, 4)
            for k in kids:
                k.t0 = last_t
            cand.extend(kids)
        if not cand:
            continue
        cand.sort(key=lambda x: x.cost)
        seen_states: set[bytes] = set()
        nodes = []
        for c in cand:
            key = c.state.tobytes()
            if key in seen_states:
                continue
            seen_states.add(key)
            nodes.append(c)
            if len(nodes) >= beam:
                break
        last_t = s.t1
    solved = [n for n in nodes if Cube("".join(LETTERS[i] for i in n.state)).is_solved()]
    return (solved[0], True) if solved else (nodes[0], False)


def _history(node: Node) -> list[TrackedMove]:
    chain = []
    while node is not None and node.parent is not None:
        chain.append(node)
        node = node.parent
    out: list[TrackedMove] = []
    for n in reversed(chain):
        items = n.rot.split() + list(n.moves)
        if not items:
            continue
        conf = float(np.clip(n.margin / 2.0, 0, 1))
        span = max(n.t1 - n.t0, 0.05)
        for j, m in enumerate(items):
            out.append(TrackedMove(m, round(n.t0 + span * (j + 1) / (len(items) + 1), 3), round(conf, 2)))
    return out


def tidy(moves: list[TrackedMove]) -> list[TrackedMove]:
    """Write the guess the way a person would: drop a rotation that is undone a few turns
    later (rewriting the turns in between), merge turns of the same layer and joined rotations."""
    out = list(moves)
    rot = lambda m: m.move[0] in "xyz"
    changed = True
    while changed:
        changed = False
        idx = [i for i, m in enumerate(out) if rot(m)]
        for a, b in zip(idx, idx[1:]):
            if b - a - 1 <= 4 and combine_rotations(out[a].move, out[b].move) == "":
                mid = out[a + 1 : b]
                new = to_frame([m.move for m in mid], out[a].move)
                out = out[:a] + [TrackedMove(n, m.t, m.confidence) for n, m in zip(new, mid)] + out[b + 1 :]
                changed = True
                break
        if changed:
            continue
        for i in range(len(out) - 1):
            a, b = out[i], out[i + 1]
            conf = min(a.confidence, b.confidence)
            if rot(a) and rot(b):
                r = combine_rotations(a.move, b.move)
                if " " in r:
                    continue
                out = out[:i] + ([TrackedMove(r, a.t, conf)] if r else []) + out[i + 2 :]
            else:
                (ba, pa), (bb, pb) = _base_power(a.move), _base_power(b.move)
                if rot(a) or rot(b) or ba != bb:
                    continue
                m = _make(ba, (pa + pb) % 4)
                out = out[:i] + ([TrackedMove(m, a.t, conf)] if m else []) + out[i + 2 :]
            changed = True
            break
    return out


def track(start: str, observations: list[Observation]) -> Track:
    """``start``: the scrambled cube's 54 colours (as held when scrambled: white top, green front)."""
    if not observations:
        return Track([], False, 0.0, False, 0)
    # A selfie camera can save the picture mirrored: decide from the first part of the video.
    trial = {m: _run(start, colour_costs(observations, m)[:15], beam=10)[0].cost for m in (False, True)}
    mirror = trial[True] < trial[False]
    views = colour_costs(observations, mirror)
    node, solved = _run(start, views)
    return Track(tidy(_history(node)), solved, round(node.cost, 2), mirror, len(views))

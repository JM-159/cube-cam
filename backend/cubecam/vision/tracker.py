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
PRESOLVE = 2.0  # seconds at the start when the cube is still the scrambled one (inspection)
MIN_FRAMES = 1  # views must repeat on this many frames in a row to count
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


def _calibrate(lab: np.ndarray, seen: np.ndarray, refs: np.ndarray, start: str, mirror: bool, times: list[float]) -> np.ndarray:
    """Learn the cube's colours in this video's light from the moments before the solve: the
    scrambled cube is known, so once we see which way it is held, every sticker seen then has
    a known colour.  Red and orange are treated as one while finding the hold, since that is
    exactly the pair the light confuses."""
    _, R, _ = _rotations()
    st = np.array([LETTERS.index(c) for c in start])
    held = st[R]  # 24 x 54: the start as seen in each hold
    same = np.arange(6)
    same[LETTERS.index("O")] = LETTERS.index("R")
    samples: list[list[np.ndarray]] = [[] for _ in range(6)]
    t_end = times[0] + 2.5
    for L, s_, t in zip(lab, seen, times):
        if t > t_end:
            break
        if mirror:
            L, s_ = L[_MIRROR], s_[_MIRROR]
        cells = np.nonzero(s_)[0]
        if len(cells) < 5:
            continue
        guess = dist(L[cells][:, None, :], refs[None, :, :]).argmin(axis=1)
        score = (same[held[:, cells]] == same[guess][None, :]).mean(axis=1)
        h = int(score.argmax())
        if score[h] < 0.8 or (score >= score[h] - 1e-9).sum() > 1:
            continue  # not sure how it's held
        for c, letter in zip(cells, held[h, cells]):
            samples[letter].append(L[c])
    out = refs.copy()
    for k in range(6):
        if len(samples[k]) >= 3:
            out[k] = np.median(np.array(samples[k]), axis=0)
    return out


def colour_costs(observations: list[Observation], mirror: bool = False, start: str | None = None, merge: bool = True) -> list[Seen]:
    """Turn raw colours into per-letter costs, with references learnt from the whole video
    (and, given the scrambled cube ``start``, from the moments before the solve)."""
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
    if start:
        refs = _calibrate(lab, seen, refs, start, mirror, [o.t for o in observations])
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
    return _merge(out) if merge else out


PICK_SECONDS = 1.5  # readings this long from the start show the still-scrambled cube (video.LEAD)


def _presolve_fit(views: list[Seen], start: str) -> float:
    """Share of the stickers read in the first PICK_SECONDS that match the scrambled cube
    (each reading in the hold that fits it best)."""
    _, R, _ = _rotations()
    st = np.array([LETTERS.index(c) for c in start])
    t_end = views[0].t0 + PICK_SECONDS if views else 0.0
    right = total = 0
    for v in views:
        if v.t0 > t_end:
            break
        idx = [i for i, ch in enumerate(v.labels) if ch != "?"]
        if len(idx) < 4:
            continue
        lab = np.array([LETTERS.index(v.labels[i]) for i in idx])
        right += int((st[R[:, idx]] == lab).sum(axis=1).max())
        total += len(idx)
    return right / total if total else 0.0


def colour_costs_picked(observations: list[Observation], mirror: bool = False, start: str | None = None, merge: bool = True) -> list[Seen]:
    """colour_costs, with the colour references chosen per video: calibrated from the scrambled
    cube, or the typical colours alone - whichever makes the readings before the solve match
    the scrambled cube best.  Calibration helps on some cubes and lighting and hurts on others
    (a stickerless cube's white read as blue); choosing per video cut misread stickers from
    12% to 10% on six solve videos (backend/research/NOTES.md, step 3).  Needs no typed moves."""
    if start is None:
        return colour_costs(observations, mirror, None, merge)
    a = colour_costs(observations, mirror, start, merge=False)
    b = colour_costs(observations, mirror, None, merge=False)
    best = a if _presolve_fit(a, start) >= _presolve_fit(b, start) else b
    return _merge(best) if merge else best


def _merge(out: list[Seen]) -> list[Seen]:
    """Merge runs of the same view (a cube at rest seen on several frames)."""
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
    if MIN_FRAMES > 1 and sum(m.frames >= MIN_FRAMES for m in merged) >= 10:
        merged = [m for m in merged if m.frames >= MIN_FRAMES]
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


def _run(start: str, views: list[Seen], beam: int = 20, per_parent: int = 6, rotations: bool = True) -> tuple[Node, bool]:
    seqs, P, lengths = _sequences()
    rots, R, RC = _rotations()
    if not rotations:  # views already in the cube's own frame: no turning of the whole cube
        rots, R, RC = rots[:1], R[:1], RC[:1]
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


def mirrored(start: str, observations: list[Observation]) -> bool:
    """A selfie camera can save the picture mirrored: decide from the first part of the video."""
    trial = {m: _run(start, colour_costs(observations, m, start)[:15], beam=10)[0].cost for m in (False, True)}
    return trial[True] < trial[False]


def track(start: str, observations: list[Observation]) -> Track:
    """``start``: the scrambled cube's 54 colours (as held when scrambled: white top, green front)."""
    if not observations:
        return Track([], False, 0.0, False, 0)
    mirror = mirrored(start, observations)
    views = colour_costs(observations, mirror, start)
    node, solved = _run(start, views)
    return Track(tidy(_history(node)), solved, round(node.cost, 2), mirror, len(views))


# ---------------------------------------------------------------------------------------
# following the cube's orientation (sticker model): track in the cube's own frame


def _follow(views: list[Seen], rotations: list, start: str) -> list[int]:
    """For each view, which of the 24 ways the cube is held (index into _rotations()).

    The model gives the cube's orientation every frame but can't tell its faces apart (a cube
    looks the same turned a quarter), so the faces are named by keeping each one pointing
    where it pointed a moment ago, checked against the centre colours seen, which never move.
    The first views are matched against the known scrambled cube instead."""
    from ..tracking.faces3d import CANON

    rots, R, _ = _rotations()
    st = np.array([LETTERS.index(c) for c in start])
    centre_of = {FACES[k]: k * 9 + 4 for k in range(6)}
    canon = np.array([CANON[f] for f in FACES])  # 6 x 3, held face directions in camera terms
    # for each hold, which held face shows each cube face: cube face c at held face H[ri, c]
    H = np.zeros((len(R), 6), int)
    for ri in range(len(R)):
        for hk in range(6):
            H[ri, R[ri][hk * 9 + 4] // 9] = hk
    out: list[int] = []
    prev_dir = None
    prev_t = None
    for v, rot in zip(views, rotations):
        cost = np.zeros(len(R))
        for ri in range(len(R)):
            # centres: the held face's centre must look like the cube face's own centre colour
            for hk in range(6):
                ci = hk * 9 + 4
                if v.weight[ci] > 0:
                    cost[ri] += 1.5 * v.cost[ci, st[R[ri][ci]]]
            if prev_dir is None or rot is None or v.t0 < views[0].t0 + PRESOLVE:
                # before the solve the cube is the scrambled one: compare everything seen with it
                seen = v.weight > 0
                cost[ri] += 0.5 * float((v.cost[np.arange(54), st[R[ri]]] * seen).sum())
        if rot is not None and prev_dir is not None:
            dirs = (np.asarray(rot) @ canon.T).T  # held face directions now
            gap = max(0.0, v.t0 - prev_t)
            wgt = 4.0 / (1.0 + gap / 0.25)
            for ri in range(len(R)):
                now = dirs[H[ri]]  # cube face directions now under this hold
                cost[ri] += wgt * float((1 - (now * prev_dir).sum(axis=1)).sum())
        ri = int(cost.argmin())
        out.append(ri)
        if rot is not None:
            prev_dir = (np.asarray(rot) @ canon.T).T[H[ri]]
            prev_t = v.t1
    return out


def _to_cube(v: Seen, perm: np.ndarray) -> Seen:
    """A view of the held cube rewritten in the cube's own frame."""
    cost = np.zeros_like(v.cost)
    w = np.zeros_like(v.weight)
    lab = ["?"] * 54
    cost[perm] = v.cost
    w[perm] = v.weight
    for i, j in enumerate(perm):
        lab[j] = v.labels[i]
    return Seen(v.t0, v.t1, cost, w, "".join(lab), v.frames)


def track_followed(start: str, observations: list[Observation]) -> tuple[Track, list[tuple[float, int]]]:
    """Track a hand-held video: name faces by following the cube's orientation, then search
    for face turns in the cube's own frame (no whole-cube rotations needed), and finally write
    the turns as the person held the cube.  Returns the track and the hold over time."""
    from ..cube.notation import fmt, invert, parse
    from ..cube.rotations import conjugate

    rots, R, _ = _rotations()
    held = colour_costs(observations, False, start, merge=False)
    rotations = [o.rotation for o in observations]
    holds = _follow(held, rotations, start)
    cube_views = _merge([_to_cube(v, R[ri]) for v, ri in zip(held, holds)])
    node, solved = _run(start, cube_views, rotations=False)
    turns = tidy(_history(node))
    times = [v.t0 for v in held]

    def hold_at(t: float) -> int:
        k = int(np.searchsorted(times, t, side="right")) - 1
        window = holds[max(0, k - 8) : k + 1] or holds[:1]
        return max(set(window), key=window.count)  # the usual hold just before this moment

    out: list[TrackedMove] = []
    cur = 0  # as scrambled
    for m in turns:
        h = hold_at(m.t)
        if h != cur:
            step = combine_rotations(fmt(invert(parse(rots[cur]))) if rots[cur] else "", rots[h])
            for tok in step.split():
                out.append(TrackedMove(tok, m.t, m.confidence))
            cur = h
        out.append(TrackedMove(conjugate([m.move], rots[cur])[0] if rots[cur] else m.move, m.t, m.confidence))
    return Track(tidy(out), solved, round(node.cost, 2), False, len(cube_views)), list(zip(times, holds))

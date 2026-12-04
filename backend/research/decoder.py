"""Step 5 of BRIEF-video-decoding.md: decode a whole solve from video + start state (no typed moves).

Hidden state: the cube in its own frame (54 sticker colours; centres never move) + how it is held
(one of 24 turns of the whole cube relative to the camera).

Between two readings ("views", repeated identical readings merged):
- transitions: every sequence of 0..L face turns (HTM; slices/wides appear as two face turns plus a
  change of hold), where L comes from the timing prior: 0 if the picture did not move between the
  two readings, else 1-4 by the time between them (motion only says *whether* turns can have
  happened, never how many);
- observation cost: per visible sticker, 0 if its colour fits the predicted sticker, 1 if not
  (0.5 for red/orange, which the light mixes up), summed and capped per view (VIEW_CAP), weighted
  down for small or single-frame readings - so one wrong reading costs a hypothesis a little;
- hold cost: centre colours that don't fit, and the cube's faces jumping direction since the last
  view (the model's orientation);
- move prior: a turn costs MOVE_COST; undoing the previous turn (R then R') costs CANCEL extra.

Search: beam search forward from the start state and backward from solved (any hold), then the two
are joined at the view where they share a cube state with the lowest total cost. The result
replays from the start state to solved by construction. If they never meet, the forward and
backward halves are returned with the gap marked unobservable (short gaps are bridged by a small
two-sided search, up to MAX_BRIDGE turns).

    .venv/Scripts/python research/decoder.py [samples]     # evaluate on samples 3-8
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)

from cubecam.cube.model import FACES, SOLVED_COLORS, Cube, move_perm  # noqa: E402
from cubecam.cube.notation import invert  # noqa: E402
from cubecam.cube.rotations import FACE_MOVES  # noqa: E402
from cubecam.tracking.faces3d import CANON  # noqa: E402
from cubecam.vision import joint as J  # noqa: E402
from cubecam.vision.tracker import LETTERS, NCELL, _front_table, _rotations, _sequences  # noqa: E402

BEAM = 1000
PER_PARENT = 8
HOLDS = 3            # holds tried per hypothesis and view
MOVE_COST = 1.0
CANCEL = 1.5         # extra for a turn that undoes the previous one (R then R')
VIEW_CAP = 3.0
SINGLE_FRAME = 0.6   # weight of a reading seen in one frame only
TURN_TIME = 0.15     # seconds per quarter turn, to cap the turns between two readings
MAX_STEP = 3         # never more than this many turns between two readings (4 = ~47,000 sequences: too slow)
MAX_BRIDGE = 6       # turns a gap without readings may be bridged with
MOVE_PCT = 40        # motion above this percentile of the solve's motion counts as "something moved"
CUBE_MOVE_PCT = 35   # the same, for motion measured on the cube (cubemotion.py)
JOIN_K = 60          # best hypotheses per side tried when joining through extra turns
JOIN_TURNS = 2       # extra turns per side allowed in a join
USE_MARKS = True     # use the marked solve start/end (no turns outside it)
WIDE_JOIN_TURNS = 3  # at the closest views, up to 3 extra turns per side (6 in all)
WIDE_JOIN_VIEWS = 6
WIDE_JOIN_K = 15


SOFT = False         # graded sticker costs (how far the colour is from each candidate) instead of 0/1


def _soft_views(start, observations):
    """Readings like joint._views, but keeping colour_costs' graded costs: a sticker's cost for a
    colour is how much worse that colour fits than the best one (0..1), so a borderline sticker
    costs little whichever way it is read and only clear mismatches cost in full."""
    observations = [o for o in observations if getattr(o, "odd", 0) < J.MAX_ODD]
    held = J.colour_costs(observations, False, start, merge=False)
    views, mats = [], []
    for v, o in zip(held, observations):
        if views and J._same(views[-1].labels, v.labels):
            m = views[-1]
            m.t1 = v.t0
            m.cost = np.where(m.weight[:, None] > 0, (m.cost + v.cost) / 2, v.cost)
            m.weight = np.maximum(m.weight, v.weight)
            m.labels = "".join(a if a != "?" else b for a, b in zip(m.labels, v.labels))
            m.frames += 1
        else:
            views.append(J.Seen(v.t0, v.t1, v.cost.copy(), v.weight.copy(), v.labels, 1))
            mats.append(o.rotation)
    for v in views:
        n_seen = sum(c != "?" for c in v.labels)
        v.weight = (np.array([c != "?" for c in v.labels])).astype(float) * (n_seen / (n_seen + J.SMALL_VIEW))
    return views, mats


@dataclass
class Node:
    parent: "Node | None"
    state: np.ndarray   # 54 colour indices, cube's own frame
    cost: float
    hold: int
    dirs: np.ndarray | None
    seq: int            # index into _sequences(): the turns applied to reach this node
    last: str | None    # last face turn (cube frame), for the cancel penalty
    view: int


def _inverse_seq_index():
    seqs, P, _ = _sequences()
    key = {p.astype(np.int16).tobytes(): k for k, p in enumerate(P)}
    inv = np.zeros(len(P), int)
    for k, p in enumerate(P):
        q = np.argsort(p)
        inv[k] = key.get(q.astype(np.int16).tobytes(), -1)
    return inv


class Decoder:
    def __init__(self, start: str, observations, motion, fps, beam=BEAM, cube_motion=None, solve=None):
        # solve: (start, end) as the person marked it - no layer turns before the start or after the end
        self.solve = solve
        self.start = np.array([LETTERS.index(c) for c in start], np.int8)
        self.views, self.mats = (_soft_views(start, observations) if SOFT else J._views(start, observations))
        for v in self.views:
            if v.frames == 1:
                v.weight = v.weight * SINGLE_FRAME
        self.seqs, self.P, self.lens = _sequences()
        _, self.R, _ = _rotations()
        self.H = J._hold_faces()
        self.canon = np.array([CANON[f] for f in FACES])
        self.beam = beam
        m = np.asarray(motion, float)
        self.fps = fps
        # "the picture moved": above this video's typical motion during the readings' span (the
        # app's absolute still threshold lets every frame through on sharp, wide videos)
        span = m[int(min(o.t for o in observations) * fps): int(max(o.t for o in observations) * fps) + 1]
        self.still_thr = float(np.percentile(span, MOVE_PCT)) if len(span) else 1.0
        self.motion = m
        if cube_motion is not None:  # step 3: motion measured on the cube itself
            cm = np.asarray(cube_motion, float)
            span = cm[int(min(o.t for o in observations) * fps): int(max(o.t for o in observations) * fps) + 1]
            self.motion = cm
            self.still_thr = float(np.percentile(span, CUBE_MOVE_PCT)) if len(span) else 1.0
        self.tables = {L: _front_table(L) for L in range(0, MAX_STEP + 1)}
        self.first_face = [s[0][0] if s else None for s in self.seqs]
        self.last_move = [s[-1] if s else None for s in self.seqs]
        self.first_move = [s[0] if s else None for s in self.seqs]

    # --- timing prior --------------------------------------------------------------
    def max_turns(self, t_a: float, t_b: float) -> int:
        if self.solve is not None and (t_b <= self.solve[0] or t_a >= self.solve[1]):
            return 0  # inspection or after the solve: the cube may be turned in the hand, not its layers
        a, b = int(t_a * self.fps), int(t_b * self.fps) + 1
        seg = self.motion[max(0, a): max(a + 1, b)]
        if len(seg) == 0 or seg.max() <= self.still_thr:
            return 0
        return int(np.clip(round((t_b - t_a) / TURN_TIME) + 1, 1, MAX_STEP))

    # --- one view ------------------------------------------------------------------
    def _hold_costs(self, n: Node, s, dirs_now, gap: float) -> np.ndarray:
        R = self.R
        hc = np.zeros(len(R))
        for hk in range(6):
            ci = hk * 9 + 4
            if s.weight[ci] > 0:
                hc += 1.5 * s.cost[ci, n.state[R[:, ci]]]
        if dirs_now is not None and n.dirs is not None:
            wgt = J.TURN_WEIGHT / (1.0 + gap / 0.25)
            hc += np.minimum(wgt * (1 - (dirs_now[self.H] * n.dirs[None, :, :]).sum(axis=2)).sum(axis=1), J.TURN_CAP)
        elif n.dirs is None:
            seen = s.weight > 0
            hc += 0.5 * (s.cost[np.arange(54)[None, :], n.state[R]] * seen[None, :]).sum(axis=1)
        return hc

    def step(self, nodes: list[Node], vi: int, t_prev: float, backward: bool) -> list[Node]:
        s, M = self.views[vi], self.mats[vi]
        dirs_now = None if M is None else (np.asarray(M) @ self.canon.T).T
        L = self.max_turns(*(sorted((t_prev, s.t0)))) if nodes[0].dirs is not None else MAX_STEP
        Pf, idx_sub, lens = self.tables[L]
        rows = np.arange(NCELL)[None, :]
        gap = abs(s.t0 - t_prev)
        cand: list[tuple[float, Node, int, int]] = []
        for n in nodes:
            hc = self._hold_costs(n, s, dirs_now, gap)
            for ri in np.argsort(hc)[:HOLDS]:
                cc = np.zeros_like(s.cost)
                cc[self.R[ri]] = s.cost * s.weight[:, None]
                c = np.minimum(cc[rows, n.state[Pf]].sum(axis=1), VIEW_CAP) + MOVE_COST * lens + hc[ri]
                if n.last is not None and len(idx_sub) > 1:
                    # undoing the previous turn: forward the first new turn, backward the last
                    nb = self.last_move if backward else self.first_move
                    undo = np.array([nb[k] is not None and nb[k][0] == n.last[0] and _undoes(nb[k], n.last) for k in idx_sub])
                    c = c + CANCEL * undo
                top = np.argpartition(c, min(PER_PARENT, len(c) - 1))[:PER_PARENT]
                for k in top:
                    cand.append((n.cost + float(c[k]), n, int(ri), int(idx_sub[k])))
        cand.sort(key=lambda x: x[0])
        out, keys = [], set()
        for cost, n, ri, k in cand:
            st = n.state[self.P[k]]
            key = st.tobytes()
            if key in keys:
                continue
            keys.add(key)
            nd = n.dirs if dirs_now is None else dirs_now[self.H[ri]]
            seq = self.seqs[k]
            last = (seq[0] if backward else seq[-1]) if seq else n.last
            out.append(Node(n, st, cost, ri, nd, k, last, vi))
            if len(out) >= self.beam:
                break
        return out

    def run_dir(self, backward: bool) -> list[list[Node]]:
        order = range(len(self.views) - 1, -1, -1) if backward else range(len(self.views))
        init = np.array([LETTERS.index(c) for c in SOLVED_COLORS], np.int8) if backward else self.start
        nodes = [Node(None, init, 0.0, 0, None, 0, None, -1)]
        beams: dict[int, list[Node]] = {}
        t_prev = self.views[-1].t1 if backward else self.views[0].t0
        for vi in order:
            nodes = self.step(nodes, vi, t_prev, backward) or nodes
            beams[vi] = nodes
            # a merged reading can span a turn that didn't change what was read: measure from its
            # start (forward) or end (backward), so turns hidden inside it are allowed
            t_prev = self.views[vi].t1 if backward else self.views[vi].t0
        return [beams[i] for i in range(len(self.views))]

    # --- joining -------------------------------------------------------------------
    def decode(self) -> dict:
        t = time.time()
        fw = self.run_dir(False)
        bw = self.run_dir(True)
        best = None
        for vi in range(len(self.views)):
            bmap = {}
            for b in bw[vi]:
                bmap.setdefault(b.state.tobytes(), b)
            for f in fw[vi]:
                b = bmap.get(f.state.tobytes())
                if b is not None:
                    tot = f.cost + b.cost
                    if best is None or tot < best[0]:
                        best = (tot, f, b, vi)
        if best is None:
            best = self._loose_join(fw, bw)
        out = {"views": len(self.views), "runtime_s": None, "joined": best is not None}
        if best is None:
            out["closest"] = getattr(self, "closest", None)
            # unobservable gap: forward half up to where the halves come closest, a marked gap, then
            # the backward half - no invented moves
            vi = out["closest"][1] if out["closest"] else len(self.views) // 2
            f = min(fw[vi], key=lambda x: x.cost)
            b = min(bw[vi], key=lambda x: x.cost)
            out.update({"moves": self._forward_moves(f) + ["?"] + self._backward_moves(b), "unobservable": True,
                        "gap_t": round(self.views[vi].t0, 2)})
        else:
            _, f, b, vi = best[:4]
            bridge = best[4] if len(best) > 4 else []
            out.update({"moves": self._forward_moves(f) + bridge + self._backward_moves(b), "unobservable": False, "join_view": vi,
                        "join_t": self.views[vi].t0, "cost": round(best[0], 2), "bridge": len(bridge)})
        out["runtime_s"] = round(time.time() - t, 1)
        return out

    def closeness(self, fw, bw, k: int = 20):
        """Per view: fewest differing stickers between the best k forward and backward states."""
        out = []
        for vi in range(len(self.views)):
            F = np.array([x.state for x in sorted(fw[vi], key=lambda x: x.cost)[:k]])
            B = np.array([x.state for x in sorted(bw[vi], key=lambda x: x.cost)[:k]])
            if len(F) and len(B):
                out.append(int((F[:, None, :] != B[None, :, :]).sum(axis=2).min()))
            else:
                out.append(54)
        return out

    def _loose_join(self, fw, bw):
        """Join through up to 2 x JOIN_TURNS extra turns where the halves never share a state;
        at the few views where they come closest, up to 2 x WIDE_JOIN_TURNS."""
        best = self._join_at(fw, bw, range(0, len(self.views), 2), JOIN_TURNS, JOIN_K)
        if best is None:
            close = self.closeness(fw, bw)
            self.closest = (int(np.min(close)), int(np.argmin(close)))
            views = list(np.argsort(close)[:WIDE_JOIN_VIEWS])
            best = self._join_at(fw, bw, views, WIDE_JOIN_TURNS, WIDE_JOIN_K)
        return best

    def _join_at(self, fw, bw, views, turns, k_nodes):
        Ls = self.lens
        sub = np.nonzero(Ls <= turns)[0]
        best = None
        JOIN_K = k_nodes
        for vi in views:
            F = sorted(fw[vi], key=lambda x: x.cost)[:JOIN_K]
            B = sorted(bw[vi], key=lambda x: x.cost)[:JOIN_K]
            if not F or not B:
                continue
            table = {}
            for b in B:
                for k in sub:
                    key = b.state[self.P[k]].tobytes()
                    c = b.cost + MOVE_COST * Ls[k]
                    if key not in table or c < table[key][0]:
                        table[key] = (c, b, k)
            for f in F:
                for k in sub:
                    hit = table.get(f.state[self.P[k]].tobytes())
                    if hit is None:
                        continue
                    tot = f.cost + MOVE_COST * Ls[k] + hit[0]
                    if best is None or tot < best[0]:
                        # f, then sequence k, reaches the state that sequence hit[2] makes from b;
                        # so the forward moves are: k, then the inverse of hit[2]
                        bridge = list(self.seqs[k]) + invert(list(self.seqs[hit[2]]))
                        best = (tot, f, hit[1], vi, bridge)
        return best

    def _forward_moves(self, n: Node) -> list[str]:
        chain = []
        while n is not None and n.parent is not None:
            chain.append(n)
            n = n.parent
        return [m for x in reversed(chain) for m in self.seqs[x.seq]]

    def _backward_moves(self, n: Node) -> list[str]:
        out = []
        while n is not None and n.parent is not None:
            out += invert(list(self.seqs[n.seq]))
            n = n.parent
        return out


def _undoes(a: str, b: str) -> bool:
    """Turn a undoes turn b (same face, opposite direction, or both half turns)."""
    if a[0] != b[0]:
        return False
    qa = {"": 1, "'": 3, "2": 2}[a[1:]]
    qb = {"": 1, "'": 3, "2": 2}[b[1:]]
    return (qa + qb) % 4 == 0


# ---------------------------------------------------------------------------------------
# evaluation against the typed moves (only for scoring)


def own_frame_turns(scramble: str, moves: list[str]) -> list[str]:
    """Typed moves as face turns of the cube's own frame (rotations folded into the hold, a slice
    or wide turn as its two face turns)."""
    from cubecam.cube.rotations import orientations

    rots = [""] + [r for r in orientations().values() if r]
    cube = Cube().move(scramble.split())

    def upright(c: Cube) -> np.ndarray:
        for r in rots:
            cc = c.move(r.split()) if r else c
            if all(cc.s[i * 9 + 4] == SOLVED_COLORS[i * 9 + 4] for i in range(6)):
                return np.array([LETTERS.index(ch) for ch in cc.s])
        raise ValueError("no upright hold")

    seqs, P, lens = _sequences()
    by_state = None
    out = []
    prev = upright(cube)
    for m in moves:
        cube = cube.move([m])
        nxt = upright(cube)
        if not np.array_equal(prev, nxt):
            for k in np.nonzero(lens <= 2)[0]:
                if np.array_equal(prev[P[k]], nxt):
                    out += list(seqs[k])
                    break
            else:
                raise ValueError(f"move {m} isn't two face turns or fewer")
        prev = nxt
    return out


def normalise(moves: list[str]) -> list[str]:
    """Merge same-face neighbours (R R -> R2, R R' -> nothing), opposite faces in a fixed order."""
    q = {"": 1, "'": 3, "2": 2}
    out: list[str] = []
    for m in moves:
        out.append(m)
        changed = True
        while changed and len(out) >= 2:
            changed = False
            a, b = out[-2], out[-1]
            if a[0] == b[0]:
                s = (q[a[1:]] + q[b[1:]]) % 4
                out = out[:-2] + ([a[0] + {1: "", 2: "2", 3: "'"}[s]] if s else [])
                changed = True
            elif "UDRLFB".index(a[0]) // 2 == "UDRLFB".index(b[0]) // 2 and "UDRLFB".index(a[0]) > "UDRLFB".index(b[0]):
                out[-2], out[-1] = b, a
                if len(out) >= 3 and out[-3][0] == out[-2][0]:
                    changed = True
                    last = out.pop()
                    out = normalise(out) + [last]
    return out


def edit_distance(a: list[str], b: list[str]) -> int:
    d = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return int(d[len(b)])


def evaluate(samples=(3, 4, 5, 6, 7, 8), scans_dir=None, beam=BEAM, use_cube_motion=True, colour_pick=True, save=True) -> dict:
    import pickle

    sys.path.insert(0, "D:/Claude/Cube Cam/Sample Video/scans")
    from cases import CASES
    from cubecam.cube.notation import parse

    scans_dir = scans_dir or "D:/Claude/Cube Cam/Sample Video/scans"
    if colour_pick:
        import colourpick
        J.colour_costs = colourpick.colour_costs_auto
    cmo = pickle.load(open("D:/Claude/Cube Cam/Sample Video/scans/cube_motion.pkl", "rb")) if use_cube_motion else {}
    res = {}
    for n in samples:
        c = CASES[n]
        p = os.path.join(scans_dir, f"scan_{n}.pkl")
        if not os.path.exists(p):
            p = os.path.join("D:/Claude/Cube Cam/Sample Video/scans", f"scan_{n}_1080p.pkl")
        scan = pickle.load(open(p, "rb"))
        import json
        t0, t1 = json.load(open("D:/Claude/Cube Cam/Sample Video/scans/windows.json"))[str(n)]
        obs = [o for o in scan.observations if t0 - 1.5 <= o.t <= t1 + 0.5]  # the marked solve
        start = Cube().move(parse(c["scramble"]))
        dec = Decoder(start.s, obs, scan.motion, scan.fps, beam=beam, cube_motion=cmo[n]["motion"] if n in cmo else None,
                      solve=(t0, t1) if USE_MARKS else None)
        r = dec.decode()
        got = r["moves"]
        replay = "?" not in got and Cube(start.s).move(got).is_solved()
        got = [m for m in got if m != "?"]
        typed = own_frame_turns(c["scramble"], parse(" ".join(m for _, m in c["steps"])))
        a, b = normalise(got), normalise(typed)
        ed = edit_distance(a, b)
        # where it diverges: first position where the normalised sequences differ
        div = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        res.setdefault("_moves", {})[n] = {"decoded": r["moves"], "typed_normalised": b, "decoded_normalised": a}
        res[n] = {"replays_solved": replay, "joined": r["joined"], "turns": len(a), "typed_turns": len(b),
                  "edit_distance": ed, "agreement": round(1 - ed / max(len(a), len(b), 1), 3),
                  "diverges_at_turn": div, "views": r["views"], "runtime_s": r["runtime_s"], "bridge": r.get("bridge"),
                  "closest_stickers_apart": r.get("closest")}
        print(n, res[n], flush=True)
    if save:
        import datetime as dt
        import json as js
        out = os.path.join("D:/Claude/Cube Cam/Sample Video/scans/runs", dt.datetime.now().strftime("%Y-%m-%d_%H%M") + f"_decoder_beam{beam}")
        os.makedirs(out, exist_ok=True)
        js.dump({"beam": beam, "scans": scans_dir, "results": {k: v for k, v in res.items() if k != "_moves"}, "moves": res.get("_moves")},
                open(os.path.join(out, "decoded.json"), "w"), indent=1, default=str)
        print("saved", out)
    return res


if __name__ == "__main__":
    # decoder.py [samples] [beam] [scans dir]
    nums = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [3, 4, 5, 6, 7, 8]
    evaluate(nums, scans_dir=sys.argv[3] if len(sys.argv) > 3 else None, beam=int(sys.argv[2]) if len(sys.argv) > 2 else BEAM)

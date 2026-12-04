"""INSTRUMENTED COPY of cubecam/tracking/faces3d.py (research only): counts why stickers are dropped.

Group detected stickers into the cube's faces and put each sticker in its 3x3 slot.

Input: sticker middles in the picture with the direction their face points (from the model).
Stickers pointing the same way form a face.  The faces are named as the person holds the cube
relative to the camera (F towards it, U up, R right, ...), by matching their directions to the
nearest such arrangement.  Inside a face, the rows and columns run along the cube's other
axes, and a neighbouring visible face fixes which end is which.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from itertools import permutations

WHY = Counter()  # sticker counts by reason

import numpy as np

# where each face points for a cube held upright facing the camera (x right, y down, z away)
CANON = {
    "F": np.array([0.0, 0.0, -1.0]),
    "B": np.array([0.0, 0.0, 1.0]),
    "U": np.array([0.0, -1.0, 0.0]),
    "D": np.array([0.0, 1.0, 0.0]),
    "R": np.array([1.0, 0.0, 0.0]),
    "L": np.array([-1.0, 0.0, 0.0]),
}
# sticker order inside each face (as in the 54-letter cube string): (column runs towards, row runs towards)
AXES = {"U": ("R", "F"), "F": ("R", "D"), "R": ("B", "D"), "D": ("R", "B"), "L": ("F", "D"), "B": ("L", "D")}
OPP = {"F": "B", "B": "F", "U": "D", "D": "U", "R": "L", "L": "R"}


def _all_rotations() -> list[np.ndarray]:
    out = []
    for perm in permutations(range(3)):
        for signs in np.ndindex(2, 2, 2):
            M = np.zeros((3, 3))
            for r, c in enumerate(perm):
                M[r, c] = 1 if signs[r] else -1
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


_ROTS = _all_rotations()  # the 24 turns of a cube


@dataclass
class FaceSlots:
    xy: np.ndarray    # 9 x 2 picture positions (valid where seen)
    seen: np.ndarray  # 9 bools
    pitch: float      # sticker spacing in pixels


def _cluster(normals: np.ndarray, scores: np.ndarray, max_angle: float = 30.0) -> list[list[int]]:
    cos = np.cos(np.radians(max_angle))
    groups: list[list[int]] = []
    means: list[np.ndarray] = []
    for i in np.argsort(-scores):
        n = normals[i]
        best = -1
        for g, m in enumerate(means):
            if np.dot(n, m) > cos and (best < 0 or np.dot(n, m) > np.dot(n, means[best])):
                best = g
        if best < 0:
            groups.append([int(i)])
            means.append(n.copy())
        else:
            groups[best].append(int(i))
            m = normals[groups[best]].mean(axis=0)
            means[best] = m / np.linalg.norm(m)
    return groups


def _kabsch(src: list[np.ndarray], dst: list[np.ndarray], w: list[float]) -> np.ndarray:
    H = sum(wi * np.outer(s, d) for s, d, wi in zip(src, dst, w))
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T  # R with R @ src ~ dst


def _levels(vals: np.ndarray) -> np.ndarray | None:
    """Group positions along one grid direction into rows (or columns), by the gaps between
    them, so perspective (far rows look closer together) doesn't shift the count.
    Returns each value's row number counted from the lowest seen row, or None if > 3 rows."""
    order = np.argsort(vals)
    sv = vals[order]
    level = np.zeros(len(vals), int)
    cur = 0
    starts = [sv[0]]
    for i in range(1, len(sv)):
        gap = sv[i] - sv[i - 1]
        if gap > 0.5:
            cur += 2 if gap > 1.6 else 1  # a whole row hidden in between
            starts.append(sv[i])
        level[order[i]] = cur
    if cur > 2:
        return None
    return level


def _steps(P: np.ndarray, want: list[np.ndarray]):
    """The grid's column and row steps on screen, measured from neighbouring stickers that lie
    along the expected directions ``want`` (unit vectors).  Falls back to the other step's
    length when one direction has no neighbours.  Returns (col step, row step) or None."""
    if len(P) < 2:
        return None
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) + np.eye(len(P)) * 1e9
    cos_lim = np.cos(np.radians(25))
    out = []
    for w in want:
        if np.linalg.norm(w) < 1e-6:
            out.append(None)
            continue
        vs = []
        for i in range(len(P)):
            for j in np.argsort(d[i])[:4]:
                v = P[j] - P[i]
                n = np.linalg.norm(v)
                if n < 1e-6:
                    continue
                c = float(np.dot(v, w)) / n
                if abs(c) > cos_lim:
                    vs.append(v * np.sign(c))
        if not vs:
            out.append(None)
            continue
        V = np.array(vs)
        L = np.linalg.norm(V, axis=1)
        V = V[L <= 1.3 * L.min()]  # single steps, not two
        out.append(np.median(V, axis=0))
    a, b = out
    if a is None and b is None:
        return None
    if a is None:
        a = want[0] * np.linalg.norm(b)
    if b is None:
        b = want[1] * np.linalg.norm(a)
    return a, b


def assemble(xy: np.ndarray, normals: np.ndarray, scores: np.ndarray, size: tuple[int, int] = (256, 256), min_stickers: int = 3) -> tuple[dict[str, FaceSlots], np.ndarray | None]:
    """Returns the faces found (by name) and the cube's rotation (cube -> camera), or ({}, None)."""
    if len(xy) < min_stickers:
        WHY["frame: under 3 detections"] += len(xy)
        return {}, None
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    allg = _cluster(normals, scores)
    WHY["group: under 3 stickers"] += sum(len(g) for g in allg if len(g) < min_stickers)
    groups = [g for g in allg if len(g) >= min_stickers]
    WHY["group: beyond 3 largest"] += sum(len(g) for g in sorted(groups, key=len, reverse=True)[3:])
    groups = sorted(groups, key=len, reverse=True)[:3]
    if not groups:
        return {}, None
    means = [normals[g].mean(axis=0) / np.linalg.norm(normals[g].mean(axis=0)) for g in groups]

    # name the faces: try the 24 ways a cube can be turned (real rotations only, so a mirror
    # image is never chosen) and keep the one whose faces best match the directions seen,
    # preferring the cube held upright when several fit equally well
    best = None
    for Q in _ROTS:
        dirs = {f: Q @ v for f, v in CANON.items()}
        nm = tuple(max(CANON, key=lambda f: float(np.dot(m, dirs[f]))) for m in means)
        if len(set(nm)) < len(nm):
            continue
        s = sum(float(np.dot(m, dirs[f])) for m, f in zip(means, nm)) + 0.01 * float(np.trace(Q))
        if best is None or s > best[0]:
            best = (s, nm, Q)
    if best is None:
        WHY["naming failed"] += sum(len(g) for g in groups)
        return {}, None
    _, names, Q = best
    # refine the rotation from the faces seen (+ a weak pull towards the chosen turn)
    src = [CANON[n] for n in names] + [CANON["R"], CANON["U"], CANON["F"]]
    dst = list(means) + [Q @ CANON["R"], Q @ CANON["U"], Q @ CANON["F"]]
    rot = _kabsch(src, dst, [1.0] * len(names) + [0.02] * 3)
    dirs = {f: rot @ v for f, v in CANON.items()}

    pts = {n: xy[g] for n, g in zip(names, groups)}
    W, H = size
    focal = 1.2 * max(W, H)  # typical phone camera; only used to tell rows from columns
    out: dict[str, FaceSlots] = {}
    for name in names:
        P = pts[name]
        col_to, row_to = AXES[name]
        c = P.mean(axis=0)
        q = (c - np.array([W / 2, H / 2])) / focal

        def screen(v: np.ndarray) -> np.ndarray:  # direction on screen of a 3D direction at this face
            d = v[:2] - v[2] * q
            n = np.linalg.norm(d)
            return d / n if n > 1e-6 else d

        want = [screen(dirs[col_to]), screen(dirs[row_to])]
        steps = _steps(P, want)
        if steps is None:
            WHY["face: no grid steps"] += len(P)
            continue
        A, Bv = steps
        M = np.stack([A, Bv], axis=1)
        if abs(np.linalg.det(M)) < 0.2 * np.linalg.norm(A) * np.linalg.norm(Bv):
            WHY["face: steps parallel"] += len(P)
            continue
        uvn = np.linalg.solve(M, (P - c).T).T  # in sticker steps
        idx = np.zeros_like(uvn, dtype=int)
        ok = True
        for k, toward in enumerate((col_to, row_to)):
            vals = uvn[:, k]
            ki = _levels(vals)
            if ki is None:
                WHY["face: over 3 rows (outlier/perspective)"] += len(P)
                ok = False
                break
            off = 0.0
            lo, hi = 0, int(ki.max())
            vals_lo, vals_hi = vals[ki == lo].mean(), vals[ki == hi].mean()
            if hi - lo < 2:
                # which end is which: a visible neighbour on that side fixes it
                # A neighbouring face fixes it: its nearest stickers sit just past the edge,
                # 0.5-1.2 steps beyond this face's edge row (they bend round the edge).
                anchored = False
                for nb, end in ((toward, 2), (OPP[toward], 0)):
                    if nb not in pts:
                        continue
                    side = np.linalg.solve(M, (pts[nb] - c).T).T[:, k]
                    if end == 2 and np.median(side) > vals_hi:
                        gap = float(np.min(side[side > vals_hi])) - vals_hi  # steps from our last row to the neighbour
                        top = 2 - int(np.clip(round(gap - 0.85), 0, 2))  # our last row's index
                        ki = ki - hi + top
                    elif end == 0 and np.median(side) < vals_lo:
                        gap = vals_lo - float(np.max(side[side < vals_lo]))
                        first = int(np.clip(round(gap - 0.85), 0, 2))
                        ki = ki - lo + first
                    else:
                        continue
                    anchored = True
                    break
                if not anchored:
                    WHY["face: partial, no neighbour to anchor"] += len(P)
                    ok = False
                    break
            else:
                ki = ki - lo
            idx[:, k] = ki
        if not ok:
            continue
        if idx.min() < 0 or idx.max() > 2:
            WHY["face: anchored outside 3x3"] += len(P)
            continue
        slots = np.zeros((9, 2))
        seen = np.zeros(9, bool)
        for (col, row), p in zip(idx, P):
            s = row * 3 + col
            if not seen[s]:
                slots[s], seen[s] = p, True
            else:
                WHY["sticker: same slot twice"] += 1
        WHY["kept"] += int(seen.sum())
        out[name] = FaceSlots(slots, seen, float((np.linalg.norm(A) + np.linalg.norm(Bv)) / 2))
    return out, rot

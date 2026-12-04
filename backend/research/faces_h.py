"""Step 2 of BRIEF-video-decoding.md: geometry-based face building (research version).

Same job and output as cubecam/tracking/faces3d.py (faces by name with 3x3 slots, and the cube's
rotation), with the per-face grid fit made robust:

1. Faces are named as before (sticker directions clustered, the 24 cube turns tried).
2. Per face, every detection is tried as the grid's origin: the others get lattice coordinates in
   the screen steps along the face's rows/columns, and the origin with the most points on whole
   numbers wins. A homography (lattice -> picture, cv2.findHomography with RANSAC) is then fitted
   to those, and every detection is re-placed through it; points that reproject more than
   0.3 sticker steps away are dropped, not the face.
3. If the points span more than 3 rows or columns, the 3x3 window with most points is kept.
4. Which rows/columns a partial face shows is fixed by a neighbouring face, as before, but small
   groups (1-2 stickers) pointing the neighbour's way now count as neighbours too.
5. If the fit fails (too few points, degenerate), the original method is used for that face.
"""

from __future__ import annotations

import cv2
import numpy as np

from cubecam.tracking import faces3d as F
from cubecam.tracking.faces3d import AXES, CANON, OPP, FaceSlots, _cluster, _kabsch, _ROTS, _steps

TOL = 0.3        # a point is on the grid if within this many sticker steps of a lattice point
USE_SMALL = False    # measured: +0.25 kept but +0.8 pt error. small groups (1-2 stickers) count as neighbours for anchoring
USE_HOMOGRAPHY = True
USE_WINDOW = False   # measured: picking the densest 3x3 window adds wrong stickers (two faces merged)
USE_SPLIT = True     # a group spread over > 3 rows is re-split by direction with a tighter angle
USE_MERGE = True     # two groups named the same face are merged instead of dropping the frame
SPLIT_ANGLE = 15.0
GAP_LO, GAP_HI = 0.55, 1.35  # a neighbour's nearest sticker sits this far past our edge row (steps)


def _lattice(P: np.ndarray, M: np.ndarray, c: np.ndarray, pitch: float):
    """Integer lattice coordinates for the points (or None), and which points are on the grid."""
    uv = np.linalg.solve(M, (P - c).T).T  # in sticker steps (linear, no perspective yet)
    n = len(P)
    best = None
    for r in range(n):
        d = uv - uv[r]
        g = np.round(d)
        ok = np.abs(d - g).max(axis=1) < TOL + 0.1 * np.abs(g).max(axis=1)  # perspective grows with distance
        score = int(ok.sum())
        if best is None or score > best[0]:
            best = (score, g, ok)
    if best is None or best[0] < 2:
        return None
    _, g, ok = best
    if ok.sum() >= 4 and USE_HOMOGRAPHY:
        src = g[ok].astype(np.float32)
        if np.linalg.matrix_rank(np.c_[src, np.ones(len(src))]) == 3:  # not all on one line
            H, _ = cv2.findHomography(src, P[ok].astype(np.float32), cv2.RANSAC, TOL * pitch)
            if H is not None and abs(np.linalg.det(H)) > 1e-9:
                Hi = np.linalg.inv(H)
                q = cv2.perspectiveTransform(P.reshape(-1, 1, 2).astype(np.float64), Hi).reshape(-1, 2)
                g2 = np.round(q)
                back = cv2.perspectiveTransform(g2.reshape(-1, 1, 2), H).reshape(-1, 2)
                ok2 = np.hypot(*(back - P).T) < TOL * pitch * 1.5
                if ok2.sum() >= ok.sum():
                    return g2, ok2, H
    return g, ok, None


def _window(g: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Keep the points of the 3x3 window that holds most of them."""
    if not ok.any():
        return ok
    lo, hi = g[ok].min(axis=0), g[ok].max(axis=0)
    if (hi - lo).max() <= 2:
        return ok
    best = None
    for ox in range(int(lo[0]), int(max(lo[0], hi[0] - 2)) + 1):
        for oy in range(int(lo[1]), int(max(lo[1], hi[1] - 2)) + 1):
            inw = ok & (g[:, 0] >= ox) & (g[:, 0] <= ox + 2) & (g[:, 1] >= oy) & (g[:, 1] <= oy + 2)
            if best is None or inw.sum() > best.sum():
                best = inw
    return best


def assemble(xy, normals, scores, size=(256, 256), min_stickers=3):
    if len(xy) < min_stickers:
        return {}, None
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    allg = _cluster(normals, scores)
    groups = sorted([g for g in allg if len(g) >= min_stickers], key=len, reverse=True)[:3]
    small = [g for g in allg if len(g) < min_stickers]
    if not groups:
        return {}, None
    means = [normals[g].mean(axis=0) / np.linalg.norm(normals[g].mean(axis=0)) for g in groups]
    best = None
    for Q in _ROTS:
        dirs = {f: Q @ v for f, v in CANON.items()}
        nm = tuple(max(CANON, key=lambda f: float(np.dot(m, dirs[f]))) for m in means)
        if len(set(nm)) < len(nm) and not USE_MERGE:
            continue
        s = sum(float(np.dot(m, dirs[f])) for m, f in zip(means, nm)) + 0.01 * float(np.trace(Q))
        s -= 0.5 * (len(nm) - len(set(nm)))  # prefer namings without merges
        if best is None or s > best[0]:
            best = (s, nm, Q)
    if best is None:
        return {}, None
    _, names, Q = best
    if len(set(names)) < len(names):  # two groups are one face: merge them
        merged: dict[str, list[int]] = {}
        for nme, g in zip(names, groups):
            merged.setdefault(nme, []).extend(g)
        names = tuple(merged)
        groups = [merged[k] for k in names]
        means = [normals[g].mean(axis=0) / np.linalg.norm(normals[g].mean(axis=0)) for g in groups]
    src = [CANON[n] for n in names] + [CANON["R"], CANON["U"], CANON["F"]]
    dst = list(means) + [Q @ CANON["R"], Q @ CANON["U"], Q @ CANON["F"]]
    rot = _kabsch(src, dst, [1.0] * len(names) + [0.02] * 3)
    dirs = {f: rot @ v for f, v in CANON.items()}

    pts = {n: xy[g] for n, g in zip(names, groups)}
    # small groups: named by direction, used only to anchor neighbours
    anchors = {n: list(p) for n, p in pts.items()}
    for g in (small if USE_SMALL else []):
        m = normals[g].mean(axis=0)
        f = max(CANON, key=lambda k: float(np.dot(m, dirs[k])))
        if float(np.dot(m / np.linalg.norm(m), dirs[f])) > np.cos(np.radians(35)):
            anchors.setdefault(f, []).extend(list(xy[g]))
    anchors = {k: np.array(v) for k, v in anchors.items()}

    W, H = size
    focal = 1.2 * max(W, H)
    out: dict[str, FaceSlots] = {}
    fallback: list[str] = []
    for name in names:
        P = pts[name]
        col_to, row_to = AXES[name]
        c = P.mean(axis=0)
        q = (c - np.array([W / 2, H / 2])) / focal

        def screen(v):
            d = v[:2] - v[2] * q
            nn = np.linalg.norm(d)
            return d / nn if nn > 1e-6 else d

        want = [screen(dirs[col_to]), screen(dirs[row_to])]
        steps = _steps(P, want)
        if steps is None:
            fallback.append(name)
            continue
        A, Bv = steps
        M = np.stack([A, Bv], axis=1)
        if abs(np.linalg.det(M)) < 0.2 * np.linalg.norm(A) * np.linalg.norm(Bv):
            fallback.append(name)
            continue
        pitch = float((np.linalg.norm(A) + np.linalg.norm(Bv)) / 2)
        fit = _lattice(P, M, c, pitch)
        if fit is None:
            fallback.append(name)
            continue
        g, ok, Hm = fit
        ok = _window(g, ok) if USE_WINDOW else ok
        if not USE_WINDOW and (g[ok].max(axis=0) - g[ok].min(axis=0)).max() > 2:
            done = False
            if USE_SPLIT:
                gi = groups[names.index(name)]
                sub = sorted(_cluster(normals[gi], scores[gi], SPLIT_ANGLE), key=len, reverse=True)
                if sub and len(sub[0]) >= 3 and len(sub[0]) < len(gi):
                    P2 = P[sub[0]]
                    fit2 = _lattice(P2, M, P2.mean(axis=0), pitch)
                    if fit2 is not None:
                        g2, ok2, Hm2 = fit2
                        if ok2.sum() >= 3 and (g2[ok2].max(axis=0) - g2[ok2].min(axis=0)).max() <= 2:
                            P, c, g, ok, Hm = P2, P2.mean(axis=0), g2, ok2, Hm2
                            done = True
            if not done:
                fallback.append(name)
                continue
        if ok.sum() < 2:
            fallback.append(name)
            continue
        idx = np.zeros((len(P), 2), int)
        good = True
        for k, toward in enumerate((col_to, row_to)):
            vals = g[ok, k]
            lo, hi = int(vals.min()), int(vals.max())
            if hi - lo == 2:
                idx[:, k] = g[:, k].astype(int) - lo
                continue
            anchored = False
            for nb, end in ((toward, 2), (OPP[toward], 0)):
                if nb not in anchors:
                    continue
                Pn = anchors[nb]
                if Hm is not None:
                    side = cv2.perspectiveTransform(Pn.reshape(-1, 1, 2).astype(np.float64), np.linalg.inv(Hm)).reshape(-1, 2)[:, k]
                else:
                    side = np.linalg.solve(M, (Pn - c).T).T[:, k] + (g[ok, k] - np.linalg.solve(M, (P[ok] - c).T).T[:, k]).mean()
                if end == 2 and np.median(side) > hi:
                    gap = float(np.min(side[side > hi])) - hi
                    top = 2 - int(np.clip(round(gap - 0.85), 0, 2))
                    idx[:, k] = g[:, k].astype(int) - hi + top
                elif end == 0 and np.median(side) < lo:
                    gap = lo - float(np.max(side[side < lo]))
                    first = int(np.clip(round(gap - 0.85), 0, 2))
                    idx[:, k] = g[:, k].astype(int) - lo + first
                else:
                    continue
                anchored = True
                break
            if not anchored:
                good = False
                break
        if not good:
            fallback.append(name)
            continue
        sel = ok & (idx.min(axis=1) >= 0) & (idx.max(axis=1) <= 2)
        if not sel.any():
            fallback.append(name)
            continue
        slots = np.zeros((9, 2))
        seen = np.zeros(9, bool)
        for (col, row), p in zip(idx[sel], P[sel]):
            s = row * 3 + col
            if not seen[s]:
                slots[s], seen[s] = p, True
        out[name] = FaceSlots(slots, seen, pitch)
    if fallback:
        old, _ = F.assemble(xy, normals, scores, size=size, min_stickers=min_stickers)
        for name in fallback:
            if name in old and name not in out:
                out[name] = old[name]
    return out, rot

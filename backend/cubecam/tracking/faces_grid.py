"""Group detected stickers into faces, with a sturdier grid fit than faces3d.assemble.

Same job and output as faces3d.assemble (faces by name with their 3x3 slots, and the cube's
rotation). Differences, measured on six solve videos (backend/research/NOTES.md, step 2):

- Two groups of stickers named the same face are merged into one, instead of dropping the frame.
- Inside a face, every sticker is tried as the grid's origin and the one with most stickers on
  whole sticker steps wins; a perspective fit (homography) then re-places the stickers, and ones
  far from a grid point are dropped instead of the whole face.
- A group spread over more than three rows (usually two faces taken as one) is split again by
  direction with a tighter angle, and the biggest part is kept.
- A face the fit can't place falls back to faces3d.assemble for that face.

Kept 8% more stickers per frame with the same error rate as faces3d.assemble.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import faces3d as F
from .faces3d import AXES, CANON, OPP, FaceSlots, _cluster, _kabsch, _ROTS, _steps

TOL = 0.3           # a point is on the grid if within this many sticker steps of a grid point
SPLIT_ANGLE = 15.0  # degrees: the tighter grouping used to split a group spread over > 3 rows


def _lattice(P: np.ndarray, M: np.ndarray, c: np.ndarray, pitch: float):
    """Whole-number grid positions for the points, which points are on the grid, and the
    perspective fit (grid -> picture) or None.  None if fewer than two points line up."""
    uv = np.linalg.solve(M, (P - c).T).T  # in sticker steps (no perspective yet)
    best = None
    for r in range(len(P)):
        d = uv - uv[r]
        g = np.round(d)
        ok = np.abs(d - g).max(axis=1) < TOL + 0.1 * np.abs(g).max(axis=1)  # perspective grows with distance
        if best is None or ok.sum() > best[2].sum():
            best = (r, g, ok)
    if best is None or best[2].sum() < 2:
        return None
    _, g, ok = best
    if ok.sum() >= 4:
        src = g[ok].astype(np.float32)
        if np.linalg.matrix_rank(np.c_[src, np.ones(len(src))]) == 3:  # not all on one line
            H, _ = cv2.findHomography(src, P[ok].astype(np.float32), cv2.RANSAC, TOL * pitch)
            if H is not None and abs(np.linalg.det(H)) > 1e-9:
                q = cv2.perspectiveTransform(P.reshape(-1, 1, 2).astype(np.float64), np.linalg.inv(H)).reshape(-1, 2)
                g2 = np.round(q)
                back = cv2.perspectiveTransform(g2.reshape(-1, 1, 2), H).reshape(-1, 2)
                ok2 = np.hypot(*(back - P).T) < TOL * pitch * 1.5
                if ok2.sum() >= ok.sum():
                    return g2, ok2, H
    return g, ok, None


def _span(g: np.ndarray, ok: np.ndarray) -> int:
    return int((g[ok].max(axis=0) - g[ok].min(axis=0)).max())


def assemble(xy, normals, scores, size=(256, 256), min_stickers=3):
    if len(xy) < min_stickers:
        return {}, None
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    groups = sorted([g for g in _cluster(normals, scores) if len(g) >= min_stickers], key=len, reverse=True)[:3]
    if not groups:
        return {}, None
    means = [normals[g].mean(axis=0) / np.linalg.norm(normals[g].mean(axis=0)) for g in groups]
    best = None
    for Q in _ROTS:
        dirs = {f: Q @ v for f, v in CANON.items()}
        nm = tuple(max(CANON, key=lambda f: float(np.dot(m, dirs[f]))) for m in means)
        s = sum(float(np.dot(m, dirs[f])) for m, f in zip(means, nm)) + 0.01 * float(np.trace(Q))
        s -= 0.5 * (len(nm) - len(set(nm)))  # prefer namings without merges
        if best is None or s > best[0]:
            best = (s, nm, Q)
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

    W, H = size
    focal = 1.2 * max(W, H)
    out: dict[str, FaceSlots] = {}
    fallback: list[str] = []
    for name, gi in zip(names, groups):
        slots = _place(name, gi, pts, normals, scores, dirs, W, H, focal)
        if slots is None:
            fallback.append(name)
        else:
            out[name] = slots
    if fallback:
        old, _ = F.assemble(xy, normals, scores, size=size, min_stickers=min_stickers)
        for name in fallback:
            if name in old and name not in out:
                out[name] = old[name]
    return out, rot


def _place(name, gi, pts, normals, scores, dirs, W, H, focal) -> FaceSlots | None:
    """One face's stickers in their 3x3 slots, or None (left to faces3d.assemble)."""
    P = pts[name]
    col_to, row_to = AXES[name]
    c = P.mean(axis=0)
    q = (c - np.array([W / 2, H / 2])) / focal

    def screen(v):  # direction on screen of a 3D direction at this face
        d = v[:2] - v[2] * q
        nn = np.linalg.norm(d)
        return d / nn if nn > 1e-6 else d

    steps = _steps(P, [screen(dirs[col_to]), screen(dirs[row_to])])
    if steps is None:
        return None
    A, Bv = steps
    M = np.stack([A, Bv], axis=1)
    if abs(np.linalg.det(M)) < 0.2 * np.linalg.norm(A) * np.linalg.norm(Bv):
        return None
    pitch = float((np.linalg.norm(A) + np.linalg.norm(Bv)) / 2)
    fit = _lattice(P, M, c, pitch)
    if fit is None:
        return None
    g, ok, Hm = fit
    if _span(g, ok) > 2:  # more than 3 rows: probably two faces in one group; split it
        sub = sorted(_cluster(normals[gi], scores[gi], SPLIT_ANGLE), key=len, reverse=True)
        if not (sub and 3 <= len(sub[0]) < len(gi)):
            return None
        P2 = P[sub[0]]
        fit2 = _lattice(P2, M, P2.mean(axis=0), pitch)
        if fit2 is None or fit2[1].sum() < 3 or _span(fit2[0], fit2[1]) > 2:
            return None
        P, c = P2, P2.mean(axis=0)
        g, ok, Hm = fit2
    if ok.sum() < 2:
        return None
    # which rows/columns are visible: fixed by a neighbouring face (as in faces3d)
    idx = np.zeros((len(P), 2), int)
    for k, toward in enumerate((col_to, row_to)):
        vals = g[ok, k]
        lo, hi = int(vals.min()), int(vals.max())
        if hi - lo == 2:
            idx[:, k] = g[:, k].astype(int) - lo
            continue
        anchored = False
        for nb, end in ((toward, 2), (OPP[toward], 0)):
            if nb not in pts:
                continue
            # the neighbour lies in another plane: measured in straight sticker steps, not
            # through this face's perspective fit (which puts it a row too far away)
            Pn = pts[nb]
            side = np.linalg.solve(M, (Pn - c).T).T[:, k] + (g[ok, k] - np.linalg.solve(M, (P[ok] - c).T).T[:, k]).mean()
            if end == 2 and np.median(side) > hi:
                gap = float(np.min(side[side > hi])) - hi
                idx[:, k] = g[:, k].astype(int) - hi + 2 - int(np.clip(round(gap - 0.85), 0, 2))
            elif end == 0 and np.median(side) < lo:
                gap = lo - float(np.max(side[side < lo]))
                idx[:, k] = g[:, k].astype(int) - lo + int(np.clip(round(gap - 0.85), 0, 2))
            else:
                continue
            anchored = True
            break
        if not anchored:
            return None
    sel = ok & (idx.min(axis=1) >= 0) & (idx.max(axis=1) <= 2)
    if not sel.any():
        return None
    slots = np.zeros((9, 2))
    seen = np.zeros(9, bool)
    for (col, row), p in zip(idx[sel], P[sel]):
        s = row * 3 + col
        if not seen[s]:
            slots[s], seen[s] = p, True
    return FaceSlots(slots, seen, pitch)

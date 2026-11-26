"""Cube tracking: practice pictures and grouping stickers into faces (no trained model needed)."""

import numpy as np

from cubecam.cube.model import FACES
from cubecam.tracking.faces3d import _ROTS, assemble
from cubecam.tracking.synth import render
from cubecam.vision.tracker import _rotations


def test_practice_pictures_are_labelled():
    img, lab = render(np.random.default_rng(1))
    assert img.shape == (256, 256, 3) and img.dtype == np.uint8
    n = len(lab.xy)
    assert lab.normal.shape == (n, 3) and len(lab.color) == n and len(lab.index) == n
    assert np.allclose(np.linalg.norm(lab.normal, axis=1), 1, atol=1e-6) if n else True


def test_there_are_24_cube_turns():
    assert len(_ROTS) == 24 and all(abs(np.linalg.det(r) - 1) < 1e-9 for r in _ROTS)


def test_faces_from_true_stickers_match_one_way_of_holding():
    """With perfect sticker positions and directions, the stickers placed in faces must all
    agree with one way of holding the cube (on still pictures)."""
    _, R, _ = _rotations()
    rng = np.random.default_rng(11)
    ok = total = 0
    while total < 120:
        img, lab = render(rng)
        if lab.turning or len(lab.xy) < 3:
            continue
        found, _ = assemble(lab.xy, lab.normal, np.ones(len(lab.xy)))
        pairs = []
        for name, fs in found.items():
            for s in range(9):
                if fs.seen[s]:
                    j = np.hypot(lab.xy[:, 0] - fs.xy[s, 0], lab.xy[:, 1] - fs.xy[s, 1]).argmin()
                    pairs.append((FACES.index(name) * 9 + s, lab.index[j]))
        if not pairs:
            continue
        total += 1
        a = np.array([p[0] for p in pairs])
        t = np.array([p[1] for p in pairs])
        ok += any((r[a] == t).all() for r in R)
    assert ok / total > 0.75


def test_checked_labels_only_trust_frames_near_readings():
    from cubecam.tracking.verified import MAX_GAP_MOVES, _candidates

    path = [(1.0, 1.1, 0), (2.0, 2.1, 3), (3.0, 3.1, 3 + MAX_GAP_MOVES + 1)]
    assert _candidates(1.5, path) == [0, 1, 2, 3]  # between two readings: any count in between
    assert _candidates(2.0, path) == [3]
    assert _candidates(2.5, path) is None  # too many moves unaccounted for

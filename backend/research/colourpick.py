"""Step 3: per video, pick the colour references that make the inspection (cube still scrambled)
fit the known scrambled cube best: calibrated from the scramble (the app today) or plain
prototypes + k-means. Needs no typed moves."""
import numpy as np
from cubecam.vision import tracker as T
from cubecam.vision.tracker import LETTERS, _rotations

PRESOLVE = 1.5  # seconds of readings at the start (the marked solve starts LEAD = 1.5 s later)


def presolve_fit(views, start: str) -> float:
    _, R, _ = _rotations()
    st = np.array([LETTERS.index(c) for c in start])
    t_end = views[0].t0 + PRESOLVE if views else 0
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


def colour_costs_auto(observations, mirror=False, start=None, merge=True):
    if start is None:
        return T.colour_costs(observations, mirror, None, merge)
    a = T.colour_costs(observations, mirror, start, merge=False)
    b = T.colour_costs(observations, mirror, None, merge=False)
    best = a if presolve_fit(a, start) >= presolve_fit(b, start) else b
    return T._merge(best) if merge else best

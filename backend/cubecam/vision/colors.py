"""Turn the colours the camera read on the six faces into the cube's 54 sticker letters.

* The cube's own centres are the colour references, so the light and the cube's shades are
  taken into account; colours are compared in CIELAB with brightness counting less than hue.
* With all six faces, every colour must be used exactly nine times: the stickers are shared
  out by an optimal assignment, then each colour's reference is moved to the average of its
  stickers and the sharing is redone until it settles.
* Each sticker gets a confidence (how much closer it is to its colour than to the next one);
  low ones are listed so the person can check them.
* If the result is not a real cube, a few likely fixes are tried: one face read a quarter or
  half turn off, then swapping the least certain stickers.  Changes are reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..cube.model import COLOR_NAMES, DEFAULT_SCHEME, FACES
from ..cube.validate import validate

# Typical camera colours, only used when a face hasn't been scanned yet (for the preview)
# and to notice a face that was shown by mistake.
PROTOTYPES = {
    "W": (225, 228, 222),
    "Y": (230, 210, 40),
    "G": (20, 155, 80),
    "B": (20, 75, 175),
    "R": (180, 25, 45),
    "O": (240, 110, 30),
}
L_WEIGHT = 0.5
UNCERTAIN = 0.15  # confidence below this is "please check"
FACE_SIZE = 9


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Not a colour: #{h}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """N x 3 sRGB 0-255 -> N x 3 CIELAB (L 0-100)."""
    a = np.asarray(rgb, np.float32).reshape(1, -1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2Lab).reshape(-1, 3)


def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between Lab colours (broadcasts); brightness counts half."""
    d = a - b
    return np.sqrt((L_WEIGHT * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


@dataclass
class ScanResult:
    facelets: str                       # 54 letters, "?" for faces not scanned yet
    confidence: list[float | None]      # 0..1 per sticker
    uncertain: list[int]                # stickers worth checking
    repaired: list[int]                 # stickers Cube Cam changed to make a real cube
    notes: list[str] = field(default_factory=list)
    complete: bool = False
    valid: bool | None = None
    errors: list[str] = field(default_factory=list)
    bad_stickers: list[int] = field(default_factory=list)


def _rotate_face(letters: list[str], k: int) -> list[str]:
    """Rotate a face's 9 stickers k quarter turns clockwise."""
    out = list(letters)
    for _ in range(k % 4):
        out = [out[6], out[3], out[0], out[7], out[4], out[1], out[8], out[5], out[2]]
    return out


def _face_name(face: str, scheme: dict[str, str]) -> str:
    return f"{COLOR_NAMES[scheme[face]]} face"


def _check_centres(centres: dict[str, np.ndarray], scheme: dict[str, str]) -> list[str]:
    """Notice a face that was shown by mistake (its centre looks like another colour)."""
    notes: list[str] = []
    faces = list(centres)
    colours = list(PROTOTYPES)
    proto = to_lab(np.array([PROTOTYPES[c] for c in colours]))
    cost = dist(np.array([centres[f] for f in faces])[:, None, :], proto[None, :, :])
    rows, cols = linear_sum_assignment(cost)
    for r, c in zip(rows, cols):
        f = faces[r]
        want = colours.index(scheme[f])
        if c != want and cost[r, want] > 1.3 * cost[r, c] + 4:
            seen = COLOR_NAMES[colours[c]]
            notes.append(
                f"The {_face_name(f, scheme)} you scanned has {'an' if seen[0] in 'aeiou' else 'a'} {seen}-looking centre. "
                f"Check that you showed the {COLOR_NAMES[scheme[f]]} face, then scan it again."
            )
    for a, b in combinations(faces, 2):
        if float(dist(centres[a], centres[b])) < 6:
            notes.append(
                f"The {_face_name(a, scheme)} and {_face_name(b, scheme)} scans have the same centre colour. "
                "One of them is probably the wrong face."
            )
    return notes


def classify(faces: dict[str, list[str] | None], scheme: dict[str, str] | None = None) -> ScanResult:
    """``faces`` maps U/R/F/D/L/B to nine "#rrggbb" colours (row by row) or None if not scanned."""
    scheme = scheme or DEFAULT_SCHEME
    present = [f for f in FACES if faces.get(f)]
    for f in present:
        if len(faces[f]) != FACE_SIZE:  # type: ignore[arg-type]
            raise ValueError(f"Face {f} needs 9 colours, got {len(faces[f])}.")  # type: ignore[arg-type]
    if not present:
        return ScanResult("?" * 54, [None] * 54, [], [])

    labs: dict[str, np.ndarray] = {f: to_lab(np.array([hex_to_rgb(h) for h in faces[f]])) for f in present}  # type: ignore[union-attr]
    colours = [scheme[f] for f in FACES]  # one colour per face, in FACES order
    centre_of = {scheme[f]: f for f in FACES}
    refs = {}
    proto = {c: to_lab(np.array([PROTOTYPES.get(c, (128, 128, 128))]))[0] for c in colours}
    for c in colours:
        f = centre_of[c]
        refs[c] = labs[f][4] if f in labs else proto[c]

    notes = _check_centres({f: labs[f][4] for f in present}, scheme)

    order = [(f, k) for f in present for k in range(FACE_SIZE)]
    X = np.array([labs[f][k] for f, k in order])

    def costs(r: dict[str, np.ndarray]) -> np.ndarray:
        ref = np.array([r[c] for c in colours])
        return dist(X[:, None, :], ref[None, :, :])  # N x 6

    complete = len(present) == 6
    if complete:
        raw = np.array([hex_to_rgb(faces[f][k]) for f, k in order], np.float64)  # type: ignore[index]
        centre_rows = {i: colours.index(scheme[f]) for i, (f, k) in enumerate(order) if k == 4}
        face_of = np.array([FACES.index(f) for f, _ in order])
        # Start from the cube's own centres, and again from typical colours; keep the
        # sharing that makes a real cube (then the cheaper one).
        best = None
        for start in (refs, proto):
            assign, C = _share(raw, face_of, centre_rows, np.array([start[c] for c in colours]))
            ok = validate("".join(colours[a] for a in _to_facelet_order(assign, order))).valid
            total = float(C[np.arange(len(assign)), assign].sum())
            if best is None or (ok, -total) > (best[0], -best[1]):
                best = (ok, total, assign, C)
        _, _, assign, C = best
    else:
        C = costs(refs)
        assign = C.argmin(axis=1)
        for i, (f, k) in enumerate(order):
            if k == 4:
                assign[i] = colours.index(scheme[f])

    letters = ["?"] * 54
    conf: list[float | None] = [None] * 54
    pos = {}
    for i, (f, k) in enumerate(order):
        idx = FACES.index(f) * 9 + k
        pos[idx] = i
        a = int(assign[i])
        letters[idx] = colours[a]
        if k == 4:
            conf[idx] = 1.0
            continue
        own = C[i, a]
        other = np.min(np.delete(C[i], a))
        conf[idx] = float(np.clip((other - own) / (other + own + 1e-6), 0, 1))

    result = ScanResult("".join(letters), [None if c is None else round(c, 3) for c in conf], [], [], notes, complete)
    if not complete:
        result.uncertain = [i for i, c in enumerate(conf) if c is not None and c < UNCERTAIN]
        return result

    _finish(result, letters, conf, C, pos, colours, scheme)
    return result


def _to_facelet_order(assign: np.ndarray, order: list[tuple[str, int]]) -> list[int]:
    out = [0] * 54
    for i, (f, k) in enumerate(order):
        out[FACES.index(f) * 9 + k] = int(assign[i])
    return out


def _share(raw: np.ndarray, face_of: np.ndarray, centre_rows: dict[int, int], ref: np.ndarray):
    """Share the 54 stickers out, nine per colour, starting from reference colours ``ref``
    (6 x Lab).  Each face was captured on its own, so its light can differ (a warmer lamp, a
    shadow): alongside the sharing, one colour gain per face is estimated that brings its
    stickers closest to their colours' averages.  Returns (colour index per sticker, costs)."""
    gains = np.ones((6, 3))
    X = to_lab(raw)
    assign = None
    for _ in range(10):
        C = dist(X[:, None, :], ref[None, :, :])
        big = np.repeat(C, FACE_SIZE, axis=1)  # 54 x 54: column j is colour j // 9
        for i, ci in centre_rows.items():  # centres keep their own colour
            big[i, :] = 1e6
            big[i, ci * FACE_SIZE : (ci + 1) * FACE_SIZE] = 0
        _, col = linear_sum_assignment(big)
        new = col // FACE_SIZE
        if assign is not None and np.array_equal(new, assign):
            break
        assign = new
        corrected = raw * gains[face_of]
        target = np.array([corrected[assign == ci].mean(axis=0) for ci in range(6)])[assign]
        for fi in range(6):
            sel = face_of == fi
            x, t = raw[sel], target[sel]
            gains[fi] = (x * t).sum(axis=0) / np.maximum((x * x).sum(axis=0), 1e-6)
        gains /= np.exp(np.log(np.maximum(gains, 1e-6)).mean(axis=0))
        X = to_lab(np.clip(raw * gains[face_of], 0, 255))
        ref = np.array([X[assign == ci].mean(axis=0) for ci in range(6)])
    return assign, dist(X[:, None, :], ref[None, :, :])


def _finish(result: ScanResult, letters: list[str], conf: list, C: np.ndarray, pos: dict, colours: list[str], scheme) -> None:
    s = "".join(letters)
    v = validate(s)
    if not v.valid:
        fixed = _repair(letters, conf, C, pos, colours, scheme)
        if fixed:
            s, changed, note, conf = fixed
            result.repaired = changed
            result.notes.append(note)
            v = validate(s)
    result.facelets = s
    result.confidence = [None if c is None else round(c, 3) for c in conf]
    result.uncertain = sorted(set(i for i, c in enumerate(conf) if c is not None and c < UNCERTAIN) | set(result.repaired))
    result.valid = v.valid
    result.errors = v.errors
    result.bad_stickers = v.bad_stickers


def _repair(letters, conf, C, pos, colours, scheme):
    """Try small fixes that turn the reading into a real cube.  Returns
    (facelets, changed stickers, note, confidence) or None."""
    # 1. one face read turned (held the wrong way up)
    hits = []
    for fi, f in enumerate(FACES):
        face = letters[fi * 9 : fi * 9 + 9]
        for k in (1, 2, 3):
            trial = letters[: fi * 9] + _rotate_face(face, k) + letters[fi * 9 + 9 :]
            if validate("".join(trial)).valid:
                hits.append((f, k, trial))
    if len(hits) == 1:
        f, k, trial = hits[0]
        fi = FACES.index(f)
        c = conf[fi * 9 : fi * 9 + 9]
        conf = conf[: fi * 9] + _rotate_face(c, k) + conf[fi * 9 + 9 :]
        turn = {1: "a quarter turn", 2: "upside down", 3: "a quarter turn"}[k]
        changed = [fi * 9 + j for j in range(9) if j != 4]
        return (
            "".join(trial),
            changed,
            f"The {COLOR_NAMES[scheme[f]]} face looked {turn} off, so Cube Cam turned it back. "
            "Check it against your cube, or scan it again with the right edge on top.",
            conf,
        )

    # 2. swap the least certain stickers
    cand = sorted((i for i, c in enumerate(conf) if c is not None and i % 9 != 4), key=lambda i: conf[i])[:12]

    def delta(i: int, j: int) -> float:
        a, b = colours.index(letters[i]), colours.index(letters[j])
        return C[pos[i], b] + C[pos[j], a] - C[pos[i], a] - C[pos[j], b]

    pairs = [(delta(i, j), i, j) for i, j in combinations(cand, 2) if letters[i] != letters[j]]
    pairs.sort()
    best = None
    for d, i, j in pairs:
        t = list(letters)
        t[i], t[j] = t[j], t[i]
        if validate("".join(t)).valid:
            best = (d, [i, j], t)
            break
    if best is None:
        top = pairs[:30]
        for (d1, i1, j1), (d2, i2, j2) in combinations(top, 2):
            if len({i1, j1, i2, j2}) < 4:
                continue
            t = list(letters)
            t[i1], t[j1] = t[j1], t[i1]
            t[i2], t[j2] = t[j2], t[i2]
            if validate("".join(t)).valid and (best is None or d1 + d2 < best[0]):
                best = (d1 + d2, [i1, j1, i2, j2], t)
    if best is None:
        return None
    _, changed, t = best
    n = len(changed)
    return (
        "".join(t),
        sorted(changed),
        f"{n} stickers didn't fit a real cube, so Cube Cam swapped the likeliest mix-ups. They're marked; check them.",
        conf,
    )

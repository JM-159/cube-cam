"""3x3 cube model.

State = 54-character string of sticker colours in Kociemba facelet order:
    U1..U9, R1..R9, F1..F9, D1..D9, L1..L9, B1..B9  (indices 0..53)

Each face is read row by row as seen from outside the cube:
    U: back edge at the top          R, F, L, B: U at the top
    D: front edge at the top

Moves are *positional* (R always turns whatever layer is currently on the right),
so cube rotations (x, y, z) and slice moves (M, E, S) simply move the centres too.
``relative()`` re-labels every sticker by the face whose centre has its colour, which
gives an orientation-independent view used by all solvers.

Every move permutation is generated from 3D geometry instead of hand-written tables.
"""

from __future__ import annotations

from functools import lru_cache

FACES = "URFDLB"
SOLVED_RELATIVE = "".join(f * 9 for f in FACES)

# Default (Western) colour scheme: face -> colour letter.
DEFAULT_SCHEME = {"U": "W", "R": "R", "F": "G", "D": "Y", "L": "O", "B": "B"}
COLOR_NAMES = {"W": "white", "Y": "yellow", "G": "green", "B": "blue", "R": "red", "O": "orange"}
SOLVED_COLORS = "".join(DEFAULT_SCHEME[f] * 9 for f in FACES)

CENTERS = {f: i * 9 + 4 for i, f in enumerate(FACES)}  # face -> centre facelet index

# ---------------------------------------------------------------------------
# Geometry: position (x, y, z) in {-1,0,1}^3 and outward normal of every sticker.
# x -> R, y -> U, z -> F.
# ---------------------------------------------------------------------------


def _sticker_geometry() -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    geo = []
    for face in FACES:
        for r in range(3):
            for c in range(3):
                if face == "U":
                    pos, n = (c - 1, 1, r - 1), (0, 1, 0)
                elif face == "R":
                    pos, n = (1, 1 - r, 1 - c), (1, 0, 0)
                elif face == "F":
                    pos, n = (c - 1, 1 - r, 1), (0, 0, 1)
                elif face == "D":
                    pos, n = (c - 1, -1, 1 - r), (0, -1, 0)
                elif face == "L":
                    pos, n = (-1, 1 - r, c - 1), (-1, 0, 0)
                else:  # B
                    pos, n = (1 - c, 1 - r, -1), (0, 0, -1)
                geo.append((pos, n))
    return geo


GEOMETRY = _sticker_geometry()
_INDEX = {g: i for i, g in enumerate(GEOMETRY)}


def _rot(v, axis: int, sign: int):
    """Rotate vector v by sign*90 degrees about the given axis (0=x, 1=y, 2=z), right-hand rule."""
    x, y, z = v
    if axis == 0:
        return (x, -z, y) if sign > 0 else (x, z, -y)
    if axis == 1:
        return (z, y, -x) if sign > 0 else (-z, y, x)
    return (-y, x, z) if sign > 0 else (y, -x, z)


# base move name -> (axis, layers along that axis, rotation sign of a clockwise quarter turn)
_BASE = {
    "R": (0, (1,), -1), "L": (0, (-1,), 1), "M": (0, (0,), 1),
    "U": (1, (1,), -1), "D": (1, (-1,), 1), "E": (1, (0,), 1),
    "F": (2, (1,), -1), "B": (2, (-1,), 1), "S": (2, (0,), -1),
    "Rw": (0, (0, 1), -1), "Lw": (0, (-1, 0), 1),
    "Uw": (1, (0, 1), -1), "Dw": (1, (-1, 0), 1),
    "Fw": (2, (0, 1), -1), "Bw": (2, (-1, 0), 1),
    "x": (0, (-1, 0, 1), -1), "y": (1, (-1, 0, 1), -1), "z": (2, (-1, 0, 1), -1),
}
_WIDE_LOWER = {"r": "Rw", "l": "Lw", "u": "Uw", "d": "Dw", "f": "Fw", "b": "Bw"}
ROTATIONS = ("x", "y", "z")


def _quarter_perm(base: str) -> tuple[int, ...]:
    axis, layers, sign = _BASE[base]
    perm = list(range(54))
    for j, (pos, n) in enumerate(GEOMETRY):
        if pos[axis] in layers:
            i = _INDEX[(_rot(pos, axis, sign), _rot(n, axis, sign))]
            perm[i] = j  # new[i] = old[j]
    return tuple(perm)


def compose(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    """Permutation for 'do p, then q' (state[i] <- state[p[q[i]]])."""
    return tuple(p[k] for k in q)


IDENTITY = tuple(range(54))


@lru_cache(maxsize=None)
def move_perm(move: str) -> tuple[int, ...]:
    """Permutation for one move token in canonical form, e.g. "R", "U'", "Rw2", "M", "y'"."""
    base, power = split_move(move)
    q = _quarter_perm(base)
    p = IDENTITY
    for _ in range(power):
        p = compose(p, q)
    return p


def split_move(move: str) -> tuple[str, int]:
    """'R' -> ('R', 1); "U'" -> ('U', 3); 'r2' -> ('Rw', 2)."""
    m = move
    power = 1
    if m.endswith("'"):
        power = 3
        m = m[:-1]
    if m.endswith("2"):
        power = 2 if power == 1 else 2
        m = m[:-1]
    if m in _WIDE_LOWER:
        m = _WIDE_LOWER[m]
    if m not in _BASE:
        raise ValueError(f"Unknown move: {move!r}")
    return m, power


def seq_perm(moves) -> tuple[int, ...]:
    p = IDENTITY
    for m in moves:
        p = compose(p, move_perm(m))
    return p


def apply_perm(state: str, perm: tuple[int, ...]) -> str:
    return "".join([state[k] for k in perm])


# ---------------------------------------------------------------------------
# Pieces (facelet indices).  Corner lists start with the U/D sticker and go clockwise.
# ---------------------------------------------------------------------------


def _f(face: str, n: int) -> int:
    return FACES.index(face) * 9 + n - 1


CORNER_FACELETS = [
    (_f("U", 9), _f("R", 1), _f("F", 3)),  # URF
    (_f("U", 7), _f("F", 1), _f("L", 3)),  # UFL
    (_f("U", 1), _f("L", 1), _f("B", 3)),  # ULB
    (_f("U", 3), _f("B", 1), _f("R", 3)),  # UBR
    (_f("D", 3), _f("F", 9), _f("R", 7)),  # DFR
    (_f("D", 1), _f("L", 9), _f("F", 7)),  # DLF
    (_f("D", 7), _f("B", 9), _f("L", 7)),  # DBL
    (_f("D", 9), _f("R", 9), _f("B", 7)),  # DRB
]
CORNER_NAMES = ["URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB"]

EDGE_FACELETS = [
    (_f("U", 6), _f("R", 2)), (_f("U", 8), _f("F", 2)), (_f("U", 4), _f("L", 2)), (_f("U", 2), _f("B", 2)),
    (_f("D", 6), _f("R", 8)), (_f("D", 2), _f("F", 8)), (_f("D", 4), _f("L", 8)), (_f("D", 8), _f("B", 8)),
    (_f("F", 6), _f("R", 4)), (_f("F", 4), _f("L", 6)), (_f("B", 6), _f("L", 4)), (_f("B", 4), _f("R", 6)),
]
EDGE_NAMES = ["UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR"]


class Cube:
    """Immutable cube state (54 colour letters)."""

    __slots__ = ("s",)

    def __init__(self, facelets: str = SOLVED_COLORS):
        if len(facelets) != 54:
            raise ValueError("A cube needs exactly 54 stickers")
        self.s = facelets

    # -- moves -------------------------------------------------------------
    def move(self, moves) -> "Cube":
        from .notation import parse

        seq = parse(moves) if isinstance(moves, str) else moves
        return Cube(apply_perm(self.s, seq_perm(seq)))

    def perm(self, perm: tuple[int, ...]) -> "Cube":
        return Cube(apply_perm(self.s, perm))

    # -- views -------------------------------------------------------------
    def center_colors(self) -> dict[str, str]:
        return {f: self.s[i] for f, i in CENTERS.items()}

    def relative(self) -> str:
        """Each sticker as the face letter (URFDLB) whose *current* centre has that colour."""
        lookup = {self.s[i]: f for f, i in CENTERS.items()}
        return "".join(lookup.get(c, "?") for c in self.s)

    def is_solved(self) -> bool:
        return self.relative() == SOLVED_RELATIVE

    def __eq__(self, other):
        return isinstance(other, Cube) and other.s == self.s

    def __hash__(self):
        return hash(self.s)

    def __repr__(self):
        return f"Cube({self.s!r})"


def from_scramble(scramble: str, base: str = SOLVED_COLORS) -> Cube:
    return Cube(base).move(scramble)


def cubies(relative: str):
    """Relative facelet string -> (cp, co, ep, eo), or raise ValueError describing the bad piece."""
    corner_ids = {frozenset(relative_names(i)): i for i in range(8)}
    cp, co, ep, eo = [], [], [], []
    for pos, fl in enumerate(CORNER_FACELETS):
        cols = [relative[k] for k in fl]
        ori = next((o for o in range(3) if cols[o] in "UD"), None)
        if ori is None:
            raise ValueError(f"corner {CORNER_NAMES[pos]} has no top or bottom colour (e.g. white or yellow)")
        c1, c2 = cols[(ori + 1) % 3], cols[(ori + 2) % 3]
        match = None
        for j in range(8):
            ref = CORNER_NAMES[j]
            if ref[1] == c1 and ref[2] == c2 and cols[ori] == ref[0]:
                match = j
                break
        if match is None:
            if frozenset(cols) in corner_ids:
                raise ValueError(f"corner {CORNER_NAMES[pos]} has its colours in an impossible (mirrored) order")
            raise ValueError(f"corner {CORNER_NAMES[pos]} has a colour combination that does not exist")
        cp.append(match)
        co.append(ori)
    for pos, fl in enumerate(EDGE_FACELETS):
        a, b = relative[fl[0]], relative[fl[1]]
        match = None
        for j, name in enumerate(EDGE_NAMES):
            if (a, b) == (name[0], name[1]):
                match, ori = j, 0
            elif (b, a) == (name[0], name[1]):
                match, ori = j, 1
        if match is None:
            raise ValueError(f"edge {EDGE_NAMES[pos]} has a colour combination that does not exist")
        ep.append(match)
        eo.append(ori)
    return cp, co, ep, eo


def relative_names(corner_index: int) -> str:
    return CORNER_NAMES[corner_index]


def from_cubies(cp, co, ep, eo) -> str:
    """(cp, co, ep, eo) -> relative facelet string (centres in standard place)."""
    s = list(SOLVED_RELATIVE)
    for pos in range(8):
        name = CORNER_NAMES[cp[pos]]
        for k in range(3):
            s[CORNER_FACELETS[pos][(k + co[pos]) % 3]] = name[k]
    for pos in range(12):
        name = EDGE_NAMES[ep[pos]]
        for k in range(2):
            s[EDGE_FACELETS[pos][(k + eo[pos]) % 2]] = name[k]
    return "".join(s)


def to_colors(relative: str, scheme: dict[str, str] | None = None) -> str:
    scheme = scheme or DEFAULT_SCHEME
    return "".join(scheme[f] for f in relative)

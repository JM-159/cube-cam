"""Shortest-solution solver: Herbert Kociemba's two-phase algorithm (RubikTwoPhase package).

The package writes its lookup tables to a folder named in ``twophase.defs.FOLDER``
(relative to the current directory by default). We point it at ``backend/data/tables``
*before* importing the solver modules so the tables are generated once and reused.
"""

from __future__ import annotations

import threading
from pathlib import Path

TABLE_DIR = Path(__file__).resolve().parents[2] / "data" / "tables"

_lock = threading.Lock()
_solver_module = None


def _load():
    global _solver_module
    with _lock:
        if _solver_module is None:
            TABLE_DIR.mkdir(parents=True, exist_ok=True)
            import twophase.defs as defs

            defs.FOLDER = str(TABLE_DIR)
            import twophase.solver as sv  # generates tables on first import (slow, once)

            _solver_module = sv
    return _solver_module


def warm_up() -> None:
    """Load (and if needed generate) the lookup tables."""
    _load()


def is_ready() -> bool:
    return _solver_module is not None


def warm_up_async() -> threading.Thread:
    """Start loading/generating the tables in the background (first run can take a long time)."""
    t = threading.Thread(target=warm_up, name="twophase-warmup", daemon=True)
    t.start()
    return t


_POWER = {"1": "", "2": "2", "3": "'"}


def _convert(raw: str) -> list[str]:
    """'R1 U3 F2 (3f)' -> ['R', "U'", 'F2']"""
    moves = []
    for tok in raw.split():
        if tok.startswith("("):
            continue
        moves.append(tok[0] + _POWER[tok[1]])
    return moves


class SolverError(ValueError):
    pass


def solve_optimal(facelets: str, max_length: int = 20, timeout: float = 2.0) -> list[str]:
    """Return a short solution (usually <= 20 moves) for a 54-char URFDLB facelet string.

    The facelet string must use the face letters U R F D L B as colours (centre-based),
    which is what :func:`cubecam.cube.model.Cube.to_kociemba` produces.
    """
    sv = _load()
    raw = sv.solve(facelets, max_length, timeout)
    if raw.startswith("Error"):
        raise SolverError(raw)
    return _convert(raw)

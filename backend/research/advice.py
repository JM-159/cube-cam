"""Step 7 of BRIEF-video-decoding.md: algorithm advice from the cube state, for samples 3-8.

    .venv/Scripts/python research/advice.py     # -> Sample Video/scans/runs/<date>_advice/advice.md

Per solve:
- F2L: each pair's moves against the optimal (f2lopt.py, IDA*) and the best R/U(/L/F) solution
  within 2 extra turns; whether another free pair was cheaper to do first.
- OLL / PLL: the case (from the last-layer state, any AUF), the algorithm list's algorithms for it
  (Supabase or the files), whether it was done in two looks, and top-layer turns (AUF) that could
  be saved: U turns right before the step beyond the one the algorithm needs.
- Totals against CFOP averages: F2L ~28, OLL ~9.7, PLL ~12.5 moves (STM; slices count 1).
"""

from __future__ import annotations

import datetime as dt
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, "D:/Claude/Cube Cam/Sample Video/scans")

from cases import CASES  # noqa: E402
from f2lopt import advise as f2l_advice  # noqa: E402

from cubecam.algs.library import default_library, oll_key, pll_key  # noqa: E402
from cubecam.analysis.phases import split  # noqa: E402
from cubecam.cube.model import Cube  # noqa: E402
from cubecam.cube.notation import fmt, parse  # noqa: E402
from cubecam.cube.rotations import down_rotation  # noqa: E402

BENCH = {"F2L": 28.0, "OLL": 9.7, "PLL": 12.5}


def stm(moves: list[str]) -> int:
    """Slice turn metric: every turn (face, slice or wide) counts 1; rotations 0."""
    return sum(1 for m in moves if m[0] not in "xyz")


def leading_aufs(moves: list[str]) -> int:
    n = 0
    for m in moves:
        if m[0] in "xyz":
            continue
        if m[0] == "U":
            n += 1
        else:
            break
    return n


def ll_advice(scramble: str, solution: str) -> dict:
    lib = default_library()
    start = Cube().move(parse(scramble))
    mv = parse(solution)
    ph = split(start, mv)
    out = {}
    for seg in ph.segments:
        if seg.key not in ("oll", "pll"):
            continue
        state = ph.states[seg.start]
        rot = down_rotation(state, ph.cross_color)
        rel = (state.move(rot) if rot else state).relative()
        e = (lib.oll if seg.key == "oll" else lib.pll).get((oll_key if seg.key == "oll" else pll_key)(rel))
        yours = mv[seg.start:seg.end]
        auf = leading_aufs(yours)
        need = 1 if e and e.pre else 0
        out[seg.key.upper()] = {
            "case": f"{e.case.id} ({e.case.name})" if e else "?",
            "two_look": seg.two_look,
            "yours": fmt(yours),
            "your_turns": stm(yours),
            "list_algs": [fmt(a) for a in e.case.algs] if e else [],
            "list_turns": stm(e.case.alg) if e else None,
            "auf_before": auf,
            "auf_saved": max(0, auf - need),
        }
    return out


def main() -> str:
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    out_dir = os.path.join("D:/Claude/Cube Cam/Sample Video/scans/runs", f"{stamp}_advice")
    os.makedirs(out_dir)
    lines = ["# Algorithm advice from the cube state (step 7)", ""]
    for n, c in CASES.items():
        sol = " ".join(m for _, m in c["steps"])
        t = time.time()
        f2l = f2l_advice(c["scramble"], sol)
        ll = ll_advice(c["scramble"], sol)
        took = time.time() - t
        f2l_yours = sum(p["your_turns"] for p in f2l)
        f2l_opt = sum(p["optimal_turns"] or 0 for p in f2l)
        f2l_hand = sum(p["hand_turns"] or 0 for p in f2l)
        lines += [f"## Sample {n}", "",
                  f"F2L: {f2l_yours} turns (average CFOP solver ~{BENCH['F2L']:.0f}); optimal pair by pair {f2l_opt}; hand-friendly {f2l_hand}.", "",
                  "| pair | yours | optimal | hand-friendly (R/U first, +2 max) | checked | other pair cheaper first |",
                  "|---|---|---|---|---|---|"]
        for p in f2l:
            cf = f"{p['cheaper_first'][0]} in {p['cheaper_first'][1]}" if p["cheaper_first"] else ""
            lines.append(f"| {p['pair']} | {p['your_turns']}: `{p['yours']}` | {p['optimal_turns']}: `{p['optimal']}` | {p['hand_turns']}: `{p['hand']}` | {p['verified']} | {cf} |")
        lines.append("")
        for k in ("OLL", "PLL"):
            if k not in ll:
                continue
            r = ll[k]
            tl = " (two looks)" if r["two_look"] else ""
            lines.append(f"- **{k}**: {r['case']}{tl}. You: {r['your_turns']} turns (average ~{BENCH[k]}). List: {r['list_turns']} turns, "
                         + "; ".join(f"`{a}`" for a in r["list_algs"])
                         + (f". {r['auf_saved']} extra U turn(s) before it could be saved." if r["auf_saved"] else "."))
        lines += ["", f"_({took:.1f}s)_", ""]
    open(os.path.join(out_dir, "advice.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
    return out_dir


if __name__ == "__main__":
    main()

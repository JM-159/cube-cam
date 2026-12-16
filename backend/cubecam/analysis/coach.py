"""Solve analysis: splits, checked alternatives, tips and a score.

``analyze(scramble, solution_text, total_time)`` returns a JSON-ready report.  Every
alternative shown to the user is verified by applying it to the real cube state at the start
of that phase.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from itertools import permutations
from pathlib import Path

from ..algs.library import Library, default_library, oll_key, pll_key
from ..cube.model import COLOR_NAMES, SOLVED_COLORS, Cube
from ..cube.notation import count_moves, count_rotations, fmt, parse, simplify
from ..cube.rotations import down_rotation, to_frame
from ..solvers.cfop.cross import cross_distance, solve_cross
from ..solvers.cfop.f2l import pair_options, rotation_to, search_pair, slot_at
from ..solvers.cfop.f2l_optimal import hand_friendly, slot_done, solve_pair
from ..solvers.cfop.solver import solve_cfop
from .parse import parse_solution
from .phases import Phases, Segment, split, status

RULES_FILE = Path(__file__).with_name("feedback_rules.json")


@lru_cache(maxsize=1)
def rules() -> dict:
    return json.loads(RULES_FILE.read_text(encoding="utf-8"))


def _name(c: str) -> str:
    return COLOR_NAMES.get(c, c)


def _pair_name(pair, cross_color) -> str:
    a, b = sorted(_name(c) for c in pair)
    return f"{a}-{b}"


def _strip_auf(moves: list[str]) -> list[str]:
    m = list(moves)
    while m and m[0][0] in "Uy":
        m.pop(0)
    while m and m[-1][0] in "Uy":
        m.pop()
    return m


def _r(x, nd=2):
    return None if x is None else round(x, nd)


# ---------------------------------------------------------------------------------------
# alternatives
# ---------------------------------------------------------------------------------------


def _cross_alt(state: Cube, color: str):
    rot = down_rotation(state, color)
    sols = solve_cross(state.move(rot) if rot else state, limit=4)
    if not sols:
        return None
    alt = to_frame(sols[0], rot)
    ok = status(state.move(alt) if alt else state, color).cross
    return {"moves": alt, "move_count": count_moves(alt), "verified": ok, "label": "Shortest cross"}


def _pair_alt(state: Cube, color: str, pair, lib: Library):
    """Shortest checked way to insert this pair: library algorithm, trigger search, or the
    hand-friendly R/U solution from a full search (f2l_optimal).  Also says how few turns the
    pair needs at the very least (``fewest``)."""
    rot = down_rotation(state, color)
    c2 = state.move(rot) if rot else state
    cands = []  # (moves in c2 frame, case_id, case_name, label)
    for cost, step, _ in pair_options(c2, frozenset(pair), lib):
        cands.append((step.moves, step.case_id, step.case_name, None))
    target = slot_at(c2, frozenset(pair))
    for home in ("FR", "FL"):
        r = rotation_to(target, home)
        c3 = c2.move(r) if r else c2
        found = search_pair(c3, home)
        if found is not None:
            cands.append((simplify(([r] if r else []) + found), None, None, "Found by search"))
    keep = {s for s in ("FR", "FL", "BL", "BR") if s != target and slot_done(c2, s)}
    shortest = solve_pair(c2, target, keep=keep)
    if shortest is not None:
        hand = hand_friendly(c2, target, keep, len(shortest))
        if hand is not None:
            cands.append((hand, None, None, "Hand-friendly (R and U turns)" if all(m[0] in "RUxyz" for m in hand) else "Hand-friendly"))
    if not cands:
        return None
    before = status(state, color).slots
    best = None
    for mv, cid, cname, label in cands:
        # the cube is held with the cross elsewhere (e.g. after an x mid-cross): say the rotation
        # first, as a solver would do it, instead of rewriting R/U turns into B/D/L ones
        alt = ([rot] + list(mv)) if rot else list(mv)
        after = status(state.move(alt), color)
        if not (after.cross and frozenset(pair) in after.slots and before <= after.slots):
            continue
        key = (count_moves(alt), count_rotations(alt), cid is None)
        if best is None or key < best[0]:
            best = (key, alt, cid, cname, label)
    if best is None:
        return None
    _, alt, cid, cname, label = best
    lib_case = next(((c, n) for _, c, n, _ in cands if c), (None, None))
    return {"moves": alt, "move_count": count_moves(alt), "verified": True,
            "label": cid or label or "Found by search", "case_id": cid or lib_case[0], "case_name": cname or lib_case[1],
            "fewest": None if shortest is None else len(shortest)}


def _pairs_alt(state: Cube, color: str, pairs, lib: Library):
    """Two pairs that were finished on the same move: the shortest checked way to solve them one
    after the other."""
    best = None
    for first, second in permutations(pairs, 2):
        a = _pair_alt(state, color, first, lib)
        b = a and _pair_alt(state.move(a["moves"]), color, second, lib)
        if not b:
            continue
        moves = list(a["moves"]) + list(b["moves"])
        if best is None or count_moves(moves) < best["move_count"]:
            best = {"moves": moves, "move_count": count_moves(moves), "verified": True,
                    "label": "One pair after the other", "case_id": None, "case_name": None, "fewest": None}
    return best


def _ll_alt(state: Cube, color: str, which: str, lib: Library):
    rot = down_rotation(state, color)
    c2 = state.move(rot) if rot else state
    rel = c2.relative()
    if which == "oll":
        e = lib.oll.get(oll_key(rel))
        if not e:
            return None
        body = simplify(e.moves)
    else:
        e = lib.pll.get(pll_key(rel))
        if not e:
            return None
        body = simplify(parse(e.pre) + e.alg)
    alt = to_frame(body, rot)
    st = status(state.move(alt), color)
    ok = st.oriented if which == "oll" else st.solved_upto_auf
    return {"moves": alt, "move_count": count_moves(alt), "verified": ok,
            "label": e.case.name if which == "pll" else f"{e.case.id} ({e.case.name})",
            "case_id": e.case.id, "case_name": e.case.name, "algs": [fmt(a) for a in e.case.algs]}


def _matches_library(user: list[str], alt: dict | None) -> bool:
    if not alt or "algs" not in alt:
        return False
    core = _strip_auf(simplify(user))
    return any(_strip_auf(simplify(parse(a))) == core for a in alt["algs"])


# ---------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------


class AnalysisError(ValueError):
    pass


def analyze(scramble: str, solution: str, total_time: float | None = None, lib: Library | None = None) -> dict:
    R = rules()
    lib = lib or default_library()
    try:
        scr = parse(scramble)
    except ValueError as exc:
        raise AnalysisError(f"Scramble: {exc}")
    timed_moves = parse_solution(solution)
    if not timed_moves:
        raise AnalysisError("Type the moves of your solve.")
    moves = [m.move for m in timed_moves]
    times = [m.t for m in timed_moves]
    timed = times[0] is not None

    scrambled = Cube(SOLVED_COLORS).move(scr)
    ph: Phases = split(scrambled, moves)
    color = ph.cross_color
    states = ph.states

    # times: t[i] = time when move i (1-based state index) finished; t(0) = 0 (timer start)
    def t_at(state_index: int) -> float | None:
        if not timed:
            return None
        return 0.0 if state_index == 0 else times[state_index - 1]

    solve_moves = [m for s in ph.segments if s.key != "inspection" for m in moves[s.start:s.end]]
    n_moves = count_moves(solve_moves)
    n_rot = count_rotations(solve_moves)
    solve_time = total_time if total_time else (times[-1] if timed else None)
    tps = n_moves / solve_time if solve_time else None
    spm = (1 / tps) if tps else R["default_seconds_per_move"]

    # pauses between turns: the time between two turns beyond what the first turn itself takes
    # (move times are mid-turn), counted from pause_min_s.  Settings matched to cubiq's pause
    # stats on five real solves.
    pauses = []
    if timed:
        turns = [i for i, m in enumerate(moves) if m[0] not in "xyz"]
        for a, i in zip(turns, turns[1:]):
            took = R["turn_s"] * (R["half_turn_factor"] if moves[a].endswith("2") else 1.0)
            gap = times[i] - times[a] - took  # rotations carry no time of their own
            if gap >= R["pause_min_s"]:
                seg = next(s for s in ph.segments if s.start <= i < s.end)
                pauses.append({"index": i, "before_move": moves[i], "gap": _r(gap), "at": _r(times[a] + took / 2), "phase": seg.title})

    # ------------------------------------------------------------------ phases
    phases = []
    prev_end_t = 0.0
    for seg in ph.segments:
        seg_moves = moves[seg.start:seg.end]
        d = {
            "key": seg.key, "title": seg.title, "start": seg.start, "end": seg.end,
            "moves": seg_moves, "move_count": count_moves(seg_moves), "rotations": count_rotations(seg_moves),
            "skip": seg.skip, "two_look": seg.two_look, "notes": list(seg.notes),
            "pairs": [_pair_name(p, color) for p in seg.slots],
            "pair_colors": [sorted(p) for p in seg.slots],
            "time": None, "recognition": None, "execution": None, "tps": None, "alternative": None,
            "pause_time": None, "pauses": None,
            "case_id": None, "case_name": None, "used_library_alg": False,
        }
        if timed and seg.key != "inspection":
            t_last = t_at(seg.end) if seg.end > seg.start else prev_end_t
            turns = [i for i in range(seg.start, seg.end) if moves[i][0] not in "xyz"]
            t_first = times[turns[0]] if turns else t_last
            d["time"] = _r(t_last - prev_end_t)
            d["recognition"] = _r(max(0.0, t_first - prev_end_t))
            d["execution"] = _r(t_last - t_first)
            d["tps"] = _r(d["move_count"] / (t_last - prev_end_t), 1) if t_last > prev_end_t and d["move_count"] else None
            mine = [x for x in pauses if seg.start <= x["index"] < seg.end]
            d["pause_time"] = _r(sum(x["gap"] for x in mine))
            d["pauses"] = len(mine)
            prev_end_t = t_last
        start_state = states[seg.start]
        if seg.key == "cross":
            d["alternative"] = _cross_alt(start_state, color)
            if seg.slots:
                d["notes"].append(f"{seg.title}: you solved {len(seg.slots)} pair{'s' if len(seg.slots) > 1 else ''} together with the cross.")
        elif seg.key == "f2l" and len(seg.slots) == 1:
            d["alternative"] = _pair_alt(start_state, color, seg.slots[0], lib)
            if d["alternative"]:
                d["case_id"] = d["alternative"].get("case_id")
            else:
                d["notes"].append("A piece of this pair started in another slot, so there is no single-case comparison.")
        elif seg.key == "f2l":
            d["notes"].append("Multislot: two pairs finished on the same move.")
            if len(seg.slots) == 2:
                d["alternative"] = _pairs_alt(start_state, color, seg.slots, lib)
        elif seg.key in ("oll", "pll") and not seg.skip:
            alt = _ll_alt(start_state, color, seg.key, lib)
            d["alternative"] = alt
            if alt:
                d["case_id"], d["case_name"] = alt["case_id"], alt["case_name"]
                d["used_library_alg"] = _matches_library(seg_moves, alt)
        phases.append(d)

    # ------------------------------------------------------------------ reference solve + score
    reference = solve_cfop(scrambled, cross_color=color)
    score = None
    parts = []
    if ph.solved and n_moves:
        eff = 10 * min(1.0, reference.total_moves / n_moves)
        parts.append({"key": "efficiency", "name": "Efficiency", "score": _r(eff, 1),
                      "detail": f"{n_moves} moves; a computer-planned CFOP solve of this scramble with the same cross needs {reference.total_moves}."})
        sc = R["score"]
        if solve_time:
            speed = 10 * max(0.0, min(1.0, math.log(max(tps, 1)) / math.log(sc["tps_for_full_marks"])))
            parts.append({"key": "speed", "name": "Turning speed", "score": _r(speed, 1),
                          "detail": f"{tps:.1f} turns per second."})
        if timed and solve_time:
            pause_total = sum(p["gap"] for p in pauses)
            share = pause_total / solve_time
            flow = 10 * max(0.0, min(1.0, 1 - 2 * share))
            parts.append({"key": "flow", "name": "Flow", "score": _r(flow, 1),
                          "detail": f"{share * 100:.0f}% of the solve was spent paused ({len(pauses)} stops, {pause_total:.1f} s)."})
        # without times on the moves there is no flow (and without a solve time no speed): the rest counts
        w = sc["weights_timed"]
        score = _r(sum(p["score"] * w[p["key"]] for p in parts) / sum(w[p["key"]] for p in parts), 1)

    tips = _tips(ph, phases, pauses, scrambled, color, n_moves, solve_time, spm, moves) if ph.solved else []
    tips.sort(key=lambda t: -t["saves_s"])

    summary = {
        "solved": ph.solved,
        "cross_color": color,
        "cross_color_name": _name(color),
        "moves": n_moves,
        "rotations": n_rot,
        "time": _r(solve_time),
        "tps": _r(tps, 1),
        "score": score,
        "score_parts": parts,
        "reference_moves": reference.total_moves,
        "timed": timed,
    }
    errors = []
    if not ph.solved:
        reached = ", ".join(f"{k.upper() if k in ('oll', 'pll') else k} after move {v}" for k, v in ph.reached.items())
        errors.append(
            "These moves don't solve the scrambled cube. Check the scramble and look for a mistyped move."
            + (f" What was reached: {reached}." if reached else "")
        )
    return {
        "scramble": fmt(scr),
        "moves": moves,
        "times": times if timed else None,
        "summary": summary,
        "phases": phases,
        "pauses": pauses,
        "tips": tips,
        "top": tips[:3],
        "errors": errors,
        "reference": {"moves": reference.moves, "total_moves": reference.total_moves},
    }


# ---------------------------------------------------------------------------------------
# tips
# ---------------------------------------------------------------------------------------


def _tips(ph: Phases, phases: list[dict], pauses, scrambled: Cube, color, n_moves, solve_time, spm, moves):
    R = rules()
    tips = []

    def add(key, phase_title, title, detail, saves_moves=0.0, saves_s=None, alt=None):
        s = saves_s if saves_s is not None else saves_moves * spm
        tips.append({"key": key, "phase": phase_title, "title": title, "detail": detail,
                     "saves_moves": _r(saves_moves, 1), "saves_s": _r(s), "moves": alt})

    by_key = {}
    for p in phases:
        by_key.setdefault(p["key"], []).append(p)

    # cross
    for p in by_key.get("cross", []):
        alt = p["alternative"]
        if alt and not p["pairs"] and p["move_count"] - alt["move_count"] >= R["cross_extra_moves"]:
            diff = p["move_count"] - alt["move_count"]
            add("cross", p["title"], "Plan a shorter cross",
                f"Your cross took {p['move_count']} moves; it can be done in {alt['move_count']}: {fmt(alt['moves'])}. "
                "Try to plan the whole cross during inspection.", diff, alt=fmt(alt["moves"]))
        # another colour much shorter?
        start = ph.states[p["start"]]
        own = cross_distance(start.move(down_rotation(start, color)) if down_rotation(start, color) else start)
        best_col, best_d = color, own
        for col in start.center_colors().values():
            r = down_rotation(start, col)
            d = cross_distance(start.move(r) if r else start)
            if d < best_d:
                best_col, best_d = col, d
        if own - best_d >= R["colour_neutral_gain_moves"]:
            add("colour", p["title"], f"A {_name(best_col)} cross was shorter",
                f"The best {_name(color)} cross needs {own} moves, a {_name(best_col)} cross only {best_d}. "
                "Practising other cross colours (colour neutrality) gives you more short crosses.", own - best_d)

    # F2L pairs
    f2l = by_key.get("f2l", [])
    for p in f2l:
        alt = p["alternative"]
        if alt and alt["verified"] and p["move_count"] - alt["move_count"] >= R["pair_extra_moves"]:
            diff = p["move_count"] - alt["move_count"]
            case = f" ({alt['case_id']})" if alt.get("case_id") else ""
            fewest = alt.get("fewest")
            least = f" (the fewest possible is {fewest}, with harder turns)" if fewest and fewest < alt["move_count"] else ""
            add("pair", p["title"], f"Shorter {p['title'].lower()}",
                f"This {p['pairs'][0]} pair took {p['move_count']} moves; this case{case} can be solved in "
                f"{alt['move_count']}: {fmt(alt['moves'])}{least}.", diff, alt=fmt(alt["moves"]))

    # look-ahead in F2L
    if solve_time:
        f2l_titles = {p["title"] for p in f2l} | {p["title"] for p in by_key.get("cross", [])}
        f2l_titles.discard("Cross")  # the first look is inspection, not look-ahead
        f2l_pauses = [x for x in pauses if x["phase"] in f2l_titles]
        total = sum(x["gap"] for x in f2l_pauses)
        if total >= R["lookahead_min_pause_total_s"]:
            longest = max(f2l_pauses, key=lambda x: x["gap"])
            ll = [p for p in phases if p["key"] in ("oll", "pll") and p["tps"]]
            f2l_moves = sum(p["move_count"] for p in f2l)
            f2l_time = sum(p["time"] or 0 for p in f2l)
            extra = ""
            if ll and f2l_time:
                f2l_tps = f2l_moves / f2l_time
                ll_tps = sum(p["move_count"] for p in ll) / sum(p["time"] for p in ll)
                if f2l_tps < R["lookahead_tps_ratio"] * ll_tps:
                    extra = (f" Your F2L ran at {f2l_tps:.1f} turns per second against {ll_tps:.1f} in the last layer, "
                             "so F2L is held back by looking, not by your fingers.")
            add("lookahead", "F2L", "Look ahead during F2L",
                f"You stopped for {total:.1f} s in F2L (longest {longest['gap']:.1f} s, in {longest['phase']}). "
                "Turn a little slower so you can find the next pair while you insert this one." + extra,
                saves_s=total * 0.7)

    # rotations in F2L
    rots = sum(p["rotations"] for p in f2l)
    if rots > R["f2l_rotations_many"]:
        add("rotations", "F2L", "Rotate less in F2L",
            f"You rotated the cube {rots} times during F2L. Inserting into the left and back slots without "
            "turning the whole cube (mirrored algorithms, or using the D/B faces) keeps your eyes on the pieces.",
            saves_s=(rots - 1) * R["seconds_per_rotation"])

    # last layer
    for key in ("oll", "pll"):
        for p in by_key.get(key, []):
            alt = p["alternative"]
            if p["skip"] or not alt or not alt["verified"]:
                continue
            diff = p["move_count"] - alt["move_count"]
            if p["two_look"]:
                add(f"{key}_full", p["title"], f"Learn the one-look {key.upper()} for {alt['case_name']}",
                    f"You solved this {key.upper()} in two steps ({p['move_count']} moves). The case is "
                    f"{alt['label']}; its algorithm is {alt['move_count']} moves: {fmt(alt['moves'])}.",
                    max(diff, 0), saves_s=max(diff, 0) * spm + 0.5, alt=fmt(alt["moves"]))
            elif diff >= R["ll_extra_moves"] and not p["used_library_alg"]:
                add(f"{key}_alg", p["title"], f"Shorter algorithm for {alt['case_name']}",
                    f"Your {key.upper()} took {p['move_count']} moves; {alt['label']} has a {alt['move_count']}-move "
                    f"algorithm: {fmt(alt['moves'])}.", diff, alt=fmt(alt["moves"]))
            rec = p["recognition"]
            if rec is not None and rec >= R["recognition_slow_s"]:
                add(f"{key}_recog", p["title"], f"Recognise {key.upper()} faster",
                    f"You waited {rec:.1f} s before starting {alt['label']}. Drilling recognition of this case "
                    f"(look at the top and two sides) could bring that near {R['recognition_good_s']} s.",
                    saves_s=rec - R["recognition_good_s"])

    # time share per phase
    if solve_time:
        groups = {"cross": by_key.get("cross", []), "f2l": f2l, "oll": by_key.get("oll", []),
                  "pll": by_key.get("pll", []) + by_key.get("auf", [])}
        for g, plist in groups.items():
            t = sum(p["time"] or 0 for p in plist)
            share = t / solve_time
            typ = R["typical_share"][g]
            if share - typ > R["share_margin"]:
                label = {"cross": "The cross", "f2l": "F2L", "oll": "OLL", "pll": "PLL"}[g]
                add(f"share_{g}", label, f"{label} takes a big part of your time",
                    f"{label} took {t:.1f} s, {share * 100:.0f}% of your solve; for most CFOP solvers it is about "
                    f"{typ * 100:.0f}%.", saves_s=(share - typ) * solve_time * 0.5)

    # moves that cancel
    solve_moves = [m for p in phases if p["key"] != "inspection" for m in p["moves"]]
    wasted = count_moves(solve_moves) - count_moves(simplify(solve_moves))
    if wasted >= R["cancel_min_moves"]:
        add("cancel", "Whole solve", "Moves that cancel out",
            f"{wasted} turns cancel or merge with the turn next to them (like U U' or R R). "
            "Look for these spots when you practise the same scramble.", wasted)
    return tips

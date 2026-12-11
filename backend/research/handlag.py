"""Stage A1 check: does fingertip speed (and the cube crop's motion) rise around turn times?  Mean of the
signal's rank within its solve (0-1, 0.5 = no link) at lags from the app's turn times; a timing offset
between the hand file and the turn times would show as a bump away from lag 0.

    .venv-hands/Scripts/python research/handlag.py <times.json> <dir with sample_<n>.npz>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from handstats import hands, tip_speed  # noqa: E402

info = json.load(open(sys.argv[1]))
lags = np.round(np.arange(-0.4, 0.41, 0.1), 2)
acc = {(s, w): [[] for _ in lags] for s in ("hands", "cube") for w in ("all", "seen")}
for n, i in info.items():
    z = np.load(os.path.join(sys.argv[2], f"sample_{n}.npz"))
    F, P, _ = hands(z)
    t, fps = z["t"], float(z["fps"])
    m = np.array(i["motion"])[np.clip((t * i["motion_fps"]).round().astype(int), 0, len(i["motion"]) - 1)]
    use = (t >= i["window"][0]) & (t <= i["window"][1])
    for s, v in (("hands", tip_speed(F, P, fps)), ("cube", m)):
        v = np.where(use, v, np.nan)
        ok = ~np.isnan(v)
        r = np.full(len(v), np.nan)
        r[ok] = v[ok].argsort().argsort() / max(ok.sum() - 1, 1)
        for mv, a, c in i["moves"]:
            if mv[0] in "xyz":
                continue
            for j, lag in enumerate(lags):
                k = int(round((a + lag - t[0]) * fps))
                if 0 <= k < len(r) and not np.isnan(r[k]):
                    acc[s, "all"][j].append(r[k])
                    if c is not None:
                        acc[s, "seen"][j].append(r[k])
print("lag      ", "  ".join(f"{x:+.1f}" for x in lags))
for k, v in acc.items():
    print(f"{k[0]:5s} {k[1]:4s}", "  ".join(f"{np.mean(x):.2f}" for x in v))

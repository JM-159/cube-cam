"""B1: CubeCheck's grid and colours drawn on 50 frames (evenly spread, half settled and half mid-turn, not picked
by how they look), or on given frames.  Left: the picture; right: the same with the corners, each sticker's colour,
X = "covered", and a thick black ring where the sticker fits none of the cube states around that moment.

    .venv/Scripts/python research/b1overlay.py <times.json> <dir> <out dir> [sample:frame-index ...]
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from b1score import TO_LETTER, CLS  # noqa: E402
from harness import MID_TURN  # noqa: E402

BGR = {"W": (255, 255, 255), "R": (0, 0, 230), "G": (0, 170, 0), "Y": (0, 230, 255), "O": (0, 130, 255), "B": (230, 80, 0)}
FACE = {"U": (2, 3, 6, 1), "R": (6, 3, 4, 5), "F": (1, 6, 5, 0)}
SQ = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def draw(f, z, k, wrong):
    c = z["corners"][k]
    lo, hi = c.min(0), c.max(0)
    side = max(float((hi - lo).max()) * 1.7, 120)
    m = (lo + hi) / 2
    S = 520
    A = np.array([[S / side, 0, S / 2 - m[0] * S / side], [0, S / side, S / 2 - m[1] * S / side]], np.float32)
    a = cv2.warpAffine(f, A, (S, S), flags=cv2.INTER_AREA)
    b = a.copy()
    for fi, (name, q) in enumerate(FACE.items()):
        col = (255, 0, 255) if z["face"][k][fi] else (120, 120, 120)
        M = cv2.getPerspectiveTransform(SQ, c[list(q)].astype(np.float32))
        pts = lambda p: (cv2.perspectiveTransform(np.float32([p]), M)[0] @ A[:, :2].T + A[:, 2]).astype(int)  # noqa: E731
        for v in range(4):
            for p in ([(v / 3, 0), (v / 3, 1)], [(0, v / 3), (1, v / 3)]):
                p0, p1 = pts(p)
                cv2.line(b, tuple(map(int, p0)), tuple(map(int, p1)), col, 2 if v in (0, 3) else 1, cv2.LINE_AA)
        if not z["face"][k][fi]:
            continue
        for j in range(9):
            x, y = map(int, pts([((j % 3 + .5) / 3, (j // 3 + .5) / 3)])[0])
            ch = CLS[z["probs"][k][fi * 9 + j].argmax()]
            if ch == "x":
                for s in (1, -1):
                    cv2.line(b, (x - 11, y - 11 * s), (x + 11, y + 11 * s), (0, 0, 0), 6, cv2.LINE_AA)
                    cv2.line(b, (x - 11, y - 11 * s), (x + 11, y + 11 * s), (255, 255, 255), 2, cv2.LINE_AA)
            else:
                bad = (k, fi * 9 + j) in wrong
                cv2.circle(b, (x, y), 15 if bad else 11, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(b, (x, y), 9, BGR[TO_LETTER[ch]], -1, cv2.LINE_AA)
    return np.hstack([a, b])


def main() -> None:
    times, d, out, want = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    info = json.load(open(times))
    os.makedirs(out, exist_ok=True)
    diag = np.load(f"{d}/diag.npy")
    diag = diag[diag[:, 1] == 1]
    zs = {s: {k: v for k, v in np.load(f"{d}/cubecheck/sample_{s}.npz").items()} for s in range(3, 14)}
    todo = [(int(a.split(":")[0]), int(a.split(":")[1])) for a in want]
    if not todo:
        for n, s in enumerate(range(3, 14)):
            z, (t0, t1) = zs[s], info[str(s)]["window"]
            turns = np.array([m[1] for m in info[str(s)]["moves"] if m[0][0] not in "xyz"])
            mid = np.abs(z["t"][:, None] - turns[None]).min(1) < MID_TURN
            ok = z["found"] & (z["t"] >= t0) & (z["t"] <= t1)
            count = 5 if n < 6 else 4
            for half, sel in (("s", ok & ~mid), ("m", ok & mid)):
                k = np.nonzero(sel)[0]
                c = (count + 1) // 2 if (half == "s") == (n % 2 == 0) else count // 2
                todo += [(s, int(k[int((q + .5) / c * len(k))])) for q in range(c)]
    sheet = []
    for s, k in sorted(todo):
        z = zs[s]
        turns = np.array([m[1] for m in info[str(s)]["moves"] if m[0][0] not in "xyz"])
        mid = np.abs(z["t"][k] - turns).min() < MID_TURN
        e = diag[(diag[:, 0] == s) & (diag[:, 2] == k)]
        wrong = {(k, int(r[3])) for r in e if r[4] != r[5]}
        cap = cv2.VideoCapture(info[str(s)]["video"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(z["i"][k]))
        ok, f = cap.read()
        im = draw(f, z, k, wrong)
        cv2.rectangle(im, (0, 0), (1040, 26), (0, 0, 0), -1)
        cv2.putText(im, f"{s}:{k}  {z['t'][k]:.2f}s {'mid-turn' if mid else 'settled'}  wrong {len(wrong)}/{len(e)}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(f"{out}/sample_{s:02d}_{k:04d}_{'mid' if mid else 'settled'}.png", im)
        sheet.append(im)
        print(s, k, mid, f"{len(wrong)}/{len(e)}")
    for p in range(0, len(sheet), 6):
        t = sheet[p:p + 6]
        t += [np.zeros_like(sheet[0])] * (6 - len(t))
        cv2.imwrite(f"{out}/sheet_{p // 6}.jpg", np.vstack([np.hstack(t[q:q + 2]) for q in (0, 2, 4)]))


main()

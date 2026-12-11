"""Test the turn model (research/kaggle/train_turns.py) on the real samples, here on this machine:
crop the cube in every frame of the marked solve with the app's cube finder (as the synthetic crops
imitate), run the model, and compare the moves it outputs with the typed moves (edit distance).

    .venv/Scripts/python research/evalturns.py <turns.pt> <tag> [samples...]
Writes Sample Video/scans/runs/<date>_<time>_turns-<tag>/results.json.
"""

from __future__ import annotations

import datetime as dt
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "kaggle"))

import cubecam.tracking.detect as D  # noqa: E402
from cases import CASES  # noqa: E402
from cubecam.cube.model import split_move  # noqa: E402
from cubecam.cube.notation import parse  # noqa: E402
from cubecam.vision.video import _small_gray, motion_map  # noqa: E402
from harness import SCANS  # noqa: E402
from train_turns import CLASSES, TurnNet, edit, segments  # noqa: E402

SV = "D:/Claude/Cube Cam/Sample Video"
CROP = 128
POWER = {1: "", 3: "'", 2: "2"}


def crops(path: str, t0: float, t1: float) -> tuple[np.ndarray, float]:
    """The cube crop of every frame.  First pass: the app's motion map (where things move), so the
    finder ignores still things (sample 9's box), as the app reads."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    i0, i1 = int(max(0, t0 - 0.3) * fps), int((t1 + 0.3) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    prev = change = None
    for i in range(i0, i1):
        ok, f = cap.read()
        if not ok:
            break
        g = _small_gray(f)
        if prev is not None:
            d = np.abs(g - prev)
            change = d.astype(np.float32) if change is None else change + d
        prev = g
    mmap = motion_map(change, i1 - i0)
    # second pass: where the finder sees the cube in each frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    hints, hint, shape, gaps = [], None, None, []
    for i in range(i0, i1):
        ok, f = cap.read()
        if not ok:
            break
        shape = f.shape[:2]
        if i % 3 == 0 or hint is None:
            xy, _, _, h2 = D.find_stickers(f, hint, motion=mmap)
            if h2:
                hint = h2
            if len(xy) >= 4:  # gap to the nearest other sticker = about one cubie
                d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
                np.fill_diagonal(d, np.inf)
                gaps.append(float(np.median(d.min(1))))
        hints.append(hint)
    known = [h for h in hints if h is not None]
    if not known:
        return np.zeros((0, CROP, CROP, 3), np.uint8), fps
    # one crop size for the whole solve (the cube hardly changes size; the finder's box shrinks
    # when it sees only a few stickers), from the larger boxes; the centre follows the cube
    # (the synthetic crops are about 5-7 cubies across)
    side = max(6.0 * float(np.median(gaps)) if gaps else 0.0, 0.15 * min(shape))
    cx, cy = known[0][0], known[0][1]
    centres = []
    for h in hints:
        if h is not None:
            cx, cy = 0.6 * cx + 0.4 * h[0], 0.6 * cy + 0.4 * h[1]
        centres.append((cx, cy))
    # third pass: the crops
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    out = []
    for cx, cy in centres:
        ok, f = cap.read()
        if not ok:
            break
        sc = CROP / side
        A = np.array([[sc, 0, CROP / 2 - sc * cx], [0, sc, CROP / 2 - sc * cy]], np.float32)
        out.append(cv2.warpAffine(f, A, (CROP, CROP), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(out), fps


@torch.no_grad()
def predict(model, v: np.ndarray, size: int, dev) -> np.ndarray:
    o = (CROP - size) // 2
    x = torch.from_numpy(v[:, o:o + size, o:o + size].astype(np.float32) / 255).permute(0, 3, 1, 2)
    feats = []
    for s in range(0, len(x), 256):
        feats.append(model.frame(x[s:s + 256].to(dev)).float())
    f = torch.cat(feats).T[None]
    h = model.stages[0](f)
    for st in model.stages[1:]:
        h = st(torch.softmax(h, 1))
    return h[0].argmax(0).cpu().numpy()


def typed(n: int) -> list[str]:
    toks = []
    for _, m in CASES[n]["steps"]:
        for mv in parse(m):
            base, power = split_move(mv)
            toks.append(base + POWER[power])
    return toks


def main(weights: str, tag: str, samples: list[int]) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(weights, map_location=dev, weights_only=False)
    mae = "config" in ck  # research/train_videomae.py (pretrained VideoMAE) rather than train_turns.py
    if mae:
        from transformers import VideoMAEConfig
        import train_videomae as TV
        model = TV.TurnMAE(VideoMAEConfig(**ck["config"])).to(dev).eval()
    else:
        model = TurnNet().to(dev).eval()
    model.load_state_dict(ck["model"])
    win = json.load(open(os.path.join(SCANS, "windows.json")))
    out = os.path.join(SCANS, "runs", dt.datetime.now().strftime("%Y-%m-%d_%H%M") + f"_turns-{tag}")
    os.makedirs(out)
    res = {"weights": weights, "val": ck.get("val"), "samples": {}}
    tot_e = tot_n = 0
    for n in samples:
        vids = glob.glob(f"{SV}/1080p_app/sample-{n}_*.mp4")
        if not vids or str(n) not in win:
            print("skip", n)
            continue
        t0, t1 = win[str(n)]
        v, fps = crops(vids[0], t0, t1)
        if mae:
            pred = TV.predict(model, TV.prep(v, False), dev).argmax(1)
        else:
            pred = predict(model, v, ck.get("size", 112), dev)
        got = segments(pred, max(2, round(fps / 30)))
        truth = typed(n)
        e = edit(got, truth)
        tot_e += e
        tot_n += len(truth)
        res["samples"][n] = {"frames": len(v), "fps": fps, "typed": len(truth), "output": len(got), "edit": e,
                             "error": round(e / len(truth), 3), "moves": " ".join(got)}
        print(n, json.dumps({k: v_ for k, v_ in res["samples"][n].items() if k != "moves"}), flush=True)
        cv2.imwrite(os.path.join(out, f"crops_{n}.jpg"), np.hstack([v[i] for i in np.linspace(0, len(v) - 1, 10).astype(int)]))
    res["error"] = round(tot_e / max(tot_n, 1), 3)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    print("overall move error", res["error"], "->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]] or [3, 4, 5, 6, 7, 8, 9, 10, 11])

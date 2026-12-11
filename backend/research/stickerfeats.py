"""Option 1 for the turn model: per-frame readings from the app's sticker model instead of raw pixels.

For each frame of a video: the stickers the app's sticker model finds (frame position, face
direction, score), with the app's cube finder and motion map, exactly as the app reads; plus a
small grey picture of the cube's area (16 x 16) for motion.  Colours are left out on purpose: the
moves are named by layer as the cube is held, which the sticker positions and face directions show,
and colour is where drawn and real video differ most.

    .venv/Scripts/python research/stickerfeats.py synth <set folder> <out folder> [--every K] [--limit N]
    .venv/Scripts/python research/stickerfeats.py real <out folder> [samples...]
Writes one <name>.npz per clip / sample:
    n      T          stickers found per frame
    st     sum(n) x 6 x, y (frame pixels), face direction x, y, z, score  (float16)
    hint   T x 3      the finder's cube box (cx, cy, side), nan where lost
    grey   T x 16 x 16  the cube area in grey (for motion), uint8
    size   (w, h), fps
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import cubecam.tracking.detect as D  # noqa: E402
import fastdetect  # noqa: E402
from cubecam.vision.video import _small_gray, motion_map  # noqa: E402

fastdetect.install()
SV = "D:/Claude/Cube Cam/Sample Video"


def _frames(path: str, i0: int, i1: int, step: int):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    for i in range(i0, i1):
        ok, f = cap.read()
        if not ok:
            return
        if (i - i0) % step == 0:
            yield f


def extract(path: str, i0: int = 0, i1: int | None = None, step: int = 1) -> dict:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if i1 is None:
        i1 = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    # first pass: the app's motion map over the part read
    prev = change = None
    count = 0
    for f in _frames(path, i0, i1, 1):
        g = _small_gray(f)
        if prev is not None:
            d = np.abs(g - prev)
            change = d.astype(np.float32) if change is None else change + d
        prev = g
        count += 1
    mmap = motion_map(change, count)
    ns, sts, hints, greys = [], [], [], []
    hint, size = None, (0, 0)
    for f in _frames(path, i0, i1, step):
        h, w = f.shape[:2]
        size = (w, h)
        xy, n, s, h2 = D.find_stickers(f, hint, motion=mmap)
        hint = h2
        ns.append(len(xy))
        if len(xy):
            sts.append(np.hstack([xy, n, s[:, None]]).astype(np.float16))
        hints.append(hint if hint is not None else (np.nan, np.nan, np.nan))
        if hint is not None:
            cx, cy, side = hint
            side = max(side, 16.0)
            sc = 16 / side
            A = np.array([[sc, 0, 8 - sc * cx], [0, sc, 8 - sc * cy]], np.float32)
            g = cv2.warpAffine(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), A, (16, 16), flags=cv2.INTER_AREA,
                               borderMode=cv2.BORDER_REPLICATE)
        else:
            g = np.zeros((16, 16), np.uint8)
        greys.append(g)
    return {"n": np.array(ns, np.int16), "st": np.concatenate(sts) if sts else np.zeros((0, 6), np.float16),
            "hint": np.array(hints, np.float32), "grey": np.array(greys, np.uint8), "size": np.array(size),
            "fps": np.array(fps / step)}


def synth(src: str, out: str, every: int = 1, limit: int | None = None, offset: int = 0) -> None:
    os.makedirs(out, exist_ok=True)
    clips = sorted(glob.glob(os.path.join(src, "clip_*.json")))[offset::every]
    if limit:
        clips = clips[:limit]
    t0 = time.time()
    done = 0
    for k, jp in enumerate(clips):
        name = os.path.basename(jp)[:-5]
        dst = os.path.join(out, name + ".npz")
        if os.path.exists(dst):
            continue
        if not json.load(open(jp))["solved"]:
            continue
        np.savez_compressed(dst, **extract(jp[:-5] + ".mp4"))
        done += 1
        if done % 50 == 0:
            el = time.time() - t0
            print(f"{k + 1}/{len(clips)} {el:.0f}s ({el / done:.2f}s per clip)", flush=True)
    print("done", len(clips), f"{time.time() - t0:.0f}s", flush=True)


def real(out: str, samples: list[int]) -> None:
    from harness import SCANS

    os.makedirs(out, exist_ok=True)
    win = json.load(open(os.path.join(SCANS, "windows.json")))
    for n in samples:
        vids = glob.glob(f"{SV}/1080p_app/sample-{n}_*.mp4")
        if not vids or str(n) not in win:
            print("skip", n)
            continue
        fps = cv2.VideoCapture(vids[0]).get(cv2.CAP_PROP_FPS)
        step = max(1, round(fps / 30))  # the synthetic clips are 30 fps
        t0, t1 = win[str(n)]
        i0, i1 = int(max(0, t0 - 0.3) * fps), int((t1 + 0.3) * fps)
        t = time.time()
        r = extract(vids[0], i0, i1, step)
        r["t0"] = np.array(i0 / fps)
        np.savez_compressed(os.path.join(out, f"sample_{n}.npz"), **r)
        print(n, len(r["n"]), "frames", f"{float(np.mean(r['n'])):.1f} stickers per frame", f"{time.time() - t:.0f}s",
              flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synth", "real"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "synth":
        synth(a.args[0], a.args[1], a.every, a.limit, a.offset)
    else:
        real(a.args[0], [int(s) for s in a.args[1:]] or [3, 4, 5, 6, 7, 8, 9, 10])

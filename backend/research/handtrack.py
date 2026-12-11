"""Stage A1 of PROMPT-hand-tracking.md: MediaPipe Hand Landmarker on every frame of each marked solve.

    .venv-hands/Scripts/python research/handtrack.py <times.json> <out dir> [--mode video|image]
        [--conf 0.5] [--crop | --pad 0.5] [--samples 3,4]

--mode video: MediaPipe follows the hands from frame to frame (its normal way for videos);
       image: every frame on its own (finds the palm anew each time).
--crop: a square around where things move (the hands and cube) instead of the whole picture.  On these
       videos the hands already fill the picture's height, so this only cuts off its sides: don't use.
--pad p: the opposite - a grey border of p x the picture's height all round, so the hands look smaller.
Writes <out dir>/sample_<n>.npz: fps, first (first frame's number), t (seconds, per frame), and per
frame and slot (0 = the hand on the picture's left, 1 = on its right, by wrist position):
found, xy (21 points, pixels of the full picture), z, world (21x3, metres), side (MediaPipe's own
"Left"/"Right") and score.  Slots are re-sorted later (handstats.py); here simply in MediaPipe's order.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = "D:/Claude/Cube Cam/Sample Video/scans/hands/model/hand_landmarker.task"
PAD = 0.3


def moving_square(path: str, i0: int, i1: int) -> tuple[int, int, int]:
    """(x, y, side) of a square holding nearly all the picture's motion, with a margin."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    prev = tot = None
    W, H = int(cap.get(3)), int(cap.get(4))
    for i in range(i0, i1):
        ok, f = cap.read()
        if not ok:
            break
        if (i - i0) % 3:
            continue
        g = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (W // 8, H // 8), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)
        if prev is not None:
            d = np.maximum(np.abs(g - prev) - 4, 0)
            tot = d if tot is None else tot + d
        prev = g
    xs, ys = tot.sum(0), tot.sum(1)
    q = lambda v, p: int(np.searchsorted(np.cumsum(v) / v.sum(), p)) * 8  # noqa: E731
    x0, x1, y0, y1 = q(xs, 0.02), q(xs, 0.98), q(ys, 0.02), q(ys, 0.98)
    side = int(min(H, max(1.5 * max(x1 - x0, y1 - y0), 320)))
    x = int(np.clip((x0 + x1) / 2 - side / 2, 0, W - side))
    y = int(np.clip((y0 + y1) / 2 - side / 2, 0, H - side))
    return x, y, side


def track(path: str, t0: float, t1: float, mode: str, conf: float, crop: bool, pad: float = 0.0) -> dict:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i0, i1 = int(max(0, t0 - PAD) * fps), min(total, int((t1 + PAD) * fps) + 1)
    W, H = int(cap.get(3)), int(cap.get(4))
    x, y, side = moving_square(path, i0, i1) if crop else (0, 0, 0)
    video = mode == "video"
    opt = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=conf, min_hand_presence_confidence=conf, min_tracking_confidence=conf)
    T = i1 - i0
    r = {"found": np.zeros((T, 2), bool), "xy": np.full((T, 2, 21, 2), np.nan, np.float32),
         "z": np.full((T, 2, 21), np.nan, np.float32), "world": np.full((T, 2, 21, 3), np.nan, np.float32),
         "side": np.full((T, 2), "", "U5"), "score": np.zeros((T, 2), np.float32)}
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    n = 0
    with vision.HandLandmarker.create_from_options(opt) as lm:
        for k in range(T):
            ok, f = cap.read()
            if not ok:
                break
            n = k + 1
            if crop:
                f = f[y:y + side, x:x + side]
            if pad:
                b = int(pad * f.shape[0])
                f = cv2.copyMakeBorder(f, b, b, b, b, cv2.BORDER_CONSTANT, value=(128, 128, 128))
                x = y = -b
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f[..., ::-1]))
            res = lm.detect_for_video(img, int(round(k * 1000 / fps))) if video else lm.detect(img)
            h, w = f.shape[:2]
            for s, (pts, wpts, hd) in enumerate(zip(res.hand_landmarks[:2], res.hand_world_landmarks, res.handedness)):
                r["found"][k, s] = True
                r["xy"][k, s] = [(p.x * w + x, p.y * h + y) for p in pts]
                r["z"][k, s] = [p.z * w for p in pts]
                r["world"][k, s] = [(p.x, p.y, p.z) for p in wpts]
                r["side"][k, s], r["score"][k, s] = hd[0].category_name, hd[0].score
    r = {a: b[:n] for a, b in r.items()}
    return {**r, "fps": fps, "first": i0, "t": (i0 + np.arange(n)) / fps, "size": (W, H), "crop": (x, y, side)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("times"), ap.add_argument("out")
    ap.add_argument("--mode", default="video"), ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--pad", type=float, default=0.0)
    ap.add_argument("--crop", action="store_true"), ap.add_argument("--samples", default="")
    a = ap.parse_args()
    info = json.load(open(a.times))
    os.makedirs(a.out, exist_ok=True)
    for n in [int(s) for s in a.samples.split(",")] if a.samples else sorted(int(k) for k in info):
        t = time.time()
        r = track(info[str(n)]["video"], *info[str(n)]["window"], a.mode, a.conf, a.crop, a.pad)
        np.savez_compressed(os.path.join(a.out, f"sample_{n}.npz"), **r)
        f = r["found"]
        print(f"{n}: {len(f)} frames, any hand {f.any(1).mean():.0%}, both {f.all(1).mean():.0%}, crop {r['crop']},"
              f" {1000 * (time.time() - t) / max(len(f), 1):.0f} ms/frame", flush=True)


if __name__ == "__main__":
    main()

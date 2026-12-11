"""Save VideoMAE's per-frame turn probabilities for the real samples, so the decoder can use them
(decoder_mae.py) without running the network each time.

    .venv/Scripts/python research/maeprobs.py <weights.pt> <out dir> [samples...]
Writes <out dir>/sample_<n>.npz: probs (frames x classes), t_start (seconds of the first crop), fps,
classes.  The crops are the ones realpack.py made (Sample Video/synth/real_crops/crops); the first
crop is at int(max(0, t0 - 0.3) * fps) / fps, as evalturns.crops cuts them.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import train_videomae as TV  # noqa: E402

REAL = "D:/Claude/Cube Cam/Sample Video/synth/real_crops"
SCANS = "D:/Claude/Cube Cam/Sample Video/scans"


def main(weights: str, out: str, samples: list[int]) -> None:
    from transformers import VideoMAEConfig

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(weights, map_location=dev, weights_only=False)
    model = TV.TurnMAE(VideoMAEConfig(**ck["config"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    win = json.load(open(os.path.join(SCANS, "windows.json")))
    lab = json.load(open(os.path.join(REAL, "labels.json")))
    os.makedirs(out, exist_ok=True)
    for n in samples:
        fps = lab[f"sample_{n}"]["fps"]
        v = TV.read_crop_video(os.path.join(REAL, "crops", f"sample_{n}_crop.mp4"))
        with torch.no_grad():
            p = TV.predict(model, TV.prep(v, False), dev)
        t_start = int(max(0, win[str(n)][0] - 0.3) * fps) / fps
        np.savez_compressed(os.path.join(out, f"sample_{n}.npz"), probs=np.asarray(p, np.float32), t_start=t_start,
                            fps=fps, classes=np.array(TV.CLASSES))
        print(n, len(v), "frames", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]] or list(range(3, 14)))

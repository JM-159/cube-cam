"""Stage B1 of PROMPT-hand-tracking.md: run CubeCheck's ONNX models on every frame of the marked solves.

    .venv-hands/Scripts/python research/cubecheckrun.py <times.json> <out dir> [samples...]

A benchmark only.  CubeCheck (darshanvss, AGPL-3.0) is not part of Cube Cam: its models stay in the
git-ignored research/external/cubecheck, and this wrapper was written from its published
description (model card, docs/how-it-works.md) and by trying inputs - none of its code was read or copied.

As its description: the finder sees the whole frame at 256 x 256 (letterboxed), and if unsure
(< 0.5) looks again twice closer round its rough guess; the refiner sees a close-up round the corners
(1.35 x their extent), twice; from one frame to the next the refiner starts at the last corners.  A cube
counts when the refiner is sure (>= 0.5) and at least two faces come out as proper four-sided shapes.  The faces
are straightened to 72 x 72 and the reader gives each sticker one of six colours or "covered".

Corner order (found by drawing them): 0-5 clockwise round the outline from the lower left, 6 the middle one.
Writes <out dir>/sample_<n>.npz, per frame: i, t, found, score (finder, refiner), corners (7 x 2, pixels),
face (3: U, R, F as held: usable), probs (27 x 7, sticker order U R F as in the 54-letter cube string; classes URFDLBx).
"""

from __future__ import annotations

import json
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "cubecheck")
# each face's corners: top left, top right, bottom right, bottom left
FACE = {"U": (2, 3, 6, 1), "R": (6, 3, 4, 5), "F": (1, 6, 5, 0)}
PX, MARGIN, BAR = 72, 1.35, 0.5
THIN = 0.12      # a face thinner than this share of the cube's longest edge is seen edge-on: not used


class CubeCheck:
    def __init__(self, threads: int = 3):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.finder, self.refiner, self.reader = [
            ort.InferenceSession(os.path.join(MODELS, f), so, providers=["CPUExecutionProvider"])
            for f in ("finder.onnx", "refiner.onnx", "reader-3.onnx")]
        self.last: np.ndarray | None = None

    @staticmethod
    def _corners(net, img: np.ndarray) -> tuple[np.ndarray, float]:
        x = (img[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None]
        c, p = net.run(None, {"image": x})
        return c[0] * 256, float(p[0])

    @staticmethod
    def _square(f: np.ndarray, cx: float, cy: float, side: float):
        s = 256 / side
        A = np.array([[s, 0, 128 - s * cx], [0, s, 128 - s * cy]], np.float32)
        if s < 1:  # warpAffine doesn't average when shrinking
            k = 1 / s
            f = cv2.GaussianBlur(f, (0, 0), 0.4 * k) if k > 1.3 else f
        return cv2.warpAffine(f, A, (256, 256), flags=cv2.INTER_LINEAR), A

    def _look(self, net, f, cx, cy, side):
        g, A = self._square(f, cx, cy, side)
        c, p = self._corners(net, g)
        return (c - A[:, 2]) / A[0, 0], p

    def _refine(self, f, c):
        p = 0.0
        for _ in range(2):
            lo, hi = c.min(0), c.max(0)
            side = max(MARGIN * float((hi - lo).max()), 32.0)
            c, p = self._look(self.refiner, f, *((lo + hi) / 2), side)
        return c, p

    def read(self, f: np.ndarray, follow: bool = True):
        """(found, (finder score, refiner score), corners, usable faces, probs 27 x 7)"""
        h, w = f.shape[:2]
        tries = []
        if follow and self.last is not None:
            c, p = self._refine(f, self.last)
            tries.append((np.nan, p, c))
        if not tries or not self._good(*tries[-1][1:])[0]:
            g = cv2.resize(f, (256, round(256 * h / w)), interpolation=cv2.INTER_AREA)
            top = (256 - g.shape[0]) // 2
            sq = np.zeros((256, 256, 3), np.uint8)
            sq[top:top + g.shape[0]] = g
            c, pf = self._corners(self.finder, sq)
            c = (c - [0, top]) * (w / 256)
            if pf < BAR:
                m = (c.min(0) + c.max(0)) / 2
                c2, p2 = self._look(self.finder, f, *m, w / 2)
                if p2 > pf:
                    c, pf = c2, p2
            c, p = self._refine(f, c)
            tries.append((pf, p if pf >= BAR else 0.0, c))
        for pf, p, c in tries:
            ok, use = self._good(p, c)
            if ok:
                break
        self.last = c if ok else None
        return ok, (pf, p), c, use, self._read(f, c) if ok else np.full((27, 7), np.nan, np.float32)

    @staticmethod
    def _good(p: float, c: np.ndarray):
        edge = max(np.linalg.norm(c[a] - c[b]) for q in FACE.values() for a, b in zip(q, q[1:] + q[:1]))
        use = []
        for q in FACE.values():
            v = c[list(q)]
            d = np.roll(v, -1, 0) - v
            cross = d[:, 0] * np.roll(d, -1, 0)[:, 1] - d[:, 1] * np.roll(d, -1, 0)[:, 0]
            area = 0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1])
            use.append(bool((cross > 0).all() and area / np.linalg.norm(d, axis=1).max() >= THIN * edge))
        return p >= BAR and sum(use) >= 2, np.array(use)

    def faces(self, f: np.ndarray, c: np.ndarray) -> np.ndarray:
        e = PX - 1
        to = np.float32([[0, 0], [e, 0], [e, e], [0, e]])
        out = []
        for q in FACE.values():
            M = cv2.getPerspectiveTransform(c[list(q)].astype(np.float32), to)
            out.append(cv2.warpPerspective(f, M, (PX, PX), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))
        return np.stack(out)

    def _read(self, f, c) -> np.ndarray:
        x = (self.faces(f, c)[..., ::-1].astype(np.float32) / 255).transpose(0, 3, 1, 2)[None]
        return self.reader.run(None, {"faces": x})[0][0]


def main() -> None:
    info = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for n in [int(x) for x in sys.argv[3:]] or sorted(int(k) for k in info):
        cc = CubeCheck()
        cap = cv2.VideoCapture(info[str(n)]["video"])
        fps = cap.get(cv2.CAP_PROP_FPS)
        t0, t1 = info[str(n)]["window"]
        # the same stretch the app reads: 1.5 s before the marked solve to 0.5 s after
        i0, i1 = max(0, int((t0 - 1.5) * fps)), min(int(cap.get(7)), int((t1 + 0.5) * fps) + 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        rec, t = [], time.time()
        for i in range(i0, i1):
            ok, f = cap.read()
            if not ok:
                break
            rec.append((i, *cc.read(f)))
        np.savez_compressed(os.path.join(out, f"sample_{n}.npz"), i=np.array([r[0] for r in rec]), t=np.array([r[0] for r in rec]) / fps,
                            found=np.array([r[1] for r in rec]), score=np.array([r[2] for r in rec], np.float32),
                            corners=np.array([r[3] for r in rec], np.float32), face=np.array([r[4] for r in rec]),
                            probs=np.array([r[5] for r in rec], np.float32), fps=fps)
        fnd = np.array([r[1] for r in rec])
        print(f"{n}: {len(rec)} frames, cube read in {fnd.mean():.0%}, {1000 * (time.time() - t) / len(rec):.0f} ms/frame", flush=True)


if __name__ == "__main__":
    main()

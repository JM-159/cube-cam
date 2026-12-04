"""Step 4: scan_video that decodes only the marked solve (plus LEAD before / TAIL after) in both
passes, by seeking, instead of decoding the whole file twice. Same readings for the same frames."""
from __future__ import annotations

import cv2
import numpy as np

import cubecam.vision.video as V


def scan_video(path, progress=None, method="auto", start=None, end=None):
    if start is None or end is None:
        return _orig(path, progress, method, start, end)
    from cubecam.tracking import detect

    cap = V._open(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i_from = max(0, int((start - V.LEAD) * fps))
    i_to = min(n_total, int((end + V.TAIL) * fps) + 1)
    # one decode of the part: motion first (kept per frame), frames read afterwards in a second
    # seek-and-decode of the same part
    cap.set(cv2.CAP_PROP_POS_FRAMES, i_from)
    motion = np.zeros(n_total)
    prev = None
    for i in range(i_from, i_to):
        ok, f = cap.read()
        if not ok:
            break
        g = V._small_gray(f)
        motion[i] = 0.0 if prev is None else float(np.mean(np.abs(g - prev)))
        prev = g
    cap.release()
    part = motion[i_from:i_to]
    low = float(np.mean(np.sort(part)[: max(3, len(part) // 5)]))
    thr = low * 1.8 + 1.0
    still = np.append(motion[1:], motion[-1]) <= thr
    cap = V._open(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i_from)
    obs, hint = [], None
    for i in range(i_from, i_to):
        ok, frame = cap.read()
        if not ok:
            break
        if not still[i]:
            continue
        if frame.shape[1] > V.READ_WIDTH:
            frame = cv2.resize(frame, (V.READ_WIDTH, round(frame.shape[0] * V.READ_WIDTH / frame.shape[1])), interpolation=cv2.INTER_AREA)
        faces, hint, rot, odd = detect.read_faces(frame, hint, with_rotation=True)
        if faces:
            f = faces.get("F", (["#808080"] * 9, [False] * 9))
            obs.append(V.Observation(round(i / fps, 3), f[0], f[1], faces=faces, rotation=None if rot is None else rot.round(4).tolist(), odd=odd))
    cap.release()
    return V.VideoScan(fps, n_total / fps, width, height, n_total, obs, [round(x, 2) for x in motion], [])


_orig = V.scan_video

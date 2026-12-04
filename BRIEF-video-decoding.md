# Brief: video decoding improvements for Cube Cam

**Goal:** Cube Cam should reconstruct a solve from **video + start state only**, with the typed solution optional (used only for checking). It should also give better F2L/OLL/PLL advice.

**Scope:** code only. No new hardware, no new videos needed for steps 1–6. Do not retrain the sticker model until step 8.

**How to work**
- Keep all research code and outputs in `backend/research`, and keep all results in `Sample Video\scans`. Scratch space can be wiped, so never leave results only there.
- Measure every change on **all 6 samples** against the baseline from step 1. Report the numbers before moving on.
- Never overwrite the baseline results. Write each run to a new, dated folder.
- Update the project notes after each step. Record what changed, the numbers, and what failed.
- Stop and report to me after each step. Ask before any change to the live web app, Supabase, or the trained model.

---

## Step 1. Baseline metrics harness

**What:** one command that runs the current pipeline on all 6 samples and writes a metrics table.

**Metrics, per sample and overall:**
- Stickers detected per frame (mean) and stickers kept in a reading (mean). The current figures are about 11 and about 5.
- Percentage of frames with 10 or more detections that produce no reading.
- Stickers per reading, and the number of faces per reading.
- Single-frame sticker error rate, split into settled frames and mid-turn frames. Use the typed moves as the reference.
- Turn number at which the tracker first loses the thread.
- Runtime per video.

**Done when:** the table exists for all 6 samples, is saved, and is reproducible from one command.

---

## Step 2. Geometry-based face building (limits #1, #2)

**Why:** a corner view shows 3 faces, which is 27 stickers. Today about 5 of about 11 detected stickers survive (45%). A perspective fit needs only 4 points per face.

**How:**
1. Group detections into candidate faces.
2. Per face, fit a homography from the detected sticker centres to an ideal 3×3 grid with RANSAC (`cv2.findHomography`). Use at least 4 points, and reject outliers by reprojection error.
3. Snap each kept detection to its (face, row, col).
4. Better: fit all visible faces as **one cube pose**, since the faces share one rotation. Use it to resolve which face is U, F or R, and to fill grid positions consistently.
5. If a face has fewer than 4 good points, fall back to the current method.

**Done when:**
- Mean stickers kept per reading is at least 8 (target).
- At least 90% of frames with 10 or more detections produce a reading (target).
- Sticker error rate on settled frames does not get worse.
- Report all three against the baseline.

---

## Step 3. Better per-frame readings (limits #3, #5)

1. **Settled-frame gating:** use the existing motion signal to mark settled windows. Combine readings across each window by voting or averaging. Do not trust single mid-turn frames.
2. **Probabilities, not hard colours:** each sticker read outputs a probability over the 6 colours, or "unknown". Step 5 needs this.
3. **Hand occlusion mask (optional, measure first):** run MediaPipe Hand Landmarker (21 keypoints per hand). Mark stickers inside the hand hull as "unknown" instead of guessing.
4. **HDR conversion:** replace the plain conversion with proper tone mapping when making the 1080p copy:
   `zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p`
   Detect HDR first with ffprobe, then compare sticker accuracy with the old and new conversion. Keep whichever is better. If the input is HLG, the first zscale may need explicit input transfer and primaries settings.

**Done when:** the settled-frame error rate and the misread rate during fast turning are both lower than baseline. Report each sub-change separately, so we know which ones helped.

---

## Step 4. Speed (limit #8)

- Run full detection only on settled frames, plus a few frames on each side of every motion peak.
- Try downscaling for detection, then reading colours at full resolution.
- Try exporting the model to ONNX or FP16 if the runtime supports it.

**Done when:** runtime per video is reported before and after, with accuracy unchanged on step 1 metrics. Target: half the current 10–25 minutes.

---

## Step 5. Whole-solve decoder (limits #2, #3, #6, #7; removes the typed solution)

**Why:** one wrong reading should cost a hypothesis a little score. A wrong move makes every later frame disagree, so the search drops it. Decoding the whole solve, pinned at the start state and at solved, is how a similar open project (Cubed Core) recovered a 77-move solve from video alone.

**How:**
- **Hidden state:** cube state plus whole-cube orientation (24 options).
- **Transitions** between settled windows:
  - all 18 face turns (HTM);
  - M/E/S slices, wide moves and x/y/z rotations (configurable on/off);
  - "no move".
- **Observation score:** the log-probability of the step 3 sticker probabilities given the predicted stickers, over the visible positions only. "Unknown" stickers score 0.
- **Move prior:** an n-gram (start with a bigram or trigram) over moves.
  - Start with hand-set rules: penalise cancelling pairs such as R R', and favour common triggers such as R U R' U'.
  - Optionally learn it from public reconstructions. The speedsolving.com database has 3,009 solves. Store any extracted data under `backend/research`.
- **Timing prior:** motion peaks mean "a turn probably happened between t1 and t2". Never use them to count turns.
- **Search:**
  1. Run a beam search forward from the start state. Make the beam width configurable; start around 1,000.
  2. Run the same search backward from solved, allowing any final orientation.
  3. Join the two halves where they meet.
  4. Output the best full path that replays the start state to solved.
- **Unobservable gaps:** if a stretch has no usable readings, bridge it only when it is short. Make the maximum length configurable and test values around 4–8 moves. Mark longer stretches as unobservable in the output instead of inventing moves.
  - Background: Sample 5's 21-turn gap cannot be recovered by any software, because far more 21-move sequences exist than cube states.
- **Typed solution:** remove it as a required input and keep it only for evaluation.

**Done when:**
- The decoder runs without typed moves on all 6 samples.
- Report per sample:
  - whether the output replays to solved;
  - move-level agreement with the typed moves (edit distance after normalising half-turns and cancellations);
  - where it diverges;
  - runtime.
- Target: correct replay-to-solved on at least 4 of 6 samples. Sample 5 is expected to fail on its gap.

---

## Step 6. Start state without typing a scramble

1. **App-generated scramble:** the upload page shows a random-state scramble before recording and stores it with the upload. The user no longer types anything.
2. **Inspection scan (optional):** if the video shows all 6 faces during inspection, read the start state with the existing camera-scan logic. Validate that the state is legal (piece counts, parity, twist and flip) before using it.

The decoder needs a start **state**, not scramble text, so either source works.

**Done when:** a full run goes from upload to reconstruction with no typed input, on at least one new test video. I will film it.

---

## Step 7. Algorithm advice from the cube state (limits #12, #13)

**How:**
- **Segment the solve:** use the decoded state after each move to mark the end of the cross, each F2L pair, OLL and PLL.
- **F2L (intuitive, so do not match against a list):**
  1. For each pair, take the state at the start of that pair.
  2. Run IDA* for the shortest sequence that solves that pair while keeping the cross and already-solved pairs intact.
  3. Allow `<R,U,L,F,B,D>` moves plus y rotations, and cap the depth at about 12.
  4. Report your moves against the optimal moves, and the savings.
  5. Also check whether another free pair could have been solved more cheaply first.
- **OLL/PLL:**
  1. Identify the case (57 OLL, 21 PLL) from the last-layer state, including AUF.
  2. Suggest the case's best-known algorithms from the alg list, even if the user's own algorithm isn't in the list.
  3. Flag 2-look usage and AUFs that could be saved.
- **Benchmarks to show:** F2L about 28 moves total, OLL about 9.7 moves, PLL about 12.5 moves (STM averages).

**Done when:** advice is generated for all 6 samples, and the F2L optimal search returns in under 2 s per pair. Spot-check 5 pairs by hand.

---

## Step 8 (later; plan first, ask before starting). Learned temporal model

- **Model:** MS-TCN style 1D temporal convolutions over per-frame features (sticker probabilities, motion, hand keypoints). Train with CTC loss using the typed move lists, which need no timestamps.
- **Data:** 6 videos are too few, and the last retraining showed that. Plan synthetic data first: Blender renders of a cube mid-turn with randomized lighting, colours, backgrounds and camera angles (domain randomization), mixed with real frames. Use these for training only.
- **Compute:** a Kaggle notebook (free T4 16 GB, about 30 GPU-hours/week) rather than the 4 GB RTX 2050.
- **First deliverable:** a written plan with data needs, the expected gain and the risks. No training yet.

---

## Rules about outside code

- **Cubed Core** (github.com/ogsortmybricks-crypto/cubed-core) solves the same problem. Read it for design ideas only.
  - **Do not copy its code.** It is AGPL-3.0, which would affect this repo's licence.
  - **Do not download its models or dataset** until I've checked its `docs/LICENSING.md`.
- MediaPipe, OpenCV, ffmpeg and cubing.js have permissive licences and are fine to use. Note any new dependency in the notes.

## References

- Cubed Core: https://github.com/ogsortmybricks-crypto/cubed-core
- HMM / Viterbi: Rabiner (1989), *A tutorial on hidden Markov models*, Proc. IEEE 77(2):257–286
- CTC: Graves et al. (2006), ICML, doi:10.1145/1143844.1143891
- MS-TCN: Abu Farha & Gall (2019), CVPR, arXiv:1903.01945
- Domain randomization: Tobin et al. (2017), arXiv:1703.06907
- MediaPipe Hand Landmarker: https://ai.google.dev/mediapipe/solutions/vision/hand_landmarker
- Reconstruction database: https://www.speedsolving.com/reconstructions/
- CFOP case counts and averages: https://en.wikipedia.org/wiki/CFOP_method, https://www.cuberoot.me/wca/prediction/333/method-cfop

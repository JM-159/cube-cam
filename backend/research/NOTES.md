# Research notes: BRIEF-video-decoding.md

All code in `backend/research/`, all results in `Sample Video/scans/runs/<date>_<time>_<tag>/` (never
overwritten). Nothing here changes the live app, Supabase or the trained model.

Data: samples 3-8 (1080p copies of the iPhone originals in `Sample Video/1080p`), scrambles and typed
moves in `Sample Video/scans/cases.py`, each solve's window in `Sample Video/scans/windows.json`
(typed moves' first to last turn +-0.2 s, the way the user would mark it).

## Step 1 - baseline harness (`harness.py`)

One command: `python research/harness.py --tag <name> [--full]` (fast ~15 min; `--full` adds the
tracker, ~2-3 h). Writes `metrics.json` + `metrics.md`. Options used by later steps: `--assemble`
(face builder), `--colour-pick`, `--videos` (another set of copies), `--model`.

Baseline run: `runs/2026-12-04_0857_baseline` (full, today's app pipeline):

| sample | detected | kept | lost10 | stickers/reading | faces/reading | readings | err settled | err mid-turn | typed fit | moves seen | read s | tracker follows | track s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 10.3 | 4.33 | 33% | 6.86 | 1.26 | 659 | 6.1% | 8.1% | 0.927 | 67/73 | 113 | 30/69 | 2369 |
| 4 | 5.62 | 2.00 | 48% | 5.82 | 1.06 | 374 | 4.0% | 6.3% | 0.961 | 38/84 | 161 | 3/77 | 746 |
| 5 | 4.00 | 0.97 | 49% | 5.40 | 1.10 | 110 | 19.3% | 31.2% | 0.785 | 15/82 | 100 | 0/73 | 244 |
| 6 | 8.14 | 3.10 | 37% | 6.57 | 1.14 | 538 | 18.2% | 18.7% | 0.808 | 56/109 | 139 | 0/101 | 1456 |
| 7 | 11.09 | 5.37 | 24% | 7.11 | 1.35 | 644 | 7.6% | 9.1% | 0.917 | 59/82 | 97 | 16/73 | 1117 |
| 8 | 9.68 | 2.65 | 44% | 6.45 | 1.22 | 387 | 7.9% | 10.5% | 0.911 | 47/79 | 88 | 17/73 | 815 |
| mean | 8.14 | 3.07 | 39% | 6.37 | 1.19 | 452 | 10.5% | 14.0% | 0.885 | | 116 | | 1124 |

Summary of all harness runs (means of 6; same metric definitions):

| run | kept | lost10 | readings | err settled | err mid | read s |
|---|---|---|---|---|---|---|
| baseline (app) | 3.07 | 39% | 452 | 10.5% | 14.0% | 116 |
| + new faces (`faces-merge-split`) | 3.32 | 30% | 492 | 11.0% | 14.9% | 124 |
| + colour pick (`faces+colourpick`) | 3.32 | 30% | 492 | 9.6% | 10.9% | 129 |
| + HDR tone mapping (`tonemap+faces+colourpick`) | 4.07 | 27% | 613 | 7.0% | 9.2% | 80 |
| + speed (`...+speed`) | 4.08 | 27% | 614 | 6.8% | 9.4% | 51 |
| **the app now** (`app-integrated`, app's own upload copies) | **4.13** | **26%** | **613** | **6.7%** | **8.8%** | **42** |
| + motion-aware cube finder (`app+motion-finder-groups`, samples 3-8 only) | 4.14 | 26% | 615 | 6.7% | 8.9% | 45 |

(Offline figures in faceeval.py use the same idea but slightly different frame sets, e.g. 12.2% settled
for the app; compare like with like.)

Offline tools built on cached detections (step 2/3 iterations in seconds instead of 15 min):
- `detcache.py` - the sticker model's raw detections for every frame read (`detections_stickers.pkl`,
  tone-mapped: `detections_stickers_tonemap.pkl`).
- `faceeval.py` - kept stickers, frames lost, error rates for any face builder.

## Step 2 - face building (`faces_h.py`)

Where today's builder (`cubecam/tracking/faces3d.py`) loses stickers (all 53,968 detections, `faces_dbg.py`):

| fate | share |
|---|---|
| kept | 42.5% |
| face dropped: points span > 3 rows | 19.0% |
| partial face dropped: no neighbour to tell which rows | 17.2% |
| groups of 1-2 stickers discarded | 10.2% |
| whole frame dropped: two groups named the same face | 7.7% |
| other | 3.4% |

Tried (offline, mean of 6 samples; kept = stickers per frame read):

| variant | kept | lost10 | err settled | err mid |
|---|---|---|---|---|
| today's builder | 3.07 | 39% | 12.2% | 14.2% |
| lattice + homography + 3x3 window + small-group anchors | 4.09 | 18% | 17.0% | 19.7% |
| ... without window | 3.36 | 33% | 12.9% | 15.2% |
| ... without homography | 4.10 | 18% | 17.0% | 19.7% |
| ... without small anchors | 3.84 | 22% | 16.5% | 18.9% |
| **merge same-named groups + split wide groups by direction (kept)** | **3.32** | **30%** | **12.3%** | **14.4%** |

Failed: picking the densest 3x3 window (spans > 3 rows are usually two faces grouped together, not
stray points) and anchoring partial faces with 1-2 sticker groups - both add wrong stickers. The
homography gains nothing on these videos. Remaining loss is mostly partial faces with no neighbour:
genuinely ambiguous (which rows does a lone partial face show?). Brief targets (8 stickers per reading,
90% of frames read) are not reached by geometry alone.

Real pipeline: `runs/2026-12-04_0925_faces-merge-split` - kept 3.32, lost10 30%, readings 492/solve.

## Step 3 - readings

Motion on the cube (`cubemotion.py`, `cube_motion.pkl`): whole-frame motion never rises above the app's
"still" threshold on these sharp, wide videos (max 1.32 vs 1.39 during sample 3's solve), so **every frame
counts as still and mid-turn frames are read**. On a crop around the cube the signal is clear (median
8-13 during solves, peaks 35-65).

Settled gating + voting (`gateeval.py`): little gain - error 13.6% (all) -> 12.5% (stillest 20% only);
voting within still stretches makes it worse (stretches span turns). Errors are not mostly motion.

What the wrong stickers are (offline, new faces): 56% involve white (blue<->white 18%, green<->white 14%,
red<->white 9%, yellow<->white 8%, orange<->white 7%); red/orange only 7%. Concentrated in samples 5-6
(stickerless cube): there "white" readings have blue's hue - colour calibration failure.

**Colour pick** (`colourpick.py`): per video, use the colour references (calibrated from the scramble,
or plain prototypes + k-means) under which the inspection best fits the known scrambled cube. No typed
moves needed. Error settled 12.3% -> 9.7%, mid 14.4% -> 11.0%.

**HDR tone mapping** (zscale/tonemap filters, available in the bundled ffmpeg): iPhone video is 10-bit
HLG. Command (HLG input needs explicit transfer/primaries):
`zscale=tin=arib-std-b67:pin=bt2020:min=bt2020nc:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p,scale=1920:-2`
Copies in `Sample Video/1080p_tonemap`. With new faces + colour pick: kept 3.32 -> 4.07, readings
491 -> 613, error settled 9.7% -> 8.1% (sample 6: 16.2% -> 6.2%), mid 11.0% -> 11.2%.

Net vs today: +33% stickers kept, +36% readings, settled error 12.2% -> 8.1%, mid-turn 14.2% -> 11.2%.

Not done: probabilities per sticker (the decoder uses 0/1 costs per sticker, capped per view, which
behaves like a clipped likelihood); MediaPipe hands (optional; colour turned out to matter more).

Real pipeline, tone-mapped copies + new faces + colour pick (`runs/2026-12-04_0947_tonemap+faces+colourpick`):
kept 4.07, lost10 27%, readings 613/solve, error settled 7.0%, mid-turn 9.2%, typed-moves fit 92%,
moves seen e.g. sample 5 37/82 (was 18), sample 6 67/109 (was 56).

## Step 4 - speed (`fastdetect.py`, `fastscan.py`, harness `--speed`)

Per frame (sample 7, machine busy): decoding 36 ms, sticker model 34 ms, faces + colours 11 ms.
- `fastdetect.py`: detect._run refined each detected sticker with a loop of tiny GPU operations; doing
  it once on the CPU gives identical positions (0.000 px difference) at 17.7 ms instead of 34.6 ms.
  FP16 was slower (38 ms) and changed detections - not used.
- `fastscan.py`: with marks, decode only the marked solve (+1.5 s before, +0.5 s after) in both passes
  by seeking, instead of the whole file twice.
Result (`runs/2026-12-04_0955_tonemap+faces+colourpick+speed` vs the same config without):
read time 80 s -> 50.6 s per video (today's pipeline ~129 s): -60%. Accuracy unchanged within
seek jitter (error settled 6.8% vs 7.0%, mid 9.4% vs 9.2%, readings 614 vs 613).
The decoder (step 5) replaces the old tracker's 10-25+ minutes with ~2-5 minutes per video.

## Step 7 - advice (`f2lopt.py`, `advice.py`)

IDA* per pair (keeps cross + solved pairs), pruning by (pair corner, pair edge, one cross edge) tables
+ the app's cross table: every pair < 0.2 s. Hand-friendly variant: shortest using R,U (then L, F) in
any y hold, at most 2 turns longer. Every answer checked by replaying it. Report:
`runs/2026-12-04_0902_advice/advice.md`. Spot checks: sample 8 pair 3 `U R U R'`, sample 5 pair 2
`L' U L` (= `y2 R' U R`), sample 3 pair 2 `R' U R` (= `U' U R' U R`) all match the user's own optimal
moves. Findings: 2-look OLL in 5/6 solves; F2L averages 35 turns (optimal pair-by-pair 23, typical
CFOP ~28).

## Step 8 - plan only: `STEP8_PLAN.md`

## Step 5 - whole-solve decoder (`decoder.py`)

Design (as the brief): state = cube in its own frame + hold (24). Between readings: 0..3 face turns
(HTM; slices/wides = two face turns + hold change), 0 if the cube itself didn't move (cube-crop
motion below the solve's 35th percentile) or outside the marked solve, else capped by time
(~0.15 s per turn). Observation: 0/1 per visible sticker (red/orange 0.5), capped at 3 per reading,
single-frame readings x0.6. Hold: centre colours + the model's orientation continuity. Move prior:
1 per turn, +1.5 for undoing the previous turn. Beam forward from the start state and backward from
solved; joined where they share a state (or through up to 2+2 extra turns, 3+3 at the 6 closest
readings). If they never meet: forward half + "?" + backward half (no invented moves).
Typed moves are used only for scoring (own-frame turns, half turns/cancellations normalised, edit
distance).

Results, best readings (tone-mapped + new faces + colour pick), beam 300
(`runs/2026-12-04_0957_decoder_beam300/results.txt`):

| sample | replays to solved | agreement with typed | wrong from turn | halves' closest | time |
|---|---|---|---|---|---|
| 3 | **yes** | **100%** (59/59 turns, edit distance 0) | - | joined | 177 s |
| 4 | no | 12% | 5 | 23 stickers apart | 320 s |
| 5 | no | 14% | 0 | 25 | 162 s |
| 6 | no | 37% | 7 | 21 | 252 s |
| 7 | no | 37% | 16 | 19 | 178 s |
| 8 | no | 54% | 28 | 17 | 155 s |

Beam 1000 (samples 7, 8): no better (8: 51%, 7: 20%) - width is not the limit; scoring is.
Target (4/6 replay to solved) not reached: 1/6.

Settings sweep (`decsweep.py`, beam 300, samples 8 / 7, one setting changed at a time; log
`research/run_decsweep.log`). Defaults give 54% / 37%. None joins the halves, none beats the defaults:

| change | sample 8 agreement (wrong from turn) | sample 7 agreement (wrong from turn) |
|---|---|---|
| defaults | 54% (28) | 37% (16) |
| VIEW_CAP 2 | 43% (24) | 27% (16) |
| VIEW_CAP 5 | 77%* (28) | 27% (9) |
| MOVE_COST 0.6 | 45% (6) | 25% (2) |
| MOVE_COST 1.6 | 19% (2) | 33% (15) |
| HOLDS 6 | 26% (1) | 28% (9) |
| SINGLE_FRAME 0.3 | 39% (6) | 28% (10) |
| SINGLE_FRAME 1.0 | 33% (4) | 28% (7) |
| PER_PARENT 16 | 51% (29) | 33% (16) |

*VIEW_CAP 5 on sample 8 has a lower edit distance (15) only because it outputs more turns; it is still
wrong from turn 28 and doesn't join. Soft costs (`SOFT=True`, `_soft_views`, probability-like costs per
sticker) were worse everywhere and broke sample 3 (`runs/2026-12-04_1112_decoder_beam300`); SOFT stays off.

Why it fails: on sample 8 the forward half is exactly right for 28 turns, the backward half (from
solved) only for ~9. Through the last layer the cube is held so that the top is rarely seen clearly,
readings are sparse, and many different last-layer states fit them about equally - so the backward
beam keeps the wrong ones and the halves never meet. More search or retuned costs don't fix missing
information. What would: better top-face views (step 6 filming: camera a bit higher), the last-layer
algorithm library as a move prior (OLL/PLL are known sequences - the decoder could propose whole
algorithms instead of single turns), or a learned turn detector (step 8).

Earlier decoder versions: forward-only (beam 100, plain readings) reached 68% on sample 3 without
joining; whole-frame motion gating allowed no turns at all (bug: every frame "still").


## Moved into the app (2026-12-04 evening, with the user's OK)

| research | app | how it was checked |
|---|---|---|
| `fastdetect.py` | `cubecam/tracking/detect.py` `_run` | same stickers as before (60 frames, largest difference 0.0001 px) |
| `faces_h.py` (merge + split, grid fit) | `cubecam/tracking/faces_grid.py`, used by `detect.read_faces` | same faces as `faces_h` on all 1,934 test frames; then one fix (below) |
| `colourpick.py` | `tracker.colour_costs_picked`, used by `align.py`, `joint.py`, `jobs.timed_result` | unit test |
| HDR tone mapping | `jobs._make_preview` (`_hdr_transfer`, `_video_filter`): HLG/PQ uploads are tone-mapped in the copy that is read and played | unit test + real samples (below) |
| `fastscan.py` | `video.scan_video`: with the solve marked, both passes seek to it | unit test: same frames read |
| `f2lopt.py` | `cubecam/solvers/cfop/f2l_optimal.py`; `coach._pair_alt` adds the hand-friendly solution as a candidate and reports `fewest` | unit test + samples 3-8 |

Not moved: the decoder (1/6 solves), probabilities, gating/voting (no gain). The guessed-moves path still uses
the old tracker (`tracker.track`) with plain colour references.

Fix found while moving `faces_h`: a partial face's visible rows were placed using the neighbouring face
measured through this face's homography. The neighbour lies in another plane, so it came out a row too far
and a face showing rows 2-3 was read as rows 1-2 (caught by the rendered-video end-to-end test). Now
measured in straight sticker steps as in `faces3d`. Real samples: kept 3.32 either way, error settled
12.3% -> 12.4% (`faceeval.py`).

Alignment: `align.py` estimated camera noise from the lowest 20% of motion; with only the marked part
decoded, frames outside it are 0, so it now uses the frames that were read.

Whole app, measured (`runs/2026-12-04_1353_app-integrated`): the six iPhone originals were put through the
app's own upload step (`appcopies.py` -> `Sample Video/1080p_app`, all six detected as HLG and tone-mapped),
then read by the app's `scan_video` with the marked windows. Against the baseline: stickers kept per frame
3.07 -> 4.13 (+35%), frames losing 10+ stickers 39% -> 26%, readings per solve 452 -> 613, misread stickers
when settled 10.5% -> 6.7% and mid-turn 14.0% -> 8.8%, typed-moves fit 0.885 -> 0.921, reading time
116 s -> 42 s per video. Matches the best research run (4.08 / 27% / 6.8% / 9.4% / 51 s).

## Sample 9 (IMG_6176, added 2026-12-04)

21 s, 4K 60 fps HLG; 65 moves typed (2-look OLL that skipped PLL, white cross). Filmed differently from
samples 3-8: camera close and low, cube large on the right, mostly one face + top visible, fingers over
much of it, and a colourful box in the top-right corner of the frame.

Through the app (`newsample.py`, `runs/2026-12-04_1410_sample9`): upload copy 235 s (4K HEVC HDR -> 1080p
tone-mapped; the slowest step), whole-video read 74 s, marked read 64 s (the solve fills the video).
Typed moves timed and replayed to solved, read right 0.877, last layer `verified` (typed fit 0.873 vs
best other 0.855). Only 216 readings (4.96 stickers each) and 21/65 turns confirmed by a reading.

Why: the cube finder (`detect._locate`) takes the colourful box in the top-right corner for the cube and
the search area stays there (frame 1050: 18 "stickers" on the box). With that corner blanked for
detection only: readings 216 -> 297, stickers per reading 4.96 -> 6.87, read right 0.877 -> 0.921,
turns confirmed 21 -> 28 (`scan_masked.pkl`). Remaining loss: fingers covering the faces, close-up angle.
Fix options: a motion-aware cube finder (the box never moves, the cube always does) or the "tap the cube"
mark on the upload page - the dot test showed no gain on samples 3-8 because the finder never failed there.

Coach on this solve: score 4.8 (efficiency 8.5, speed 4.6 at 3.2 TPS, flow 0.2: 49% of the time paused,
12 stops, 10 s); 10 rotations; cross 10 vs 7; pair 1 13 vs 7; OLL 52 done in two looks.
Found here: pair suggestions were rewritten for the hold at the step start, so after the user's mid-cross
`x` a hand-friendly R/U solution was shown as `B2 R' B' R L' B' L`. Now the rotation is written first
(`x' U2 R' U' R L' U' L`); samples 3-8 unchanged (they hold the cross on D).
Decoder (video alone, beam 300, app readings; `runs/2026-12-04_1431_decoder_beam300`): fails - 10 turns
output against 59 typed, 8.5% agreement, wrong from the first turn, halves 25 stickers apart. Expected with
readings this sparse; worth re-trying once the cube finder ignores the box.

### Cube finder that ignores things that never move (`detect.py`, `video.motion_map`)

While reading, `scan_video` adds up how much each pixel of the 160-wide grey picture changes over the
part read; blurred and scaled 0-1, that is the motion map (None if nothing moves or everything does).
The finder uses it three ways: a search area whose centre has motion < `STILL_AREA` (0.3) is dropped and
the cube looked for again; whole-frame search groups are weighted by motion; and a group of detections
(close together) whose average motion is < `STILL_GROUP` (0.4) is thrown away - judged per group, so
stickers at the cube's edge stay with their cube. Without a map nothing changes.

Tried first: dropping single detections below 0.3 - sample 9 good (319 readings) but samples 6-7 lost
~5% of their stickers (cube edges have weaker motion). Per-group cut-off sweep (`stillsweep.py`):
0.3 too weak for the box (its groups: 0.21 median, 0.31 at the 90th percentile; cube groups 0.78, 0.56
at the 10th), 0.4 best, 0.5 starts losing sample 6.

Measured (`runs/..._app+motion-finder-groups`, `runs/..._app-old-finder-s9`):

| sample 9 | old finder | new finder |
|---|---|---|
| stickers kept per frame | 1.60 | 3.23 |
| frames losing 10+ | 65% | 37% |
| readings | 193 | 271 |
| error settled / mid-turn | 12.0% / 16.9% | 7.7% / 4.7% |
| typed-moves fit | 0.877 | 0.940 |
| moves seen | 26/76 | 33/76 |

Samples 3-8: unchanged or slightly better (kept 4.13 -> 4.14, readings 613 -> 615, error 6.7% / 8.8% -> 6.7% / 8.9%,
sample 6 moves seen 68 -> 72). Test: `test_cube_finder_leaves_a_cube_picture_that_never_moves`
(a still copy of the cube beside the solve: without the map the finder stays on it, with it it leaves).
Decoder on sample 9 with the new finder's readings (`runs/2026-12-04_1509_decoder_beam300`): 8.5% -> 30.5%
agreement (31 turns output), still wrong from turn 1 and not joined - the readings at the very start are
thin (the video begins 0.8 s before the first turn, so there's almost no inspection to read the scrambled
cube from), and the close-up filming still hides most of the cube.

## Step 8, order of work step 4 - synthetic solve clips (`solvesynth.py`, 2026-12-06)

The renderer for the temporal model's training data. No Blender on this machine, so it is drawn with
OpenCV, extending the app's own renderers (`vision/render3d.py` turn motion, `tracking/synth.py`
palettes and backgrounds). **`data/backgrounds` is never used**: it holds frames of real videos;
only drawn backgrounds are used (`synth._BG = []`).

Each clip: a random 22-move scramble, the app's CFOP solution done like a person, filmed by a still camera.
- Solve: quarter turn 0.08-0.25 s per clip, uneven per turn (speed curve exponent 0.7-1.4), halves x1.4-1.8,
  rotations 0.2-0.45 s; pauses before each pair (0.05-1.3 s) and before OLL/PLL (0.2-1.5 s); 5% hesitations;
  8% regrips (the cube wobbles 4-14 deg); some U2 done as U U, the odd U U'. Inspection 0.6-3 s still.
- Look per clip: size (640x360 to 960x540, a third portrait), 30/60 fps, field of view 45-72 deg, cube 18-60%
  of the frame, camera 5-50 deg above and +-35 deg to the side, roll; slow drift and sway of the cube;
  stickered (dark or white body) or stickerless palettes; light direction; white balance, washed-out
  contrast, vignette, noise; motion blur (3 sub-frames over 30-100% of the frame time); H.264 CRF 18-32.
- Hands: capsule palms, forearms (bare or sleeved), thumbs on the front, index and middle fingers on top and
  back, in random skin tones. Fingers and wrist follow the turn they make (R/L/F/M/D, rotations), the
  forearm stays; U/U' are index flicks across the top front edge; the hand goes back in 0.12 s.
- Labels per frame (`.npz`): cube state, which move is turning and how far, every sticker's middle in the
  picture and whether it can be seen (not behind a piece or a hand), cube pose. `.json`: scramble, every
  move with phase and start/end, the clip's start time and start state.
- Default 6 s clips (a random stretch of a solve, start state in the labels); `--seconds 0` = whole solve.

Checks (`runs/2026-12-06_synth-renderer`):
- Every clip replays to solved (36/36 so far). Contact sheets (`synthsheet.py`) show the label dots on the
  visible stickers, none on covered ones.
- The app's reader on 3 whole synthetic solves (`synthread.py`): typed-moves fit 0.948 / 0.885 / 0.752
  (real samples 3-8: 0.921) - about as readable as real video, with a spread, not trivially easy.
- Speed: 3.8 s per 6 s clip with 10 workers -> 5,000 clips in about 5 h, about 3 GB (on D).

Known gaps: blur shows as 3 ghost copies on fast turns (real blur is continuous); hands are capsules, not
rigged hands; no specular shine, cube-on-table shadows or rounded sticker corners; turns have no overshoot or
corner-cutting. Next (step 4 of the plan): generate the 5,000-clip set, extract per-frame features, train
MS-TCN + CTC, compare with real-only training (plan step 3, which needs the 30+ real solves).

### Sample 10 (IMG_6184, added 2026-12-06)
4K HLG, typed solve replays to solved. App (`runs/2026-12-06_1357_sample10`): copy 87 s; marked read 173 s,
530 readings, typed-moves fit 0.834 (samples 3-8: 0.921), 38/73 turns seen. Last layer: OLL 25 found
(verified), PLL guessed as two-look while the typed PLL is a one-look with rotations.

### Hands made bigger (2026-12-06)
Real crops (evalturns.py on sample 3) show fingers about one cubie wide; the first synthetic hands were a third
of that. Finger radius 0.27 -> 0.4-0.45 (cubie = 1), palm 0.85 -> 1.05, hand scale 0.9-1.35, an optional
finger round the front edge (half the hands). The first set1 start was stopped and deleted; set1 is rendered
with the bigger hands.

## Turn model on Kaggle (`research/kaggle/train_turns.py`, `synthpack.py`, `evalturns.py`)
- What goes to Kaggle: only synthetic data - the 128x128 cube-following crop video of each clip and its
  per-frame move class (`synthpack.py`), in a private dataset. No real frames. The model is tested on the
  real samples here (`evalturns.py`), which crops the cube with the app's finder the same way.
- Model: per-frame CNN from scratch (5 conv blocks -> 256 numbers, no downloaded weights) + 2-stage
  MS-TCN (10 dilated layers, 96 channels) -> 55 classes per frame ("no turn" + 18 move bases x 3).
  2.7M parameters. Cross-entropy (no-turn weight 0.3) + MS-TCN smoothing. 96-frame windows, batch 8.
- Scores: frame accuracy, accuracy on turning frames, and move error = edit distance between the moves read
  off the frames (runs of one class, at least 2 frames at 30 fps) and the true moves, per true move.
- Local check: runs end to end on the RTX 2050 (100 steps); `evalturns.py` plumbing checked on sample 3.
- Kaggle (2026-12-06): private dataset `jinmin129/cubecam-synthetic-turns` (crops + labels of set1 only:
  5,000 clips, 674 MB). A 300-step test job ran over an hour = no GPU: the account is not phone-verified (the
  check was rate-limited when the user tried). So the first full run trains locally on the RTX 2050
  (`runs/2026-12-06_turns-train1`, about 1 s/step, 8,000 steps). Move to Kaggle when the account has a GPU.

### First turn model: result (2026-12-06)
Trained locally (`runs/2026-12-06_turns-train1`, 8,000 steps, 76 min). Held-out **synthetic** clips: frame
accuracy 95.4%, turning frames 95.6%, move error 6.0%. **Real samples 3-10** (`evalturns.py`): move error 82-89%
- it does not carry over to real video.
- Test crops had to be fixed first: without the motion map the finder sat on sample 9's box
  (`..._turns-train1`, 86%); with it, the finder's box shrinks onto a few stickers and the crops became
  close-ups (`..._motioncrop` 82%, `..._fixedcrop` 82%); sized from the sticker gap (6 gaps across, like the
  synthetic crops) they finally look like the training crops (`..._gapcrop`, 89%). So the gap is the
  pictures themselves, not the cropping.
- Faces only (ignoring direction): still 51-95% wrong; it outputs too few U turns and too many F/L.
- Reading: drawn capsule hands, flat colours and drawn backgrounds are too far from real hands and plastic.
  Options: (a) the plan's original input - the sticker model's per-frame outputs + motion (already work on
  real video) instead of raw pixels; (b) much more realistic rendering; (c) fine-tune on real solves with
  CTC (needs the 30+ real solves).

## Option (a): turn model on the sticker model's readings (`stickerfeats.py`, `train_feats.py`, 2026-12-08)
- Input per frame: the stickers the app's sticker model finds (with the app's finder and motion map, as the
  app reads): position and face direction, no colour (moves are named by layer as held; colour is where drawn
  and real differ most). Put on a 24x24 grid of +-4 sticker gaps around the cube (channels: score, score x
  face direction x/y/z) + grey change in the cube's box (motion, scaled per clip). Training adds the
  reader's faults: up to 65% stickers missed, empty frames, false stickers, position/direction noise.
  Same MS-TCN as before on a small grid CNN (1.2M parameters). Real samples are read at 30 fps (every 2nd
  frame of 60 fps). Extraction ~5 s per 6 s clip (CPU-bound), training 6,000 steps in 15 min.
- Real readings are sparser: 6-17 stickers per frame vs ~19 on synthetic clips.
- `runs/2026-12-08_feats-train1` (2,527 set1 clips): synthetic move error 22.7%; **real 75.1%**
  (`2026-12-08_1738_feats-train1`; pixel model 89%). A 200-step test model already gave 73.7%.
- `featsdiag.py` (truth timing = typed moves placed by the app's align): the model reads the user's R turns
  as L (R: L 199, U 177, R not in the top 4); a mirrored input doesn't help (74.3%).
- **Cause found: the camera side.** The user films themselves - the camera faces them and sees the cube's
  back face and their fingers (sample 3 even from below, looking up at the ceiling). The synthetic camera
  stood over the solver's shoulder (5-50 deg above, +-35 deg), seeing F and the thumbs. Renaming the
  model's output as seen from behind (y2: R<->L, F<->B, M/S/x/z flip) gives 72.6%
  (`..._feats-train1-behind`) - only a little better, since the model never saw views from below either.
- Renderer changed (`solvesynth.py`): 85% of clips filmed by a camera facing the solver (`FACING`), the
  rest over the shoulder; elevation -30..+45 deg (from below to above); forearms go down towards the body
  (they went away from it). set2: 3,000 clips with the new camera -> `runs/2026-12-08_feats-train2`.
- Result set2 (`runs/2026-12-08_feats-train2`, 3,000 clips, new camera): synthetic move error 45.4% (harder:
  fingers on the near face, fewer stickers seen; set1 22.7%); **real 71.4%** (`2026-12-08_2004_feats-train2`,
  per sample 67-79%; faces only 61.6%). Mirrored input 75.6%: the videos are not mirrored.
- `featsdiag.py` on set2: turn timing is the main failure - 38% of true turning frames found, 70% of still
  frames right; the user's R still comes out as U (227) or L (164) more often than R (71). (The truth timing
  is the app's estimate, +-0.07 s per move, so frame-level numbers are rough.)
- So far: pixels 89% -> sticker readings 75% -> plus camera facing the solver 71%. Still far from usable.
  Next candidates: train longer / bigger (synthetic error 45% says it underfits); retrain the pixel model on
  set2 (its failure may partly have been the camera side too); use the per-frame turn probabilities as a
  prior inside the decoder, where colour readings check them; fine-tune on the user's filmed solves.

### Sample 11 (IMG_6195, added 2026-12-08)
4K HLG 60 fps; 103 moves typed (2-look OLL and PLL), replays to solved. Filmed differently again: camera to
the solver's side and above, at a desk with colourful things nearby (pens, a box). App
(`runs/2026-12-08_2037_sample11`): copy 82 s, marked read 49 s, 530 readings, typed fit 0.807, 44/91 turns
seen; last layer `verified` (typed fit 0.798 vs best other 0.769). Window 4.755-34.775 s added to windows.json.
Turn models on it: sticker-readings model (set2) 69.9% move error (faces only 57.3%; all samples 3-11: 71.2%,
`2026-12-08_2041_feats-train2-with11`); pixel model (set1) 83.5% (`2026-12-08_2041_turns-train1-s11`).

### Kaggle, second try (2026-12-09)
- GPU probe (`jinmin129/cubecam-gpu-probe`, `enable_gpu` + `machine_shape` T4): still `cuda False` - the
  account is not phone-verified yet. The user will verify first.
- Ready for when it is: private dataset `jinmin129/cubecam-synthetic-set2` (set2 only, all synthetic: crops,
  sticker readings `feats/`, labels, and the two training scripts in `code/`; 546 MB). Kernel
  `Sample Video/synth/kaggle_set2` (`jinmin129/cubecam-train-set2`): sticker-readings model bigger (dim 256,
  128 channels) and longer (20,000 steps), then the pixel model on set2 (8,000 steps); it stops at once
  without a GPU. Real samples stay here: the weights come back and are tested with `train_feats.py test` /
  `evalturns.py`.
- After phone verification (2026-12-09): probe version 3 prints `cuda True Tesla T4`. Training kernel
  `jinmin129/cubecam-train-set2` version 1 pushed; it sat in Kaggle's GPU queue for the first ~10 minutes.
  When it ends: `kaggle kernels output` into `runs/<date>_kaggle-set2`, then test both models on samples 3-11.

### Pretrained video network (2026-12-09)
- Kaggle Models searched (cube, Rubik, video/action recognition, hand pose, gesture). Cube entries are
  solvers, scramble guessers and face/flag photo classifiers: none reads turns from video. Video
  networks there: MoViNet A0-A5 (Google, Kinetics-600, TF2/TFLite, Apache 2.0), I3D (Kinetics, TF1),
  Video Swin (Keras/TF), VideoMAE (several uploads), MediaPipe hand detector / landmarks.
- Chosen first: VideoMAE-small fine-tuned on Something-Something v2 (`itsraininnnn/videomae-small-
  finetuned-ssv2`, a copy of the authors' Hugging Face weights). SSv2 is hand-object motion with a
  direction, the nearest public task to cube turns; it is PyTorch like the rest. Licence: Kaggle lists
  Apache 2.0, but the authors (MCG-NJU) release these weights as CC BY-NC 4.0 (non-commercial) - fine for
  research; for a paid app the backbone would have to change (MoViNet, Apache 2.0, is the fallback).
- `research/train_videomae.py`: 16-frame windows of the set2 crops at 224x224, a class per 2 frames
  (tubelet), whole clips read in windows every 8 frames with averaged probabilities; backbone lr 1e-4,
  new head 10x, 8,000 steps, batch 8; validation scored the same way as `train_turns.py` (move error).
  Smoke-tested locally with a tiny random network. Kernel `jinmin129/cubecam-videomae-set2`
  (`Sample Video/synth/kaggle_videomae`), pushed 2026-12-09 while the set2 run was still queued.
- The set2 run (`jinmin129/cubecam-train-set2`) was deleted from Kaggle while still queued (never ran),
  so VideoMAE goes first. Push it again from `Sample Video/synth/kaggle_set2` afterwards.
- Queue (2026-12-10 02:00): VideoMAE still `QUEUED` after 2 h 10 min. A CPU-only probe starts at once;
  a bare GPU probe also queues, so it is Kaggle's T4 capacity, not our data. The CLI reports the account
  limit: "Maximum batch GPU session count of 2" (queued runs count). `NvidiaTeslaP100` is retired: T4 is
  the only GPU type left for batch runs.
- It ran (2026-12-10, ~83 min on a T4, 2.7 GB GPU memory, batch 8): synthetic validation move error 43%
  at step 1,000 -> 17% at 4,000 -> 8.4% at 7,000-8,000 (best of any model on synthetic clips). Weights and
  log: `runs/2026-12-10_kaggle-videomae`.
- Real samples 3-11 (`evalturns.py`, now loads VideoMAE checkpoints; `runs/2026-12-10_0813_turns-videomae`):
  move error 169% - it outputs about twice as many moves as were typed (sample 11: 298 for 103). 41% of
  its output is whole-cube rotations (x2, y, z2...) that did not happen: on real video it reads the cube
  moving in the crop as a rotation. Without rotations on both sides it is still 101%. So the pretrained
  network learned the synthetic clips, not the turn: the synthetic-to-real gap is the problem, not the
  network size. Compare: sticker-readings model 71%, pixel model 83.5-89%.

### Real solves on Kaggle (2026-12-10)
- The user agreed to upload real cube crops to a private Kaggle dataset (first real-derived data there).
  `research/realpack.py`: the 128x128 cube-following crop (as `evalturns.crops`) + per-frame labels from
  the app's alignment of the typed moves (+-0.07 s a move, 0.07-0.2 s either side unlabelled), plus the
  typed moves. Samples 9-11 had no cached full readings: read now over the marked solve (cached in
  `Sample Video/synth/real_crops/scan_<n>.pkl`). All nine in `Sample Video/synth/real_crops` (+ sheets).
- Checked by eye before upload: some crops also show things in the background. So only the training samples 3, 4, 5, 6, 8, 9, 10 went up
  (`jinmin129/cubecam-real-crops`, private, 16 MB, + `code/train_videomae.py`); 7 and 11 stay here and are
  the test, run here with `evalturns.py`.
- `train_videomae.py` new options: `--init` (start from a videomae_turns.pt), `--real` (+ `--real_share`,
  `--holdout`); with real data it keeps the last weights, not the best on held-out solves.
  Kernel `jinmin129/cubecam-videomae-real` (`Sample Video/synth/kaggle_videomae_real`): from the set2
  weights, 3,000 steps, lr 5e-5, half the windows real. Started at once (no queue this time).
- This PC has a GPU: NVIDIA GeForce RTX 2050, 4 GB, that torch uses (2 fine-tuning steps in 5 s). The
  VideoMAE run needed 2.7 GB on Kaggle, so it also fits here - real data then need not leave the PC.
- New samples (2026-12-10): 12 = IMG_6213 (30 fps, window 3.86-20.06 s, 80 typed moves) and 13 = IMG_6210
  (224 s video, solve 3.95-16.72 s, 63 moves); typed moves solve both scrambles; through `newsample.py` +
  `addsample.py` (runs `2026-12-10_1000_sample12`, `..._1002_sample13`), crops in `real_crops`. Local only.
- Result (`runs/2026-12-10_kaggle-videomae-real`, 30 min on Kaggle; synthetic validation still 8.9%).
  Tested here on solves it never saw (`runs/2026-12-10_1016_turns-videomae-real`; before =
  `..._1020_turns-videomae-synth`):

  | sample | before (synthetic only) | after real fine-tuning |
  |---|---|---|
  | 7  | 143.9% | 70.7% |
  | 11 | 234.0% | 176.7% |
  | 12 | 85.0%  | 71.3% |
  | 13 | 154.0% | 71.4% |
  | all four | 159.8% | 104.3% (71.1% without 11) |

  The made-up rotations are gone (7/11/12/13: 7, 22, 7, 7 rotations output vs 9, 12, 10, 11 typed).
  Sample 11 still outputs 2.4x too many R/U turns (252 for 103): a slower solve with long pauses, where
  hand movement reads as turns. On 7, 12, 13 it now equals the sticker-readings model (71%) from 7
  training solves; more real solves are the lever.
- The user then asked for everything on Kaggle (2026-12-10, after being told what the
  crops show): `jinmin129/cubecam-real-crops` version 2 holds all eleven real solves 3-13. Kernel
  `cubecam-videomae-real` version 2 runs twice from the set2 weights: `heldout/` without 7 and 13 (scored
  on them on Kaggle), then `final/` on all eleven (the model to use). Version 1's outputs were downloaded
  before (`runs/2026-12-10_kaggle-videomae-real`).
- Result (`runs/2026-12-10_kaggle-videomae-all`, ~70 min for both). Held-out run (9 real training solves:
  3,4,5,6,8,9,10,11,12), scored on Kaggle, move error on 7 / 13 / both:
  step 500 96/81/90%, 1000 94/65/81%, 1500 85/67/77%, 2000 92/59/77%, 2500 77/52/66%, 3000 82/62/73%.
  With 7 training solves it was 71/71/71%. So four more solves did not clearly help: 13 better, 7 worse,
  and the score moves 5-10 points between checkpoints. Sample 7 still outputs too many turns (127 for 82).
  Synthetic validation stays ~8.5-9%. `final/` (all eleven solves) has no fair test left - it is the one
  to use. Reading turns frame by frame alone looks stuck near 70%: the next lever is to give the app's
  decoder (cube state must stay consistent) these turn probabilities, not more of the same training.

### Decoder + VideoMAE turn guesses (`maeprobs.py`, `decoder_mae.py`, 2026-12-10)
- `maeprobs.py` saves VideoMAE's per-frame probabilities for samples 3-13 from three weights
  (`runs/2026-12-10_maeprobs/{seven,heldout,final}`). Each sample is scored only with a model that never
  saw it: `heldout` (trained without 7, 13) for 7 and 13, `seven` (trained on 3,4,5,6,8,9,10) for 11, 12.
- `decoder_mae.py` (subclass of `decoder.Decoder`): VideoMAE's turns (runs of one class >= 2 frames, at the
  run's middle) -> face turns (M -> R L', Rw -> L, rotations none) -> the stretch between two readings
  that holds them (from one reading's start to the next one's; each guess in exactly one stretch). A
  hypothesis turn on the same face and direction as a guess costs BONUS less, same face only BONUS/2 less;
  a stretch may hold as many turns as VideoMAE saw there (up to MAX_STEP). Beam 300, otherwise as decoder.py.
- Solver's frame -> camera's held frame, from sample 3 (`calibrate`): `y2`, not mirrored (edit distance 28;
  mirrored 35, none 40) - the camera faces the solver, as found for the sticker-readings model.
- Note: the plain decoder on sample 3 now gives 73% agreement (was 100% on 2026-12-04's readings).

| sample (error = edit distance / typed face turns) | plain decoder | + guesses, bonus 0.6 | + guesses, bonus 1.0 |
|---|---|---|---|
| 7 (heldout model) | 66.7% (wrong from turn 7) | 66.7% (7) | 66.7% (7) |
| 13 (heldout model) | 60.0% (16) | 36.0% (32) | **14.0% (42 of 50 right)** |
| 12 (seven model) | 75.8% (13) | 69.7% (13) | 62.1% (12) |
| 11 (seven model) | 72.6% (8) | 71.2% (8) | 82.2% (2) |
| all four | 69.3% | 62.9% | **59.8%** |

  Runs: `2026-12-10_1336_decoder-mae-plain`, `..._1340_...-heldout-b0.6`, `..._1346_...-seven-b0.6`,
  `..._1353_...-heldout-b1.0`, `..._1400_...-seven-b1.0`.
- Best combination so far. Still none joins its halves or replays to solved. Sample 13 is ~7 turns from
  the full answer. Sample 7 goes wrong at turn 7 whatever the bonus: early readings mislead the search.
  Sample 11 gets worse with the stronger bonus: VideoMAE guesses 243 turns there for 73 typed (the slow
  solve with long pauses), so a strong prior pulls in false turns.
- The bonus was chosen after seeing these four solves (two values tried): a new filmed solve is the fair test.
- Next candidates: scale the bonus by VideoMAE's confidence (its probability, not just the top class) so
  sample 11's weak guesses count less; use the guesses in the backward half's last layer, where the
  halves fail to meet; propose whole OLL/PLL algorithms where VideoMAE's guesses match one.

## Hand tracking (PROMPT-hand-tracking.md)

### Stage A1: MediaPipe on the eleven solves (2026-12-10, local, 0 GPU hours) - below the 60% bar
Code: `handtimes.py` (turn times), `handtrack.py` (MediaPipe), `handstats.py` (numbers), `handlag.py`
(timing check), `handoverlay.py` (pictures). MediaPipe 1.3.0 in its own environment `backend/.venv-hands`
(it would replace the app's OpenCV). Results: `Sample Video/scans/hands/2026-12-10/`: `full/` (keypoints),
`stats_full.*`, `overlays_full/`. Every frame of the marked solves (+-0.3 s), not of the whole videos.

Frames with **both** hands found (MediaPipe VIDEO mode, confidence 0.5, whole picture). Settled / mid-turn
by the cube crop's motion (above the solve's 35th percentile = mid-turn, decoder.CUBE_MOVE_PCT):

| sample | L hand* | R hand* | both, settled | both, mid-turn | longest without both |
|---|---|---|---|---|---|
| 3 | 26% | 79% | 30% | 22% | 7.2 s (431 frames) |
| 4 | 82% | 93% | 76% | **85%** | 2.0 s (120) |
| 5 | 95% | 100% | 94% | **96%** | 0.7 s (43) |
| 6 | 81% | 96% | 77% | **78%** | 1.8 s (105) |
| 7 | 23% | 96% | 19% | 23% | 7.7 s (462) |
| 8 | 44% | 69% | 23% | 39% | 5.0 s (299) |
| 9 | 40% | 44% | 1% | 1% | 13.6 s (815) |
| 10 | 96% | 92% | 90% | **87%** | 1.0 s (57) |
| 11 | 8% | 98% | 7% | 7% | 11.8 s (709) |
| 12 | 36% | 98% | 33% | 37% | 2.2 s (67) |
| 13 | 78% | 99% | 70% | **80%** | 0.8 s (45) |
| all | 55% | 88% | 47% | **50%** | |

*MediaPipe's own left/right label, which swaps within a solve (seen on 9 and 13): don't rely on it.
Mid-turn by turn time instead (within 0.12 s of a typed turn): both 48%, settled 51%. At least one hand: 94%.
- **Not blur**: hands are found as often mid-turn as settled (50% vs 47%). So 120 fps should not be expected to
  fix this. Failing samples: 9 has a hand out of the picture, 11 has one behind the cube; on 3, 7, 8, 12 a
  hand in plain view is missed. No single cause found (what is behind the hands doesn't explain it: 5 and 6 pass, 7 and 8 fail).
- Found hands mostly sit right on the overlays; worse where the wrist is out of the picture (6, 7). Some "both"
  are one hand found twice (sample 3 at 18.9 s), so 50% is if anything too high.
- Variants, both hands mid-turn: 1.5 heights of grey border 17%, every frame on its own at confidence 0.3 21%.
  All worse overall (border helped 12: 60% and 13: 89%). Choosing the best variant per sample after seeing the
  scores would be tuning. `crop_*` runs are not valid: the hands already fill the picture, the crop cut them.

Flicks (peaks of fingertip speed, top 30%) within 150 ms of a turn: 79.8% of 817 turns; the same flicks shifted
at random: 75.2%. 314 of 919 flicks have no turn. At 3-5 turns a second +-150 ms catches most turns by luck,
so the lead over luck (5 points) is what counts. Higher bar (top 15%): 60.2% vs 53.8%. Turns the app actually
saw (441): 75.7% vs 74.4%. The cube crop's motion, which the app already has: 86.5% vs 78.0%.
**The turn times are Cube Cam's own alignment, not ground truth**, partly placed by the picture's motion, which
favours the cube's motion in that comparison; only 494 of 918 moves were seen, the rest are filled in between.
No time offset: hand speed peaks exactly at lag 0 (mean rank 0.62, cube motion 0.67; 0.5 = no link).

Decision rule: below 60%, so not A2 on these videos. "Hands for timing only" is the prompt's fallback, but no
evidence that they add to the cube's motion.

### Stage B1: CubeCheck v0.3.0 as a benchmark (2026-12-10, local, 0 GPU hours)
Code: `cubecheckrun.py` (own wrapper, `.venv-hands`; none of CubeCheck's code read or copied, models in the git-ignored
`external/cubecheck/`), `b1app.py` (the app's reader on the same frames), `b1score.py`, `b1match.py`
(confidence bars), `b1diag.py`, `b1cond.py` + `b1condstats.py` (conditions), `b1overlay.py`, `b1patches.py`.
Results: `Sample Video/scans/cubecheck/2026-12-10/` (`spot50/` 50 PNGs, `failures/` 10 PNGs, `patches/`).

13,707 frames, eleven solves, error against the typed moves on **the app's own alignment** (favours the app):

| | app | CubeCheck, every sticker | CubeCheck, sure stickers only (>= 0.9) |
|---|---|---|---|
| frames read | 50% | 88% | 80% |
| frames with >= 10 detections that give a reading | 67% | 95% | - |
| stickers per reading / per frame | 7.4 / 3.7 | 13.6 / 11.9 | 9.9 / 8.0 |
| error, settled | 8.7% | 16.7% | **6.8%** |
| error, mid-turn | 11.4% | 21.0% | **9.7%** |

Luck (state half a solve away) gives 45-53%. On CubeCheck's own alignment its error is 1 point lower.
Best colour margin for the app too: 4.8% / 7.6% at 2.8 stickers per frame; CubeCheck at 0.95: 3.8% / 5.5% at 5.3.
The 0.9 bar was picked after seeing these solves; choosing each solve's bar from the other ten (their error <=
10%) gives 7.9% / 11.0% at 8.7 / 8.3 stickers per frame, still ahead. So confidence does the work, not the tuning.

Per solve (error settled / mid-turn, app vs CubeCheck >= 0.9): CubeCheck clearly better on 5, 9, 10, 11, 12, 13
(10: 13.4/16.0 -> 2.6/5.2); level on 7 and 8; **worse on 3, 4, 6** (3: 5.3/8.5 -> 12.2/13.8; 4: 5.8/9.0 -> 15.0/17.7;
6: 5.9/7.8 -> 8.3/11.4).

Where it fails:
- **Angle is the main cause**: solves 3-8 hold the cube flat-on to the camera. CubeCheck always fits three visible
  faces, so it squeezes a corner shape onto one face and the grid lands wrong. Corners that don't make a
  cube (miss of a plain three-edge box, quarter with the worst miss) 36% wrong, best quarter 8%. With the 0.9 bar
  27% vs 3%. Error 9-13 overall 10-15%, 3-8 19-30%.
- Hands: 5% (few covered) to 18% (most covered) at the 0.9 bar. Side faces are invented over fingers.
- Blur / half-turned layer: blurriest quarter 19%, sharpest 4% at 0.9. Partly the angle again (a misplaced grid
  lies on skin, which is smooth), so don't read it as blur alone. Half-turned layers get a straight grid.
- Light / colour: on 3-8 white is right 63% of the time, orange read as red 14%. Frame brightness itself: no clear
  effect once the two groups of solves are separated.
- "Covered", 50 frames by eye (1,035 stickers, one person's count): ~313 of 357 marks right (88%); ~33 hand-covered
  stickers given a colour instead (90% of covered ones caught).
Caveats: the wrapper's own choices (edge-on faces dropped, following from frame to frame) may cost or save CubeCheck
some errors; turn times are the app's alignment, not ground truth.

Decision rule: as it comes it does not meet the app's error; with its confidence it beats the app overall, settled and
mid-turn, but not on 3, 4, 6. AGPL: not in the app. B2 targets: flat-on cube (say how many faces are visible, don't
force three), fingers over side faces, half-turned layers and blur, orange vs red, white in warm/dim light; and
keep a trustworthy confidence.

### CubeCheck's readings in the whole-solve decoder (2026-12-10/11, local, 0 GPU hours)
After B1 the user chose **"Use CubeCheck"** over building our own reader (B2). Nothing in the app changed yet.
Code: `cubecheckdecode.py` (variants in its docstring, fixed before any result). Results:
`Sample Video/scans/runs/2026-12-10_cubecheck-decoder/`. Scramble, marked start/end and readings only; no typed moves
used, except that the marked start/end come from the typed moves' alignment (same for every variant). Beam 300.
Error = edit distance / typed face turns; t = first wrong turn; **bold** = every turn right.

| sample | scan (old readings) | app, best of each 0.1 s | CubeCheck >= 0.9, best of each 0.1 s | mix |
|---|---|---|---|---|
| 3 | 27% | **0%** | 83% (t1) | **0%** |
| 4 | 87% | 83% | 75% | 72% |
| 5 | 88% | 82% | 53% (t6) | 74% |
| 6 | 81% | 63% | 66% | 35% (t29) |
| 7 | 67% | 68% | 76% | 72% |
| 8 | 69% | 32% (joined, but wrong) | 42% | 23% |
| 9 | 70% | 61% | **0%** | 71% |
| 10 | 81% | 89% | 42% (t42) | 61% |
| 11 | 73% | 75% | 25% (t54) | 53% |
| 12 | 76% | 41% | **0%** | 41% |
| 13 | 60% | **0%** | **0%** | **0%** |
| all (724 turns) | 71.4% | 56.4% | **43.5%** | 47.1% |

- First full reconstructions since sample 3 in step 5: 3, 9, 12, 13 (four of eleven) between the two readers.
- **Part of the gain isn't CubeCheck**: keeping only the fullest reading of each 0.1 s (with b1app.py's readings) takes the
  app's reader from 71.4% to 56.4%. CubeCheck on top: 43.5%. On 3 and 6 the app's reader is better, as B1 said (flat-on).
- `ccbox` (only corner shapes that make a cube) 84.8%: it drops about 80% of the readings. Useless as a filter; too strict
  for real perspective.
- VideoMAE's guesses don't help now: 7/11/12/13 CubeCheck 28.4% plain, 36.4% with guesses (bonus 1.0; 11: 25% -> 60%).
  Old best on those four (scan + guesses): 59.8%. App, 0.1 s: 50.4% plain, 52.3% with guesses.
- Run both readers, keep the one whose decode joins to solved, else the one that fits the scrambled cube better in the
  inspection: 280/724 = **38.7%**. Thought of after seeing the results, so it needs a new solve to confirm.
- "Joins to solved" is not proof: 8 (app) joined with 32% wrong. One of six joined decodes was wrong.
- Cost: CubeCheck about 240 ms a frame on this CPU when little else runs (about 5 min for a 20 s solve at 60 fps), the decoder 4-11 min with
  three running at once.

### CubeCheck in the app (2026-12-11, with the user's OK)
The user said "Yes, add it" (CubeCheck and the new move reader). In the app now, for a video **without typed moves**:
- `cubecam/tracking/cubecheck.py`: our own wrapper, all frames of the marked solve, stickers it is >= 0.9 sure of; on the
  graphics card through onnxruntime-directml (18-65 s to read a solve). Models in the git-ignored
  `data/models/cubecheck/`; without them the app's own reader works alone.
- `cubecam/vision/decode.py`: decoder.py (no VideoMAE) on the graphics card: 10-30 s instead of 4-11 min. Readings of 0.1 s
  stretches; tried with three starts of the stretches (TRIES) until the two searches meet. **Why**: which frame of a stretch is
  kept can change everything (sample 9: 44, 36 or 0 turns wrong; 10: 5, 45, 5).
- Writes the moves as the person held the cube: cheapest way of holding it turn by turn (hold seen by the camera, few
  rotations, usual turns), with M and wide turns; camera opposite or behind the person, whichever costs less. That picked
  the closer one to the typed notation on 9, 10, 12 and 13 (9 and 10: not y2, unlike what sample 3 gave).
- `jobs.guessed_result`: CubeCheck first; only if it doesn't reach solved, the app's own reader on **every** frame (still
  frames only was worse on most), then: joined, else better fit of the scrambled cube. The old tracker only for front-face
  readings and mirrored videos (it ran for minutes on hand-held ones and never solved them).

`appguess.py` = exactly that, on all eleven (`runs/2026-12-11_app-guess/`): **294/724 = 40.6% wrong**; 9, 12, 13 all right,
10 five turns wrong though it ends solved; 28-87 s when CubeCheck reaches solved, 3-4.5 min when not.
3: 32/59, 4: 54/69, 5: 50/57, 6: 47/79, 7: 42/75, 8: 26/65, 11: 38/73. TRIES, reading every frame and the reader order
were decided after seeing these solves: a new solve is the fair test. Solve 3, all right in the research run with the
app's reader, isn't here (cause not pinned down: the cube's motion is measured differently, and it is as fragile as 9).

### Sample 14 (IMG_6286, added 2026-12-17): first new solve since the app's reader was settled
4K HLG, window 5.67-25.15 s, 80 typed moves (74 turns) that solve the scramble; 2-look OLL + T-perm. `appguess.py` on it
(`runs/2026-12-17_app-guess-sample14/`): **0/72 wrong** (72 = turns after joining same-face neighbours), CubeCheck alone, 55 s.
- TRIES, every frame and the reader order were chosen on 3-13, so this is the first fair test of them. One solve only.
- The window comes from the typed moves' alignment, so also run with 5.2-25.6, 4.9-25.2, 5.8-25.0 and no marks at all:
  0 wrong each time, the same moves (53-71 s).
- The turns are right but not always written as typed: pair 2 `y R U R' y'` came out as `B U B'`, the OLL's `F' r U R' U' r' F R`
  as `x U' L U R' U' L' U Lw`, and the cross's `r U2 x'` as `L F2`. Same turns of the cube, other hold.
- All twelve now: 294/796 = 36.9% wrong (3-13 not run again); 9, 12, 13, 14 all right.
- Timed typed moves (newsample.py): solved, 51 of 74 turns seen, read_right 0.866, last layer "verified" but by a margin
  of 0.005 over the other T-perm. Not uploaded to Kaggle.

## Frame-level decoder (`cubecam/vision/wholesolve.py`, 2026-12-17, local, 0 GPU hours on Kaggle)
Asked: whole solves tracked with more than 85% confidence. No new training was needed: the readings were good enough, the old
decoder threw most of them away (one reading per 0.1 s, CubeCheck's chances cut to yes/no at 0.9).
Now a hidden Markov model over (cube, hold) on every frame: chances summed in 0.05 s steps (one frame counts `temp` 0.15 at 60 fps,
as neighbours repeat the same mistakes), at most one turn or slice a step, 4,000 cubes x all 24 holds, both directions, then
exact forward-backward among the cubes kept. Code: `hmm.py` (saved readings, `truth_path`), `hmmeval.py`, `hmmstress.py`,
`hmmextra.py`, `lost.py`, `dips.py`, `usual.py`, `motionstat.py`. Results: `runs/2026-12-17_hmm/`, `runs/2026-12-17_app-guess-frames/`.

| | turns wrong | solves all right |
|---|---|---|
| old app (3-13 + 14) | 294/796 = 36.9% | 4/12 |
| first run, CubeCheck alone, settings set before any result (temp 0.2) | 11/796 = 1.4% | 11/12 |
| CubeCheck alone, final settings | 11/796 | 11/12 (3 wrong, 80% sure) |
| + the app's own reader (weight 0.5) | **0/796** | **12/12** |
| the same with 0.4 s of every 2.5 s blacked out | **0/796** (CubeCheck alone 6/796) | **12/12** |
| the app itself on the video files (`appguess.py`) | **0/796** | **12/12**, 98-100% sure |

- Fresh videos, never used before: IMG_6285 without marks **0/56 wrong** (97% sure in the app). Its typed solution does not
  solve the scramble: one rotation is off in pair 1-2 (e.g. `... U y' y R' U R U ...`); with that fixed all 56 turns agree.
  The WhatsApp copies (832 x 464) of 6285 and 6286, CubeCheck alone: 0/56 and 0/72. IMG_6078 (sample 7's scramble) and
  IMG_6070 (the old sample 4's) reach solved at 83% and 80% (old measure); nobody typed them, so not checked.
- **Confidence** (`sure`) = the lowest chance, over all steps, that the cube was on the way found (or one turn off it: a nudge and
  back is the same solve). Not proof: CubeCheck alone was 99% sure of 6 wrong turns on blacked-out 3 (the OLL seen from the
  other side). Both readers together were never wrong, so the app always uses both. Thirteen solves are too few to
  say 99% means 99%.
- USUAL (which side is turned) and MOVING (picture motion) are learnt from samples 3-14; the table's scores use USUAL without the
  solve being scored, the app uses all. MOVING is not left-one-out. temp, the app reader's weight and the always-both rule were
  chosen on these solves: the fair tests are 6285, and 14 for the readers.
- Sample 11: the right cube fell out of the 4,000 near 28 s (hands over the cube), so the search found nothing; WIDE (12,000) is
  tried when nothing is found or it is under 85% sure: 0 wrong, 99.9%.
- Wrong scramble (13's video with 12's): nothing found, warning shown.
- Time in the app 1.2-5 min (reading twice is most of it). Written hold can differ from the typed one; the turns are the same.

### Faster uploads (17 Dec 2026)

Before: a 27 s 4K60 HDR iPhone clip took about 70 s until it could be played (all of it the 1080p copy). Now the page plays the
person's own file at once (0.1 s), the copy is made behind it, and an analysis asked for early waits for it. A browser without
HEVC gets a 960-wide copy from the graphics card (5-10 s). Times on the original and the copy agree to 0.01 s.

- Tried for the copy that is read: shrink on the graphics card, then tone-map (`fastcopies.py`): 23 s instead of 70 s, PSNR 39 to
  the old copy. Samples 8-14 in the app: six all right, but **11 got 17/73 wrong at 99.7% sure**. Not used; the copy is byte for byte the old one.
- Why (`beam11.py`): the typed solve costs 1845, the answer found 1987: the search lost the right cube, not the readings. Hands hide about
  ten turns of the PLL at 30.8-31.8 s; forwards it is lost at 30.8, backwards at 31.8, with 30,000 cubes too. Nine variations of
  temp/turn/bin/hold: 0/9 right on the fast copy, 7/9 on the old one (the other two find nothing). So 11 is fragile, and other solves may be.
- `sure` only compares cubes that were kept, so it can't see this. Right answers have at most 10 turns in 0.8 s (24 answers), that wrong
  one 13: over 12 (`BURST`) an answer is now at most 50% sure. Set on one wrong answer; it won't catch every lost search.
- Idea: cross the hidden part with known last-layer algorithms (tried, next section).

### Where hands hide the cube (17-18 Dec 2026, local, 0 GPU hours on Kaggle)

Asked: make the reader better at solves where hands hide the cube. Code: `wholesolve.py` (`hidden`, `known`, `follow`), `endings.py`,
`hmmgap.py` (the comparison), `survive.py`, `llcover.py`, `fresh6288.py`. Results: `runs/2026-12-17_hidden/`.

- **hidden**: 100,000 cubes instead of 4,000, only where the cube is unseen for 0.2 s or more and until it has been seen for 0.5 s again.
- **known**: 1,000 places each for cubes on the way through known last-layer algorithms (library + saved solves, mirrored and from
  every side), and going on with one costs 2.2 less a turn (one of a few choices, not of 18).
- To fit 4 GB / 6 GB RAM: three stickers a byte, hashes of the 27 neighbours without making them, only cubes that a way within
  `slack` of the best goes through. The step gives the same cubes and costs as before.

Samples 3-14, saved readings, both readers, cube blacked out for part of every 4 s; right | nothing found | wrong (over 85% sure):

| | as filmed | 0.8 s | 1.2 s | 11's fast copy |
|---|---|---|---|---|
| old search | 12, 0, 0 | 8, 4, 0 | 4, 7, 1 (1: 35 wrong at 99.98%) | nothing found |
| hidden 40,000 | | 11, 1, 0 | | nothing found |
| hidden 100,000 | | | 7, 5, **0** | right, 99.9% |
| + known, no discount | | 11, 0, 1 (with 40,000) | 7, 1, 4 (0) | 14 wrong, 15% |
| + known | 12, 0, 0 | 11, 0, 1 (with 40,000) | **9**, 1, 2 (0) | right, 91%; **in the app 16 wrong, 89%** |

- The last cell decided it: known algorithms find more but can take one for another. Two endings cost nearly the same there and
  small differences tip it (not the list: the library alone was right too; not looked into further). `hidden` alone was never wrong.
  So the app searches as usual, then wider, and with known algorithms only last, and such an answer is worth at most `LISTED` = 10/12
  (the share of samples whose whole last algorithm is in the library): it always comes with the warning.
- The app's final code on the video files: **0/796 wrong, 12/12, 98-100% sure**; 11's fast copy **0/73, 99.9%** (was 17 wrong at 99.7%).
- Never used before: **IMG_6288, no marks: 0/80 wrong, 99.99% sure**. Its typed moves were corrected from the app's earlier guess, so
  they are not fully independent. Its own saved solve is left out of the known algorithms (`appguess.py` does the same).
- Time: the search on both readings is 1-4 times slower (11: 16 s to about 4 min). Timings of the night of 18 Dec are about 2.5x too
  long: the same search on 12 and 13 took 14 and 12 s the day before, 40 and 30 s that night. In it: 2.5-8 min a solve.
- Still open: solves hidden more than about 1 s at a time (7 at 1.2 s finds nothing; 4 and 11 wrong, with a warning).

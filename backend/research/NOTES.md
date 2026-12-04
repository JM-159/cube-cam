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

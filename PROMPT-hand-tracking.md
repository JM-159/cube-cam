# Prompt: hand movement + cube vision, all training on Kaggle

Read this whole prompt before starting. There are two tracks:
- **Track A**, hand movement: stages A1–A3.
- **Track B**, cube corners and stickers: stages B1–B3.

The tracks are independent. Do Track A first unless I say otherwise. Work one stage at a time and stop at every **STOP** to report to me.

## The idea

Cube Cam should guess each move from my **finger movement**. It then uses the **scramble** to work out the cube's colours after every move, and checks that against the **sticker colours** the camera can see.

- Hands **suggest** moves, for example "probably U, 80%".
- The scramble plus the suggested moves gives the **predicted colours** after each move.
- The visible stickers **confirm or reject** each suggestion.
- **Colours always have the final say.** A move that makes later colours disagree must be dropped, even if the hands suggested it.

**Why:**
- My hands hide stickers exactly while they turn a layer, so colour readings fail at those moments. That's when the hand signal is strongest.
- Hand tracking alone is unreliable. Research shows MediaPipe Hands often loses hands under motion blur and when the hand is hidden behind an object. So hands propose, and colours decide.

---

## Ground rules

### Where things run
- **All model training runs on Kaggle.** Don't train on this laptop's GPU or CPU, not even "just a quick test".
- **These stay local:**
  - running existing models to extract data (for example MediaPipe on my videos);
  - testing on my real samples;
  - the CubeCheck benchmark;
  - the decoder.
  These are not training.

### Kaggle setup
- Use the official `kaggle` CLI with my API token in `~/.kaggle` (already on this computer).
- Push notebooks with `kaggle kernels push` using:
  - `"enable_gpu": "true"`;
  - `"is_private": "true"`;
  - `"enable_internet": "true"` only when a notebook must install packages or download public assets.
- Fetch results with `kaggle kernels output`.
- Keep all Kaggle notebooks and their `kernel-metadata.json` files in `backend/research/kaggle/<stage>/`.

### Check the GPU before anything else
- My Kaggle phone verification may still be pending, and without it Kaggle gives **no GPU**.
- Before the first training stage, push a tiny private notebook that prints `nvidia-smi` and `torch.cuda.is_available()`.
- **If there is no GPU, STOP and tell me.** Don't fall back to CPU training and don't train locally. Local work that isn't training (A1, A3 and B1) can still go ahead.

### GPU budget
- Kaggle gives about 30 GPU-hours a week, in sessions of up to 12 hours.
- Log the hours used per run in `backend/research/kaggle/gpu-log.md`.
- **Stop at 20 hours in any week** and ask me before using more.
- Every training script must save checkpoints at least every 30 minutes and resume from the last one, so a session ending doesn't lose work.

### What can be uploaded to Kaggle
- **Allowed without asking, always as PRIVATE Kaggle datasets:**
  - synthetic renders;
  - extracted numbers from my videos: hand keypoint files, move labels and timings. No images.
- **Ask me first, every time:** any real video, frame, crop or image from my samples. Tell me exactly what would be uploaded, how many files, and the total size.
- **Never upload:** Supabase keys or any other secrets. Kaggle notebooks don't need them.

### Repo, notes and honesty
- **Where things go:** research code in `backend/research/`, results in `Sample Video\scans\<track>\<date>\`. Never overwrite earlier results.
- **No changes without asking:** don't touch the live web app, Supabase or the existing sticker model.
- **Keep notes:** update the project notes after each stage with what you did, the numbers, the GPU hours used and what failed.
- **Report honestly:** if something doesn't work, report the numbers. Don't tune things until they look good.

### Licences
- **CubeCheck** is AGPL-3.0. Run it locally as a benchmark only. Don't copy its code into this repo, and don't put it in the web app.
- **Cubed Core** is AGPL-3.0. Use it for ideas only.
- MediaPipe, OpenCV, PyTorch and Blender are fine to use.

---

# Track A: hand movement

## Stage A1: does hand tracking work on my videos? (local, no training)

Use every sample that has typed moves.

1. **Run MediaPipe Hand Landmarker** (`pip install mediapipe`) on every frame. Save the 21 keypoints per hand, plus left/right and confidence, to a file per sample.
2. **Measure, per sample and overall:**
   - percentage of frames where each hand is detected, and where both are;
   - the same percentages for settled frames and mid-turn frames separately (use the existing motion signal);
   - the longest stretch, in frames and seconds, where a hand is lost.
3. **Check whether flicks line up with turns.** From fingertip speeds, find "flick" events. Then report:
   - what percentage of typed turns have a flick within ±150 ms of the turn time the current pipeline aligned to it;
   - how many flicks have no turn.

   Note that these turn times come from Cube Cam's own alignment, not true ground truth. Say so in the report.
4. **Make a visual check:** draw the hand keypoints over about 10 frames per sample, half settled and half mid-turn, and save them as PNGs so I can see them.

**STOP.** Report the table, the overlay images, and your honest view. Decision rule:
- If both hands are found in **at least 60%** of mid-turn frames, go to A2.
- If not, tell me, and suggest using hands **only for turn timing**, not move identity.

## Stage A2: train a move classifier on hand movement (Kaggle)

1. **Build training examples locally.** For each typed turn, cut the hand keypoints from a short window around it, roughly 200 ms before and 200 ms after. Normalise them to the wrist position and hand size.
2. **Labels:** the move (U, U', R, R', F, F', L, L', D, D', the double turns, and the rotations x, y, z that I use). Merge very rare moves into "other".
3. **Upload** the keypoint windows and labels, numbers only, as a private Kaggle dataset `cube-cam-hand-keypoints`.
4. **Train on Kaggle:** a small 1D CNN or GRU, plus logistic regression as a simple baseline.
5. **Test it fairly:** leave one video out (train on the others, test on the held-out one) and repeat for every video, all inside the Kaggle run.
6. **Download the trained models and results.** Report:
   - top-1 and top-3 accuracy;
   - a confusion matrix;
   - the accuracy of always guessing the most common move, as a baseline;
   - GPU hours used.

**STOP.** Decision rule:
- If top-3 accuracy is **clearly above the baseline**, go to A3.
- If it is near the baseline, hands give timing only. Tell me, and stop Track A there.

## Stage A3: add hands to the whole-solve decoder (local, no training)

If the decoder from the earlier brief (step 5) doesn't exist yet, build its minimum version first:
- **State:** cube state plus whole-cube orientation.
- **Start and end:** start from the scramble, end at solved.
- **Search:** beam search.
- **Colour score:** the colour match uses sticker colour probabilities; "unknown" stickers score 0.

**Combine three scores for each candidate move,** using the classifier trained in A2 and run locally:

```
score = colour_match            (visible stickers vs predicted colours)
      + w_hand × hand_score     (log probability of this move from A2)
      + w_prior × move_prior    (e.g. penalise R R', favour R U R' U')
```

**Rules:**
- Colours must be able to overrule hands. Choose `w_hand` on held-out videos only, and check that a confident colour mismatch always beats a confident hand guess.
- Where no stickers are readable but hands are tracked, let hands plus the move prior carry the decoder through the gap. Mark those moves as "hand-only, unconfirmed".
- Where neither hands nor stickers are usable, mark the stretch as unobservable. Don't invent moves.

**Compare three versions on every sample:**
1. colours only;
2. hands only (decoder with the colour score switched off);
3. colours and hands.

**Report, for each:**
- whether the output replays the scramble to solved;
- move agreement with my typed moves (edit distance after normalising double turns and cancelling moves);
- the turn number where it first goes wrong;
- how much of Sample 5's 21-turn blind stretch was recovered, and how confident those moves are.

**STOP.** Show me the comparison table and your recommendation.

---

# Track B: cube corners and stickers (option C: test first, then train only if needed)

The rule for this track: **train my own model only for something a pretrained model has been shown to fail at on my videos.**

## Stage B1: CubeCheck benchmark (local, no training)

1. **Get the models.** Download CubeCheck's ONNX models (latest tagged release) from `huggingface.co/darshanvss/cubecheck`. Keep them in `backend/research/external/cubecheck/`, git-ignored and not committed (AGPL).
2. **Run on every sample with ONNX Runtime:**
   - the **corner finder and refiner** (7 visible corners);
   - the **3×3 sticker reader**, which labels each sticker as one of six colours or "covered".
3. **Compare against the current face building**, using the step 1 baseline metrics if they exist (otherwise compute them):
   - stickers kept per reading;
   - percentage of frames with 10 or more detections that produce a reading;
   - sticker error rate (against the typed moves);
   - how often "covered" correctly marks stickers under my fingers (spot-check 50 frames by eye and save them as PNGs).
4. **Split every number** into settled frames vs mid-turn frames, because CubeCheck was trained only on renders and warns about motion blur.
5. **Report where it fails** by condition: blur, hand occlusion, lighting, cube angle. Include 10 example PNGs of failures.

**STOP.** Decision rule:
- **If CubeCheck meets or beats the current method on settled AND mid-turn frames:** report it and ask me about the licence before going further. I may still want my own model to avoid AGPL.
- **If it fails on specific conditions:** list them. They become the targets for B2.

## Stage B2: my own corner and sticker model, trained on synthetic renders (Kaggle)

Write this from scratch. **Don't copy CubeCheck's code.** It's fine to follow the same general idea: find the 7 corners, straighten the faces, then read each sticker as one of six colours or "covered".

### 1. Renders
- Make a Blender (headless) script in `backend/research/synth/`.
- **What to vary in every render:**
  - **Cube:** my cube's colour scheme (sample the colours from my settled frames) and a fully random cube state.
  - **Layers:** layers caught part-way through a turn, at angles from 0° to 90°.
  - **Camera, light, background:** whole-cube rotation, camera angle and distance, lighting colour and strength, CC0 room backgrounds.
  - **Hands:** occluders shaped like hands or fingers covering stickers.
  - **Image effects:** motion blur strength and direction, noise, exposure.
- **Weight the mix toward the failure conditions found in B1.**
- **Labels:** exact 2D corner positions, sticker colours, and a "covered" flag for each sticker.
- **Size:** start at 20,000 images. Only scale up (to around 100,000) if results are still improving.
- Render on Kaggle. Use a GPU notebook with internet on to install Blender, and save the renders as a private dataset `cube-cam-synth-v1`.

### 2. Train on Kaggle
- **Corner model:** a small keypoint model, such as a heatmap U-Net, for the 7 visible corners.
- **Sticker reader:** a small CNN with 7 classes (6 colours plus covered).
- Keep both small enough for ONNX export and a CPU or browser runtime later.
- Checkpoint every 30 minutes, and log the GPU hours.

### 3. Test locally on my real samples
Use the same metrics and settled/mid-turn split as B1. Compare three methods: current method vs CubeCheck vs my synthetic-only model.

**STOP.** Report the table. Gaps between renders and real footage are expected, so say where it still fails.

## Stage B3: fine-tune on my real data (Kaggle, needs my approval)

- **Ask me before this step.** Fine-tuning on Kaggle means uploading real frames or crops from my samples.
- **Before asking, prepare:**
  - which samples you'd use (only those not held out for testing);
  - what would be uploaded (crops, not full frames), with the number of files and total size;
  - that the dataset will be private.
- **If I say no:** stop Track B there and report.
- **If I say yes:**
  1. Upload the crops as a private dataset.
  2. Fine-tune the B2 models on Kaggle, mixing synthetic and real data.
  3. Test locally on held-out samples that were never uploaded.

**STOP.** Report the final comparison: current method vs CubeCheck vs synthetic-only vs fine-tuned. Recommend which to use in Cube Cam. Note the licence for each.

---

## Notes

- **The hand model learns my finger tricks.** It may not work for other solvers. Say that in the reports.
- **Better filming helps:** recording at 120 fps should help both tracks (less motion blur). If results are limited by blur, say so, and I'll film new samples at 120 fps with HDR off.
- **Keep Track A and Track B code separate**, so either can be switched off on its own.

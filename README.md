# Cube Cam

A 3x3 Rubik's cube coach. Scan your cube with the camera, enter its colours by hand, or type a
scramble, and get:

- a **CFOP solution** you can follow step by step on a 3D cube: cross, four F2L pairs, OLL, PLL;
- the **shortest solution** (about 20 moves, Kociemba two-phase).

And **analyze your own solve**: paste the scramble and your moves (optionally with times) to get
your cross / X-cross, each F2L pair, OLL and PLL (2-look spotted), splits, turns per second,
pauses, a checked better way for every step, the top three things to practise and a 0–10 score
with its breakdown.

And **analyze a solve video**: upload a recording and its scramble; Cube Cam makes a first guess
of your moves from the video, you check and fix them next to the video, then get the analysis.

## Analyze a solve video

On the **Solve video** page, choose a video of one solve. It plays at once from your own file,
while Cube Cam gets it and makes the 1080p copy it reads in the background (iPhone HDR colours
corrected). You can press **Analyze video** before that copy is done. A browser that can't play the phone's
HEVC gets a small copy instead. Mark **Solve starts here** (your first turn) and
**Solve ends here** (cube solved): only that part, plus 1.5 s before it for the cube's colours, is
read, so inspection can't be mistaken for turns. Then type the scramble and, ideally, the moves you
did (`//` comments are fine).

1. **With your moves** (recommended): Cube Cam reads the cube in every frame with its sticker model
   and lines your moves up with what it sees, so every move gets a time from the video: real
   splits, turning speed, pauses and look-ahead. It says how well the video fits your moves and
   where it stops matching (usually a typo just before that point). Tested on two real hand-held
   recordings with known moves: 92-95% of the stickers read fit, and the steps are placed in time
   correctly.

   You can stop typing after F2L. The OLL and PLL cases follow from the cube, so Cube Cam builds
   the ways to finish from the algorithm list (one-look, or two-look: edges then corners for OLL,
   corners then edges for PLL, from every starting angle), keeps those that solve the cube, and
   picks the one the video fits best (`analysis/lastlayer.py`, `guess_last_layer` in
   `vision/align.py`). When you type the last layer too, it is checked the same way: it must
   solve the cube, and the video must fit it better than the algorithm-list ways. On five real
   solves the kind of OLL (one- or two-look) was picked right every time; PLL guesses are only as
   good as the match between your algorithms and the list, and Cube Cam says when it can't tell.
2. **Without moves**: Cube Cam works out the moves from the video and the scramble. Two readers,
   CubeCheck's models (below) and Cube Cam's own sticker model, read every frame, and a search
   through all of them (`vision/wholesolve.py`) finds the turns that lead from the scramble to the
   solved cube and says how sure it is that every one is right. On fourteen real solves every turn came
   out right (turns of the cube; they can be written for another way of holding it). Where hands hide the
   cube it keeps many more possibilities open. If it still can't be sure, it tries again assuming you used
   algorithms from the algorithm list or your saved solves; such an answer always asks you to check it.
   It takes about 2 to 5 minutes, and up to 9 for a hard solve or on a slow day. Below 85% sure it tells
   you where to look. If that search finds nothing, an older one (`vision/decode.py`) gives its best guess.
3. The editor shows the video, a timeline and a 3D cube that follows the moves. Pick a move to jump
   to it; insert, replace or delete moves, or edit them all as text, then **Re-time from video**
   (no need to upload again while the server keeps the readings).
4. Every change is checked (**Solved state verified** when the moves solve the scramble). Set where
   the solve starts and ends, then **Analyze this solve** opens the full analysis with the times.

Filming tips: cube held up in front of the camera, the scramble done with white on top and green in
front, a moment still before you start; even light. Send originals (from WhatsApp as a Document),
up to 1 GB. The original is deleted once the copy Cube Cam reads is made; the copy is deleted at the next
server start or after 20 newer videos.

**CubeCheck (optional).** Put `finder.onnx`, `refiner.onnx` and `reader-3.onnx` from
[darshanvss/cubecheck](https://huggingface.co/darshanvss/cubecheck) (v0.3.0) in
`backend/data/models/cubecheck/` and install `onnxruntime-directml` (Windows, uses the graphics
card) or `onnxruntime`. Without them Cube Cam uses its own sticker model only. The models are by
Darshan VSS under AGPL-3.0 and are not in git: if you put Cube Cam online for other people, the AGPL
asks you to offer them its source code.

The sticker model is `backend/data/models/stickers.pt` (in git, 4.8 MB). It is trained on drawn cubes,
then fine-tuned on frames of real solve videos whose colours were checked against the solver's typed
moves:

    python -m cubecam.tracking.train --steps 15000                       # drawn cubes, ~75 min on an RTX 2050
    python -m cubecam.tracking.verified cases.json --out data/pseudo/verified.npz
    python -m cubecam.tracking.train --steps 4000 --lr 5e-4 --init data/models/stickers.pt         --out stickers_new.pt --real data/pseudo/verified.npz --real-share 0.3   # ~20 min

`cases.json` lists `{"video", "scramble", "solution"}` for each video. The checked frames show the
person's room, so `data/pseudo/` stays out of git. Without a model, Cube Cam falls back to a reader that
only works with the camera straight in front.

## Scan your cube with the camera

On the Solve page press **Scan with camera** and show the six faces one by one; the scanner says
how to hold the cube for each (white on top for the four side faces, then tip it for white and
yellow). Each face can also be a photo (**Use a photo**), which on a phone opens the camera app.

- Cube Cam finds the sticker grid, reads nine colours per face, then shares the 54 stickers out
  between the six colours using your cube's own centres, with a light correction per face.
- If a face was held a quarter turn off, or a couple of stickers don't fit a real cube, it fixes
  the likeliest mistake and says so. Stickers it was unsure of, or changed, are marked on the net.
- It notices a wrong face shown (for example blue when it asked for green).
- The live camera needs a secure page: it works on http://localhost on this computer. Opening
  the app from a phone over the network (http://192.168…) blocks the camera; use **Use a photo**
  there.
- Tested on drawn test pictures (700 of 700 cubes read exactly, with uneven and coloured light,
  blur, glare and tilt), not yet on real camera pictures.

## Analyze a solve: how to write your moves

```
x2                                   // inspection rotations (no time needed)
R@0.35 D'@0.56 F@0.80 ...            // a time after @ = seconds since the timer started
y R@1.95 U@2.20 R'@2.45 ...
```

- Times are optional. Without them you get steps, move counts and better ways, but no speed or pauses.
- Smart-cube exports in milliseconds (`R@520`) are recognised.
- Comments after `//` are ignored: the steps are found from the cube itself.
- The thresholds behind the tips (what counts as a pause, typical split shares, …) are in
  `backend/cubecam/analysis/feedback_rules.json`.

## Run it

Backend (Python 3.12), from `backend/`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn cubecam.api.main:app --port 8000
```

Frontend (Node 24), from `frontend/`:

```powershell
npm run dev
```

Open http://localhost:5173.

First-time setup if the folders are fresh:

```powershell
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install fastapi "uvicorn[standard]" numpy pydantic pytest httpx python-multipart RubikTwoPhase opencv-python-headless scipy imageio-ffmpeg onnxruntime-directml
cd frontend; npm install
```

The first time the backend starts it builds the shortest-solution tables (about 70 MB in
`backend/data/tables/`, roughly 20 minutes, only once). CFOP solving works straight away; the
"Shortest" tab says when its tables are still being prepared.

## Solve history

Every analyzed solve that ends solved is saved by itself (the same solve only once; fixing its moves or
adding its time updates it). Saved solves go to the Cube Cam Supabase project, table `public.solves`, when
`CUBECAM_SUPABASE_SECRET` (the project's secret key) is in `backend/.env`. The table is closed to
the publishable key, so only the backend can read or write it. A copy stays in
`backend/data/history.db`, so the History page still works offline; solves saved offline are sent
the next time the history is opened. Without the secret key the history stays in that file only.

## Use your own algorithms

OLL and PLL come from the Cube Cam Supabase project, table `public.algorithms` (one row per
algorithm: `alg_set`, `case_id`, `name`, `case_group`, `alg`, `preferred`, `sort`, `source`).
Put the project URL and publishable key in `backend/.env` (see `backend/.env.example`; the
file is not in git). Edit algorithms in the Supabase table editor and restart the server.
Each fetch is saved to `backend/data/algs_cache.json`, so Cube Cam still works offline; without
`.env` it uses the files below. An algorithm that leaves the cube held differently (Aa-perm
starts with `x`) gets the rotation back added at the end, so the next turns are on the right
faces.

F2L, and OLL/PLL when Supabase isn't set up, live in `backend/cubecam/algs/data/`:

| File        | Cases | What it does                                   |
|-------------|-------|------------------------------------------------|
| `f2l.json`  | 41    | Insert a pair into the front-right (FR) slot    |
| `oll.json`  | 57    | Make the top layer one colour                   |
| `pll.json`  | 21    | Move the last-layer pieces to their places      |

Each case looks like this:

```json
{ "id": "OLL 27", "name": "Sune", "group": "Edges oriented (OCLL)",
  "algs": ["R U R' U R U2 R'", "y' R' U2 R U R' U R"], "preferred": 0 }
```

- `algs` can hold several algorithms; `preferred` (0-based) is the one the solver shows.
  The others are still recognised later when your own solves are analysed.
- You never describe what a case looks like: the app works that out from the algorithm.
  Any correct algorithm is recognised, with any AUF.
- F2L algorithms are written for the front-right slot. Front-left versions are mirrored
  automatically. Add `"slot": "FL"` (or `BR`/`BL`) if you write one for another slot.

After editing, check the library:

```powershell
backend\.venv\Scripts\python.exe -m cubecam.algs.check
```

It reports coverage against every possible position (F2L 149, OLL 216, PLL 288),
algorithms that break F2L, and two ids that solve the same case. If an F2L case is missing,
the solver still finds a solution by search and says so in the step text.
`--fill-f2l` regroups F2L algorithms into one entry per case and fills gaps by search.

## Tests

```powershell
cd backend; .\.venv\Scripts\python.exe -m pytest -q
```

## Layout

```
backend/cubecam/cube/       cube model, notation, validation, rotations
backend/cubecam/solvers/    shortest (two-phase) and CFOP (cross, f2l, ll, solver)
backend/cubecam/algs/       algorithm files, library loader, checker
backend/cubecam/analysis/   solve analysis: parse, phases, coach (tips + score), example
backend/cubecam/tracking/   sticker model: practice pictures, model, training, detection, faces
backend/cubecam/vision/     camera scan: faces (find the grid, read colours, top face), colors
                            (classify, repair), synth (drawn test pictures)
                            solve video: wholesolve (the moves from every frame), video (frames -> observations), tracker (beam search for
                            the moves), jobs (background analysis, checking edits), render3d
                            (drawn test videos), align (time typed moves), joint (experimental hand-held tracker)
backend/cubecam/api/        FastAPI routes
frontend/src/               React app (net editor, camera scanner, 3D player via cubing.js, solution view)
```

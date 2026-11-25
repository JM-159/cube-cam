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

On the **Solve video** page, choose a video of one solve and type the scramble.

1. Cube Cam reads the video on the server: on every frame where the cube is at rest it reads the
   face towards the camera and the top face, then a search works out which turns explain how those
   faces changed, starting from the scramble. This takes about as long as the video.
2. The editor shows the video, a timeline and a 3D cube that follows the guessed moves, held the way
   you held it. Moves the search was unsure of are dashed. Pick a move to jump to it; insert,
   replace or delete moves, or edit them all as text.
3. Every change is checked: **Solved state verified** when the moves solve the scramble, and if the
   moves disagree with the video, the time where they stop matching.
4. Set where the solve starts and ends, then **Analyze this solve** opens the analysis with the times.

Filming tips: camera still, in front of the cube and a little above it; scramble with white on top
and green in front; even light; short pauses help. Browsers play H.264 video (on an iPhone choose
Camera › Formats › Most Compatible). The video is deleted from the server as soon as it has been read.

How well it works: on drawn test videos (front and top faces visible, hands covering part of the
front, 2.5 to 5 turns a second) the first guess solved the cube in 12 of 15 videos, most of them
move for move. It hasn't been tried on real recordings yet. Fast solving with no pauses between
turns, hands hiding most of the front, or a camera that only sees one face make it weaker; the
editor is there for those parts.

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
backend\.venv\Scripts\python.exe -m pip install fastapi "uvicorn[standard]" numpy pydantic pytest httpx python-multipart RubikTwoPhase opencv-python-headless scipy
cd frontend; npm install
```

The first time the backend starts it builds the shortest-solution tables (about 70 MB in
`backend/data/tables/`, roughly 20 minutes, only once). CFOP solving works straight away; the
"Shortest" tab says when its tables are still being prepared.

## Use your own algorithms

The algorithms live in `backend/cubecam/algs/data/`:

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
backend/cubecam/vision/     camera scan: faces (find the grid, read colours, top face), colors
                            (classify, repair), synth (drawn test pictures)
                            solve video: video (frames -> observations), tracker (beam search for
                            the moves), jobs (background analysis, checking edits), render3d
                            (drawn test videos)
backend/cubecam/api/        FastAPI routes
frontend/src/               React app (net editor, camera scanner, 3D player via cubing.js, solution view)
```

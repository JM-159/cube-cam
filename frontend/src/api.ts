export type Step = {
  phase: "inspection" | "cross" | "f2l" | "oll" | "pll" | "auf";
  title: string;
  moves: string[];
  move_count: number;
  rotations: number;
  explanation: string;
  stickering: string;
  case_id: string | null;
  case_name: string | null;
  source: string | null;
  pair_colors: string[] | null;
};

export type CfopSolution = {
  cross_color: string;
  steps: Step[];
  moves: string[];
  total_moves: number;
  total_rotations: number;
  time_ms: number;
  setup: string;
  exact_colors: boolean;
};

export type OptimalSolution = {
  moves: string[];
  length: number;
  setup: string;
  exact_colors: boolean;
};

export type Alternative = {
  moves: string[];
  move_count: number;
  verified: boolean;
  label: string;
  case_id: string | null;
  case_name: string | null;
  /** F2L pairs: the fewest turns that solve the pair at all (any face) */
  fewest?: number | null;
};

export type AnalysisPhase = {
  key: "inspection" | "cross" | "f2l" | "oll" | "pll" | "auf" | "rest";
  title: string;
  start: number;
  end: number;
  moves: string[];
  move_count: number;
  rotations: number;
  skip: boolean;
  two_look: boolean;
  notes: string[];
  pairs: string[];
  pair_colors: string[][];
  time: number | null;
  recognition: number | null;
  execution: number | null;
  tps: number | null;
  pause_time: number | null;
  pauses: number | null;
  alternative: Alternative | null;
  case_id: string | null;
  case_name: string | null;
  used_library_alg: boolean;
};

export type Tip = {
  key: string;
  phase: string;
  title: string;
  detail: string;
  saves_moves: number;
  saves_s: number;
  moves: string | null;
};

export type ScorePart = { key: string; name: string; score: number; detail: string };

export type Analysis = {
  scramble: string;
  moves: string[];
  times: number[] | null;
  summary: {
    solved: boolean;
    cross_color: string;
    cross_color_name: string;
    moves: number;
    rotations: number;
    time: number | null;
    tps: number | null;
    score: number | null;
    score_parts: ScorePart[];
    reference_moves: number;
    timed: boolean;
  };
  phases: AnalysisPhase[];
  pauses: { index: number; before_move: string; gap: number; at?: number; phase: string }[];
  tips: Tip[];
  top: Tip[];
  errors: string[];
};

export type ExampleSolve = { scramble: string; solution: string; total_time: number; note: string };

export type FaceRead = {
  colors: string[];
  /** 9 cells, each 4 corner points in the picture the server read (width x height) */
  cells: number[][][];
  width: number;
  height: number;
  grid_found: boolean;
  warnings: string[];
};

export type ScanResult = {
  facelets: string;
  confidence: (number | null)[];
  uncertain: number[];
  repaired: number[];
  notes: string[];
  complete: boolean;
  valid: boolean | null;
  errors: string[];
  bad_stickers: number[];
};

export type VideoMove = { move: string; t: number; confidence: number; seen?: boolean; guessed?: boolean };
export type LastLayerOption = {
  label: string;
  oll: { name: string; moves: string }[];
  pll: { name: string; moves: string }[];
  moves: string;
  move_count: number;
  fit: number;
};
/** OLL and PLL worked out from the algorithms and checked against the video */
export type LastLayer = {
  mode: "filled" | "verified" | "mismatch" | "suggest" | "unclear";
  filled?: boolean;
  sure?: boolean;
  margin?: number | null;
  f2l_end_time: number;
  readings: number;
  best: LastLayerOption | null;
  second: LastLayerOption | null;
  typed_fit: number | null;
};
export type VideoView = { t0: number; t1: number; labels: string };
export type VideoResult = {
  /** "timed": your typed moves, timed from the video; "guessed": moves guessed from the video */
  mode?: "timed" | "guessed";
  disagreements?: { t0: number; t1: number; move: number }[];
  read_right?: number;
  last_layer?: LastLayer | null;
  scramble: string;
  fps: number;
  duration: number;
  width: number;
  height: number;
  moves: VideoMove[];
  solved: boolean;
  /** guessed moves: the chance (0-1) that every one is right; null when it can't be told */
  sure?: number | null;
  mirror: boolean;
  start: number | null;
  end: number | null;
  views: VideoView[];
  motion: number[];
  motion_step: number;
  warnings: string[];
};
export type VideoJob = {
  id: string;
  status: "queued" | "preparing" | "reading" | "tracking" | "done" | "error";
  progress: number;
  error: string | null;
  result: VideoResult | null;
};
export type VideoCheck = {
  solved: boolean;
  mismatches: { t0: number; t1: number; cells: number[] }[];
  first_mismatch: number | null;
};

export type AlgCase = {
  id: string;
  name: string;
  group: string;
  algs: string[];
  preferred: number;
  source: string;
  /** the cube before the algorithm: 54 letters in URFDLB order, "-" = doesn't matter */
  picture?: string;
  /** the algorithms, each with the top-layer turn to do first from the pictured position */
  lines?: { turn: string; moves: string }[];
};

export class ApiError extends Error {
  errors: string[];
  badStickers: number[];
  status: number;
  constructor(status: number, errors: string[], badStickers: number[] = []) {
    super(errors.join(" "));
    this.status = status;
    this.errors = errors;
    this.badStickers = badStickers;
  }
}

export type HistorySplit = { title: string; key: string; time: number | null; moves: number; pause_time: number | null };

export type SavedSolve = {
  id: number;
  created_at: string;
  source: "typed" | "video";
  scramble: string;
  solution?: string;
  total_time: number | null;
  time: number | null;
  moves: number;
  tps: number | null;
  rotations: number;
  pause_time: number | null;
  pauses: number | null;
  score: number | null;
  splits: HistorySplit[];
};

export type StepTrend = {
  key: "cross" | "f2l" | "oll" | "pll";
  title: string;
  times: number[];
  avg_time: number;
  share: number;
  typical_share: number;
  avg_pause: number;
  avg_moves: number;
  two_look: number | null;
};

export type Trends = {
  solves: number;
  avg_time: number;
  steps: StepTrend[];
  pairs: { title: string; avg_time: number; avg_pause: number }[];
  notes: { key: string; step: string; title: string; detail: string }[];
};

async function call<T>(path: string, body?: unknown, method?: string): Promise<T> {
  let res: Response;
  try {
    const form = body instanceof FormData;
    res = await fetch(`/api${path}`, {
      method: method ?? (body === undefined ? "GET" : "POST"),
      headers: body === undefined || form ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : form ? body : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, ["Can't reach the Cube Cam server. Is the backend running on port 8000?"]);
  }
  if (!res.ok) {
    let errors = [`The server answered ${res.status}.`];
    let bad: number[] = [];
    try {
      const data = await res.json();
      const d = data.detail;
      if (d && Array.isArray(d.errors)) {
        errors = d.errors;
        bad = d.bad_stickers ?? [];
      } else if (Array.isArray(d)) {
        errors = d.map((e: { msg?: string }) => e.msg ?? String(e));
      }
    } catch {
      /* keep the generic message */
    }
    throw new ApiError(res.status, errors, bad);
  }
  return (await res.json()) as T;
}

export const api = {
  fromScramble: (scramble: string) =>
    call<{ facelets: string; scramble: string }>("/cube/from-scramble", { scramble }),
  validate: (facelets: string) =>
    call<{ valid: boolean; errors: string[]; bad_stickers: number[] }>("/cube/validate", { facelets }),
  randomScramble: () => call<{ scramble: string }>("/scramble/random"),
  solveCfop: (facelets: string, cross_color: string | null) =>
    call<CfopSolution>("/solve/cfop", { facelets, cross_color }),
  solveOptimal: (facelets: string) => call<OptimalSolution>("/solve/optimal", { facelets }),
  algs: () =>
    call<{
      ok: boolean;
      report: string[];
      origin?: Record<string, "supabase" | "cache" | "files">;
      sets: Record<string, AlgCase[]>;
      order?: string[];
      info?: Record<string, { title: string; text: string; cases: number; solver: boolean }>;
    }>("/algs"),
  analyze: (scramble: string, solution: string, total_time: number | null) =>
    call<Analysis>("/analyze", { scramble, solution, total_time }),
  example: () => call<ExampleSolve>("/analyze/example"),
  history: () => call<{ solves: SavedSolve[]; trends: Trends | null }>("/history"),
  savedSolve: (id: number) => call<SavedSolve>(`/history/${id}`),
  /** Save a solve; `replace` is the saved solve it corrects. The same solve is never saved twice. */
  saveSolve: (scramble: string, solution: string, total_time: number | null, source: "typed" | "video", replace: number | null = null) =>
    call<SavedSolve & { saved: "new" | "updated" | "same" }>("/history", { scramble, solution, total_time, source, replace }),
  deleteSolve: (id: number) => call<{ deleted: number }>(`/history/${id}`, undefined, "DELETE"),
  scanFace: (image: Blob, mode: "guide" | "photo") => {
    const f = new FormData();
    f.append("image", image, mode === "guide" ? "face.jpg" : "photo.jpg");
    f.append("mode", mode);
    return call<FaceRead>("/scan/face", f);
  },
  classifyScan: (faces: Partial<Record<string, string[]>>) => call<ScanResult>("/scan/classify", { faces }),
  uploadVideo: (file: File, scramble: string, solution = "") => {
    const f = new FormData();
    f.append("video", file, file.name);
    f.append("scramble", scramble);
    f.append("solution", solution);
    return call<{ id: string }>("/video", f);
  },
  /** Upload a video first; the server makes the copy it reads while the solve is marked. */
  prepareVideo: (file: File) => {
    const f = new FormData();
    f.append("video", file, file.name);
    return call<{ id: string }>("/video/upload", f);
  },
  preparedVideo: (id: string) =>
    call<{ id: string; status: "preparing" | "ready" | "error"; progress: number; duration: number | null; error: string | null }>(
      `/video/upload/${id}`,
    ),
  preparedVideoUrl: (id: string) => `/api/video/upload/${id}/file`,
  /** The address of a small copy every browser can play, once the server has made it. */
  quickVideo: async (id: string) => {
    const url = `/api/video/upload/${id}/quick`;
    const r = await fetch(url, { headers: { Range: "bytes=0-0" } });
    if (!r.ok) throw new Error("no quick copy");
    return url;
  },
  analyzePrepared: (id: string, scramble: string, solution: string, start: number | null, end: number | null) => {
    const f = new FormData();
    f.append("upload_id", id);
    f.append("scramble", scramble);
    f.append("solution", solution);
    if (start !== null) f.append("start", start.toFixed(3));
    if (end !== null) f.append("end", end.toFixed(3));
    return call<{ id: string }>("/video", f);
  },
  retimeVideo: (id: string, solution: string) => call<VideoResult>(`/video/${id}/align`, { solution }),
  videoJob: (id: string) => call<VideoJob>(`/video/${id}`),
  checkVideo: (scramble: string, moves: { move: string; t: number }[], views: VideoView[]) =>
    call<VideoCheck>("/video/check", { scramble, moves, views }),
  health: () => call<{ ok: boolean; optimal_ready: boolean }>("/health"),
};

import type { ReactNode } from "react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, type LastLayer, type LastLayerOption, type VideoCheck, type VideoResult } from "../api";
import { CubePlayer } from "../components/CubePlayer";
import { fullMask } from "../cube";

type Move = { id: number; move: string; t: number; confidence: number };

const SPEEDS = [0.25, 0.5, 1];
const UNSURE = 0.1; // timed moves below this were not seen themselves
const UNSURE_GUESS = 0.6; // guessed moves below this are worth a look
const SURE = 0.85; // below this the backend adds its own warning
const KEYPAD = ["U", "D", "R", "L", "F", "B", "M", "r", "u", "x", "y", "z"];
const MOVE_RE = /^(?:[URFDLBMESxyz]|[URFDLB]w|[urfdlb])(?:2|'|2'|)$/;
let nextId = 1;

const fmtT = (t: number) => `${t.toFixed(2)} s`;

/** The video, its analysis and your edits, kept while you visit other pages (this tab only). */
const kept: {
  file: File | null;
  url: string | null;
  jobId: string | null;
  result: VideoResult | null;
  edits: { moves: Move[]; start: number; end: number } | null;
  uploadId: string | null;
  /** the upload on its way to the server; resolves to its id */
  sending: Promise<string> | null;
  marks: { start: number | null; end: number | null };
  /** what the result was read for */
  asked: { scramble: string; solution: string } | null;
} = {
  file: null,
  url: null,
  jobId: null,
  result: null,
  edits: null,
  uploadId: null,
  sending: null,
  marks: { start: null, end: null },
  asked: null,
};

type Prepared = { id: string; status: "uploading" | "preparing" | "ready" | "error"; progress: number; duration: number | null };
type Job = { id: string; status: string; progress: number };

/** Typed moves without // comments. */
export const stripComments = (text: string) =>
  text
    .split("\n")
    .map((l) => l.split("//")[0])
    .join(" ")
    .trim();

/** Hand a saved solve to the Solve page (it reads this once on load). */
export const ANALYZE_HANDOFF = "cubecam.analyze";

/** Moves timed in the video, written from the start of the solve: `R@0.52 U@0.70 …`, and the solve time. */
function timedFromStart(moves: { move: string; t: number }[], start: number, end: number) {
  const sorted = [...moves].sort((a, b) => a.t - b.t);
  const s0 = Math.min(start, ...sorted.filter((m) => !/^[xyz]/.test(m.move)).map((m) => m.t));
  const solution = sorted
    .map((m) => (/^[xyz]/.test(m.move) && m.t < s0 ? m.move : `${m.move}@${Math.max(0, m.t - s0).toFixed(2)}`))
    .join(" ");
  return { solution, total: Math.max(0.01, end - s0).toFixed(2) };
}

/** A file's own address ends with the page; the server's addresses don't need giving back. */
const release = (url: string | null) => {
  if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
};

/**
 * The solve video: shown from the person's own file at once, while the server gets it and makes
 * the copy it reads; then the analysis job and its result.
 * The page around it supplies the scramble and the typed moves.
 */
export function useVideo() {
  const [file, setFile] = useState<File | null>(kept.file);
  const [url, setUrl] = useState<string | null>(kept.url);
  const [errors, setErrors] = useState<string[]>([]);
  const [job, setJob] = useState<Job | null>(null);
  const [typedMoves, setTypedMoves] = useState(false);
  const [result, setResult] = useState<VideoResult | null>(kept.result);
  const [prepared, setPrepared] = useState<Prepared | null>(
    kept.uploadId
      ? { id: kept.uploadId, status: "preparing", progress: 0, duration: null }
      : kept.sending
        ? { id: "", status: "uploading", progress: 0, duration: null }
        : null,
  );
  const [marks, setMarks] = useState(kept.marks);

  useEffect(() => {
    Object.assign(kept, { file, url, result, marks });
    if (!result) kept.edits = null;
  }, [file, url, result, marks]);

  // a chosen video plays at once from the person's own file, and goes to the server meanwhile
  const pick = (f: File | undefined) => {
    if (!f) return;
    release(kept.url);
    kept.edits = null;
    kept.uploadId = null;
    const sending = api.prepareVideo(f).then(({ id }) => {
      if (kept.sending === sending) kept.uploadId = id;
      return id;
    });
    kept.sending = sending;
    setFile(f);
    setUrl(URL.createObjectURL(f));
    setResult(null);
    setJob(null);
    setErrors([]);
    setMarks({ start: null, end: null });
    setPrepared({ id: "", status: "uploading", progress: 0, duration: null });
  };

  const uploading = prepared?.status === "uploading" ? kept.sending : null;
  useEffect(() => {
    if (!uploading) return;
    const mine = () => kept.sending === uploading;
    uploading.then(
      (id) => mine() && setPrepared({ id, status: "preparing", progress: 0, duration: null }),
      (e) => {
        if (!mine()) return;
        kept.sending = null;
        setPrepared(null);
        setErrors((e as ApiError).errors ?? [String(e)]);
      },
    );
  }, [uploading]);

  // follow the copy that is read
  useEffect(() => {
    if (!prepared || prepared.status !== "preparing") return;
    const t = window.setTimeout(async () => {
      try {
        const p = await api.preparedVideo(prepared.id);
        if (kept.uploadId !== prepared.id) return;
        if (p.status === "error") {
          setErrors([p.error ?? "The video couldn't be prepared."]);
          setPrepared(null);
          return;
        }
        setPrepared({ id: p.id, status: p.status, progress: p.progress, duration: p.duration });
        if (p.status === "ready") setUrl((u) => u ?? api.preparedVideoUrl(p.id));
      } catch (e) {
        if (kept.uploadId !== prepared.id) return;
        setErrors((e as ApiError).errors ?? [String(e)]);
        setPrepared(null);
      }
    }, 600);
    return () => window.clearTimeout(t);
  }, [prepared]);

  /** This browser can't play the person's own file: show a small copy from the server instead. */
  const cantPlay = async () => {
    const { sending } = kept;
    if (!sending || !kept.url?.startsWith("blob:")) return;
    release(kept.url);
    setUrl(null);
    try {
      const quick = await api.quickVideo(await sending);
      if (kept.sending === sending) setUrl((u) => u ?? quick);
    } catch {
      // the copy that is read is shown when it is ready
    }
  };

  /** Start reading the video; when something is missing the reason goes in errors. */
  const analyze = async (scramble: string, solution: string) => {
    setErrors([]);
    const { sending } = kept;
    if (!prepared || !sending) return setErrors(["Choose a video of your solve first."]);
    if (!scramble.trim()) return setErrors(["Type the scramble you used, so Cube Cam knows where the solve starts."]);
    if (marks.start !== null && marks.end !== null && marks.end <= marks.start)
      return setErrors(["The solve has to end after it starts. Mark the start and end again."]);
    const moves = stripComments(solution);
    setTypedMoves(!!moves);
    setJob({ id: "", status: "sending", progress: 0 });
    try {
      const { id } = await api.analyzePrepared(await sending, scramble, moves, marks.start, marks.end);
      if (kept.sending !== sending) return;
      kept.jobId = id;
      kept.edits = null;
      kept.asked = { scramble, solution: moves };
      setResult(null);
      setJob({ id, status: "queued", progress: 0 });
    } catch (e) {
      if (kept.sending !== sending) return;
      setJob(null);
      setErrors((e as ApiError).errors ?? [String(e)]);
    }
  };

  // poll the job
  useEffect(() => {
    if (!job?.id || job.status === "done" || job.status === "error") return;
    const t = window.setTimeout(async () => {
      try {
        const j = await api.videoJob(job.id);
        setJob({ id: j.id, status: j.status, progress: j.progress });
        if (j.status === "error") setErrors([j.error ?? "The analysis failed."]);
        if (j.status === "done" && j.result) {
          // the editor shows the copy that was read: lighter to step through than the original
          if (kept.uploadId) {
            release(kept.url);
            setUrl(api.preparedVideoUrl(kept.uploadId));
          }
          setResult(j.result);
        }
      } catch (e) {
        setErrors((e as ApiError).errors ?? [String(e)]);
        setJob(null);
      }
    }, 700);
    return () => window.clearTimeout(t);
  }, [job]);

  /** Whether the result on screen was read for this scramble and these moves. */
  const answers = (scramble: string, solution: string) =>
    !!result && kept.asked?.scramble === scramble && kept.asked.solution === stripComments(solution);

  /** The moves as they stand in the video editor, with the video's times. */
  const timedSolve = () => {
    if (!result) return null;
    const e = kept.edits ?? { moves: result.moves, start: result.start ?? 0, end: result.end ?? result.duration };
    return { scramble: result.scramble, ...timedFromStart(e.moves, e.start, e.end) };
  };

  /** Forget the video and start again. */
  const clear = () => {
    release(kept.url);
    Object.assign(kept, { file: null, url: null, jobId: null, result: null, edits: null, uploadId: null, sending: null, marks: { start: null, end: null }, asked: null });
    setFile(null);
    setUrl(null);
    setResult(null);
    setJob(null);
    setPrepared(null);
    setErrors([]);
    setMarks({ start: null, end: null });
  };

  const working = !!job && job.status !== "done" && job.status !== "error";
  const progressText = !job
    ? ""
    : job.status === "tracking"
      ? typedMoves
        ? "Timing your moves…"
        : "Working out the moves…"
      : job.status === "sending"
        ? "Uploading the video…"
        : job.status === "preparing"
          ? `Getting the video ready to read… ${Math.round(job.progress * 100)}%`
          : job.status === "queued"
            ? "Starting…"
            : `Reading the video… ${Math.round(job.progress * 100)}%`;

  return {
    file,
    url,
    prepared,
    ready: !!url && !!prepared,
    marks,
    setMarks,
    errors,
    job,
    working,
    progressText,
    result,
    jobId: kept.jobId,
    pick,
    cantPlay,
    analyze,
    answers,
    timedSolve,
    clear,
  };
}

/** The upload area: a drop zone, then the video with the solve marks. */
export function VideoDrop({ v }: { v: ReturnType<typeof useVideo> }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const busy = v.working;

  if (v.result && v.url) {
    return (
      <div className="drop is-done">
        <p className="drop-done">
          <strong>{v.file?.name ?? "Your video"}</strong> is read. Check the moves below.
        </p>
        <button type="button" className="btn-quiet" onClick={v.clear}>
          Use another video
        </button>
      </div>
    );
  }

  return (
    <div
      className={`drop${over ? " is-over" : ""}${v.ready ? " has-video" : ""}`}
      onDragOver={(e) => {
        if (busy) return;
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        if (!busy) v.pick(e.dataTransfer.files?.[0]);
      }}
    >
      <input
        ref={input}
        id="vid-file"
        type="file"
        accept="video/*,.mov"
        className="sr-only"
        tabIndex={-1}
        onChange={(e) => {
          v.pick(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
      {v.ready && v.url ? (
        <>
          <div className="drop-head">
            <p className="drop-title">{v.file?.name ?? "Your video"}</p>
            <button type="button" className="btn-quiet" onClick={v.clear} disabled={v.working}>
              Remove video
            </button>
          </div>
          <SolveMarker key={v.url} url={v.url} marks={v.marks} onMarks={v.setMarks} onCantPlay={v.cantPlay} disabled={v.working} />
        </>
      ) : v.prepared ? (
        <div className="vid-progress" role="status">
          <p className="drop-title">{v.file?.name ?? "Your video"}</p>
          <div className="vid-bar">
            <i style={{ width: `${Math.round(v.prepared.progress * 100)}%` }} />
          </div>
          <p>
            {v.prepared.status === "uploading"
              ? "Uploading the video…"
              : `Making a copy your browser can play… ${Math.round(v.prepared.progress * 100)}%`}
          </p>
        </div>
      ) : (
        <div className="drop-empty">
          <span className="drop-icon" aria-hidden="true" />
          <div>
            <p className="drop-title">Upload a video of your solve</p>
            <p className="drop-hint">Drop it here, or choose a file. Any phone video of one solve works.</p>
          </div>
          <button type="button" className="btn-quiet" onClick={() => input.current?.click()}>
            Choose video
          </button>
        </div>
      )}
      {!v.ready && (
        <details className="howto">
          <summary>How to film a solve Cube Cam can read</summary>
          <ul>
            <li>Camera still, straight in front of you, a little above the cube. The face towards you is what gets read.</li>
            <li>Scramble with white on top and green in front, as the scramble is written.</li>
            <li>Even light, no shine on the stickers, and the cube large in the picture.</li>
            <li>Hold still for a moment before and after the solve; short pauses help the reading.</li>
            <li>Send the original file (from WhatsApp, as a Document) so it isn&apos;t shrunk.</li>
          </ul>
          <p className="note">
            The video goes to the Cube Cam server on this computer. The original is deleted once the copy Cube Cam reads is
            made; the copy is deleted when the server restarts or after 20 newer videos.
          </p>
        </details>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------

/** Play the video and mark the solve: where the first turn starts and where the cube is solved. */
function SolveMarker({
  url,
  marks,
  onMarks,
  onCantPlay,
  disabled,
}: {
  url: string;
  marks: { start: number | null; end: number | null };
  onMarks: (m: { start: number | null; end: number | null }) => void;
  onCantPlay: () => Promise<void>;
  disabled: boolean;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const [now, setNow] = useState(0);
  const [duration, setDuration] = useState(0);
  const [failed, setFailed] = useState(false);
  const frame = 1 / 30;
  const seek = (t: number) => {
    const v = video.current;
    if (!v) return;
    v.pause();
    v.currentTime = Math.max(0, Math.min(duration || t, t));
  };
  const pct = (t: number) => `${duration ? (100 * t) / duration : 0}%`;
  return (
    <div className="mark">
      <video
        ref={video}
        className="vid-preview"
        src={url}
        controls
        muted
        playsInline
        onLoadedMetadata={(e) => {
          setDuration(e.currentTarget.duration || 0);
          // sound but no picture: the browser doesn't know this kind of video
          if (!e.currentTarget.videoWidth) void onCantPlay();
        }}
        onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)}
        onSeeked={(e) => setNow(e.currentTarget.currentTime)}
        onError={() => (url.startsWith("blob:") ? void onCantPlay() : setFailed(true))}
      />
      {failed && <p className="errors">The browser can&apos;t play this video. Try another browser, or upload it again.</p>}
      <div className="vid-controls">
        <button type="button" className="btn-quiet" onClick={() => seek(now - frame)} aria-label="Back one frame">
          ‹ Frame
        </button>
        <button type="button" className="btn-quiet" onClick={() => seek(now + frame)} aria-label="Forward one frame">
          Frame ›
        </button>
        <span className="vid-time">{fmtT(now)}</span>
      </div>
      <div className="mark-bar" aria-hidden="true">
        {marks.start !== null && (
          <span
            className="mark-span"
            style={{ left: pct(marks.start), width: pct(Math.max(0, (marks.end ?? duration) - marks.start)) }}
          />
        )}
        <span className="vid-head-line" style={{ left: pct(now) }} />
      </div>
      <div className="vid-marks">
        <button type="button" className="btn" onClick={() => onMarks({ ...marks, start: Number(now.toFixed(3)) })} disabled={disabled}>
          Solve starts here
        </button>
        <button type="button" className="btn" onClick={() => onMarks({ ...marks, end: Number(now.toFixed(3)) })} disabled={disabled}>
          Solve ends here
        </button>
        {(marks.start !== null || marks.end !== null) && (
          <button type="button" className="btn-quiet" onClick={() => onMarks({ start: null, end: null })} disabled={disabled}>
            Clear marks
          </button>
        )}
      </div>
      <p className="vid-note">
        {marks.start === null && marks.end === null ? (
          <>
            Optional, and it helps: pause on the frame where your first turn starts and press <strong>Solve starts here</strong>, then
            on the frame where the cube is solved and press <strong>Solve ends here</strong>. Cube Cam then reads only the solve
            and ignores inspection.
          </>
        ) : (
          <>
            Solve from{" "}
            {marks.start !== null ? (
              <button type="button" className="link" onClick={() => seek(marks.start!)}>
                {fmtT(marks.start)}
              </button>
            ) : (
              "the start of the video"
            )}{" "}
            to{" "}
            {marks.end !== null ? (
              <button type="button" className="link" onClick={() => seek(marks.end!)}>
                {fmtT(marks.end)}
              </button>
            ) : (
              "the end of the video"
            )}
            {marks.start !== null && marks.end !== null && marks.end > marks.start
              ? ` (${(marks.end - marks.start).toFixed(2)} s).`
              : marks.start !== null && marks.end !== null
                ? ". The end is before the start: mark them again."
                : "."}
          </>
        )}
      </p>
    </div>
  );
}

export function VideoEditor({
  url,
  result,
  jobId,
  onNew,
  onAnalyze,
}: {
  url: string;
  result: VideoResult;
  jobId: string | null;
  onNew: () => void;
  /** the checked moves, timed from the start of the solve */
  onAnalyze: (scramble: string, solution: string, total: string) => void;
}) {
  const timed = result.mode === "timed";
  const [disagree, setDisagree] = useState(result.disagreements ?? []);
  const [lastLayer, setLastLayer] = useState(result.last_layer ?? null);
  const [retiming, setRetiming] = useState(false);
  const [retimeError, setRetimeError] = useState<string | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const [now, setNow] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(0.5);
  const [moves, setMoves] = useState<Move[]>(() => kept.edits?.moves ?? result.moves.map((m) => ({ ...m, id: nextId++ })));
  const [sel, setSel] = useState<number | null>(null);
  const [entry, setEntry] = useState("");
  const [entryError, setEntryError] = useState<string | null>(null);
  const [start, setStart] = useState<number>(kept.edits?.start ?? result.start ?? 0);
  const [end, setEnd] = useState<number>(kept.edits?.end ?? result.end ?? result.duration);
  useEffect(() => {
    kept.edits = { moves, start, end };
  }, [moves, start, end]);
  const [check, setCheck] = useState<VideoCheck | null>(null);
  const [text, setText] = useState<string | null>(null);
  const duration = result.duration;
  const frame = 1 / (result.fps || 30);

  // follow the video smoothly while it plays
  useEffect(() => {
    const v = video.current;
    if (!v) return;
    v.playbackRate = speed;
    let raf = 0;
    const tick = () => {
      setNow(v.currentTime);
      if (!v.paused) raf = requestAnimationFrame(tick);
    };
    const onPlay = () => {
      setPlaying(true);
      raf = requestAnimationFrame(tick);
    };
    const onPause = () => {
      setPlaying(false);
      setNow(v.currentTime);
    };
    const onSeek = () => setNow(v.currentTime);
    v.addEventListener("play", onPlay);
    v.addEventListener("pause", onPause);
    v.addEventListener("seeked", onSeek);
    v.addEventListener("timeupdate", onSeek);
    return () => {
      cancelAnimationFrame(raf);
      v.removeEventListener("play", onPlay);
      v.removeEventListener("pause", onPause);
      v.removeEventListener("seeked", onSeek);
      v.removeEventListener("timeupdate", onSeek);
    };
  }, [speed]);

  const seek = useCallback((t: number) => {
    const v = video.current;
    if (!v) return;
    v.currentTime = Math.max(0, Math.min(duration, t));
    setNow(v.currentTime);
  }, [duration]);
  const toggle = () => {
    const v = video.current;
    if (!v) return;
    if (v.paused) void v.play();
    else v.pause();
  };

  // keyboard: space play/pause, arrows step a frame (when not typing)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.closest("input, textarea, select, button, [contenteditable]")) return;
      if (e.key === " ") {
        e.preventDefault();
        toggle();
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        video.current?.pause();
        seek((video.current?.currentTime ?? 0) + (e.key === "ArrowRight" ? frame : -frame) * (e.shiftKey ? 10 : 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const sorted = useMemo(() => [...moves].sort((a, b) => a.t - b.t), [moves]);
  const done = sorted.filter((m) => m.t <= now).length;
  const current = done > 0 ? sorted[done - 1].id : null;
  const setup = useMemo(
    () => [result.scramble, ...sorted.slice(0, done).map((m) => m.move)].join(" "),
    [result.scramble, sorted, done],
  );
  const mask = useMemo(() => fullMask(), []);

  // re-check against the video whenever the moves change
  useEffect(() => {
    const t = window.setTimeout(async () => {
      try {
        setCheck(await api.checkVideo(result.scramble, sorted.map(({ move, t }) => ({ move, t })), result.views));
      } catch {
        setCheck(null);
      }
    }, 300);
    return () => window.clearTimeout(t);
  }, [sorted, result.scramble, result.views]);

  const parseEntry = (): string | null => {
    const m = entry.trim();
    if (!MOVE_RE.test(m)) {
      setEntryError("Type one move, like R, U', F2, r, M or y.");
      return null;
    }
    setEntryError(null);
    return m;
  };
  const insert = () => {
    const m = parseEntry();
    if (!m) return;
    let t = Math.round(now * 1000) / 1000;
    while (moves.some((x) => x.t === t)) t += 0.001;
    const id = nextId++;
    setMoves([...moves, { id, move: m, t, confidence: 1 }]);
    setSel(id);
  };
  const replace = () => {
    const m = parseEntry();
    if (!m || sel === null) return;
    setMoves(moves.map((x) => (x.id === sel ? { ...x, move: m, confidence: 1 } : x)));
  };
  const remove = () => {
    if (sel === null) return;
    const i = sorted.findIndex((x) => x.id === sel);
    setMoves(moves.filter((x) => x.id !== sel));
    setSel(sorted[i + 1]?.id ?? sorted[i - 1]?.id ?? null);
  };

  const applyText = () => {
    if (text === null) return;
    const out: Move[] = [];
    const bad: string[] = [];
    for (const tok of text.split(/\s+/).filter(Boolean)) {
      const [m, t] = tok.split("@");
      if (!MOVE_RE.test(m) || (t !== undefined && Number.isNaN(Number(t)))) bad.push(tok);
      else out.push({ id: nextId++, move: m, t: t === undefined ? (out.at(-1)?.t ?? 0) + 0.001 : Number(t), confidence: 1 });
    }
    if (bad.length) {
      setEntryError(`Can't read: ${bad.slice(0, 3).join(" ")}`);
      return;
    }
    setEntryError(null);
    setMoves(out);
    setText(null);
  };

  const analyze = () => {
    const { solution, total } = timedFromStart(sorted, start, end);
    onAnalyze(result.scramble, solution, total);
  };

  const retime = async () => {
    if (!jobId) return;
    setRetiming(true);
    setRetimeError(null);
    try {
      const r = await api.retimeVideo(jobId, sorted.map((m) => m.move).join(" "));
      setMoves(r.moves.map((m) => ({ ...m, id: nextId++ })));
      setDisagree(r.disagreements ?? []);
      setLastLayer(r.last_layer ?? null);
      if (r.start !== null) setStart(r.start);
      if (r.end !== null) setEnd(r.end);
    } catch (e) {
      setRetimeError((e as ApiError).errors?.join(" ") ?? String(e));
    } finally {
      setRetiming(false);
    }
  };

  const unsure = timed ? UNSURE : UNSURE_GUESS;
  const lowConf = sorted.filter((m) => m.confidence < unsure).length;
  const verified = check?.solved;
  const firstBad = check?.first_mismatch ?? null;
  const pct = (t: number) => `${(100 * t) / duration}%`;
  const maxMotion = Math.max(1, ...result.motion);

  return (
    <div className="vid-editor">
      <header className="vid-head">
        <div>
          <h2>Check your moves</h2>
          <p className="lede">
            Play or step through the video. The 3D cube shows the moves so far; fix any move that doesn&apos;t
            match what you did.
          </p>
        </div>
        <button type="button" className="btn-quiet" onClick={onNew}>
          Use another video
        </button>
      </header>

      <div className="vid-stage">
        <div className="vid-left">
          <video ref={video} src={url} className={`vid-video${result.mirror ? " is-mirrored" : ""}`} playsInline muted onClick={toggle} />
          <div className="vid-controls">
            <button type="button" className="btn" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
              {playing ? "Pause" : "Play"}
            </button>
            <button type="button" className="btn-quiet" onClick={() => { video.current?.pause(); seek(now - frame); }} aria-label="Back one frame">
              ‹ Frame
            </button>
            <button type="button" className="btn-quiet" onClick={() => { video.current?.pause(); seek(now + frame); }} aria-label="Forward one frame">
              Frame ›
            </button>
            <div className="vid-speed" role="radiogroup" aria-label="Speed">
              {SPEEDS.map((s) => (
                <button key={s} type="button" role="radio" aria-checked={speed === s} className={speed === s ? "is-on" : ""} onClick={() => setSpeed(s)}>
                  {s}×
                </button>
              ))}
            </div>
            <span className="vid-time">{fmtT(now)}</span>
          </div>

          <div
            className="vid-timeline"
            role="slider"
            tabIndex={0}
            aria-label="Video position"
            aria-valuemin={0}
            aria-valuemax={duration}
            aria-valuenow={Number(now.toFixed(2))}
            onPointerDown={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              seek(((e.clientX - r.left) / r.width) * duration);
            }}
          >
            <svg viewBox={`0 0 ${result.motion.length} 30`} preserveAspectRatio="none" aria-hidden="true">
              <polyline
                points={result.motion.map((m, i) => `${i},${30 - (28 * m) / maxMotion}`).join(" ")}
                className="vid-motion"
              />
            </svg>
            <span className="vid-span" style={{ left: pct(start), width: pct(Math.max(0, end - start)) }} />
            {(timed ? disagree : check?.mismatches ?? []).map((b, i) => (
              <span key={i} className="vid-bad" style={{ left: pct(b.t0), width: `max(3px, ${pct(b.t1 - b.t0)})` }} />
            ))}
            {sorted.map((m) => (
              <i key={m.id} className={`vid-tick${m.confidence < unsure ? " is-unsure" : ""}`} style={{ left: pct(m.t) }} />
            ))}
            <span className="vid-head-line" style={{ left: pct(now) }} />
          </div>
          <div className="vid-marks">
            <button type="button" className="btn-quiet" onClick={() => setStart(now)}>
              Solve starts here
            </button>
            <button type="button" className="btn-quiet" onClick={() => setEnd(now)}>
              Solve ends here
            </button>
            <span>
              Solve time <strong>{Math.max(0, end - start).toFixed(2)} s</strong> ({fmtT(start)} to {fmtT(end)})
            </span>
          </div>
        </div>

        <div className="vid-right">
          <CubePlayer setup={setup} alg="" mask={mask} playKey="video" />
          <div className={`vid-badge ${verified ? "is-ok" : "is-off"}`} role="status">
            {check === null ? (
              "Checking…"
            ) : verified ? (
              <>
                <strong>Solved state verified.</strong> These moves solve the scramble.
              </>
            ) : (
              <>
                <strong>Not solved yet.</strong> These moves don&apos;t end with a solved cube.
              </>
            )}
          </div>
          {timed && (
            <p className="vid-note">
              Each move is timed from the video using the moves you typed
              {result.read_right ? `; ${Math.round(result.read_right * 100)}% of the stickers Cube Cam read fit them` : ""}.
              Dashed moves happened between two readings, so their time is estimated from when the picture moves.
            </p>
          )}
          {!timed && result.sure != null && result.sure >= SURE && (
            <p className="vid-note">
              Cube Cam is <strong>{Math.min(99, Math.round(result.sure * 100))}% sure</strong> that its guess got every move right.
            </p>
          )}
          {timed && lastLayer && <LastLayerNote ll={lastLayer} onSeek={(t) => { video.current?.pause(); seek(t); }} />}
          {timed && disagree.length > 0 && (
            <p className="vid-note">
              The video doesn&apos;t match your moves around{" "}
              <button type="button" className="link" onClick={() => { video.current?.pause(); seek(disagree[0].t0); }}>
                {fmtT(disagree[0].t0)}
              </button>{" "}
              (after move {disagree[0].move}){disagree.length > 1 ? `, and ${disagree.length - 1} more time${disagree.length > 2 ? "s" : ""} after that` : ""}.
              Look just before it for a typo; if the moves are right, a few frames were misread.
            </p>
          )}
          {jobId && (
            <button type="button" className="btn-quiet" onClick={() => void retime()} disabled={retiming} aria-busy={retiming}>
              {retiming ? "Timing…" : timed ? "Re-time from video" : "Time these moves from the video"}
            </button>
          )}
          {retimeError && <p className="errors">{retimeError}</p>}
          {/* moves that solve the cube are rarely off; single misread frames would raise a false alarm */}
          {!timed && !verified && firstBad !== null && (
            <p className="vid-note">
              The moves stop matching the video at{" "}
              <button type="button" className="link" onClick={() => { video.current?.pause(); seek(firstBad); }}>
                {fmtT(firstBad)}
              </button>
              . Look just before that point for a missing or wrong move.
            </p>
          )}
          {result.warnings.map((w, i) => (
            <p key={i} className="vid-note">
              {w}
            </p>
          ))}
          <button type="button" className="btn btn-solve btn-hot" onClick={analyze} disabled={!verified}>
            Analyze this solve
          </button>
          {!verified && <p className="vid-note">Analysis opens once the moves solve the cube.</p>}
        </div>
      </div>

      <section className="vid-moves" aria-labelledby="vid-moves-h">
        <div className="vid-moves-head">
          <h2 id="vid-moves-h">Moves ({sorted.length})</h2>
          <p className="vid-note">
            {lowConf > 0 ? `${lowConf} guessed with low confidence (dashed). ` : ""}Pick a move to jump to it.
          </p>
          <button type="button" className="btn-quiet" onClick={() => setText(text === null ? sorted.map((m) => `${m.move}@${m.t.toFixed(2)}`).join(" ") : null)}>
            {text === null ? "Edit as text" : "Back to the list"}
          </button>
        </div>

        {text === null ? (
          <ol className="vid-chips">
            {sorted.map((m) => (
              <li key={m.id}>
                <button
                  type="button"
                  className={`vid-chip${m.id === current ? " is-now" : ""}${m.id === sel ? " is-sel" : ""}${m.confidence < unsure ? " is-unsure" : ""}`}
                  aria-pressed={m.id === sel}
                  onClick={() => {
                    setSel(m.id);
                    setEntry(m.move);
                    video.current?.pause();
                    seek(m.t);
                  }}
                >
                  <span className="vid-chip-move">{m.move}</span>
                  <span className="vid-chip-t">{m.t.toFixed(2)}</span>
                </button>
              </li>
            ))}
          </ol>
        ) : (
          <div className="vid-text">
            <textarea value={text} onChange={(e) => setText(e.target.value)} rows={6} spellCheck={false} aria-label="Moves as text" />
            <button type="button" className="btn" onClick={applyText}>
              Use these moves
            </button>
          </div>
        )}

        <div className="vid-edit">
          <div className="vid-keypad" aria-label="Move keys">
            {KEYPAD.map((k) => (
              <button key={k} type="button" onClick={() => setEntry(k)}>
                {k}
              </button>
            ))}
            <button type="button" onClick={() => setEntry((e) => e.replace(/['2]+$/, "") + "'")}>
              ′
            </button>
            <button type="button" onClick={() => setEntry((e) => e.replace(/['2]+$/, "") + "2")}>
              2
            </button>
          </div>
          <label className="sr-only" htmlFor="vid-entry">
            Move
          </label>
          <input
            id="vid-entry"
            className="vid-entry"
            value={entry}
            onChange={(e) => setEntry(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && insert()}
            placeholder="R'"
            spellCheck={false}
            autoComplete="off"
            autoCapitalize="off"
          />
          <button type="button" className="btn" onClick={insert}>
            Insert at {fmtT(now)}
          </button>
          <button type="button" className="btn-quiet" onClick={replace} disabled={sel === null}>
            Replace picked
          </button>
          <button type="button" className="btn-quiet" onClick={remove} disabled={sel === null}>
            Delete picked
          </button>
        </div>
        {entryError && <p className="errors">{entryError}</p>}
      </section>
    </div>
  );
}

const pctFit = (x: number) => `${Math.round(x * 100)}%`;

function steps(o: LastLayerOption) {
  return [...o.oll, ...o.pll].map((s) => s.name).join(", then ");
}

/** What the algorithm list and the video say about the last layer. */
function LastLayerNote({ ll, onSeek }: { ll: LastLayer; onSeek: (t: number) => void }) {
  const b = ll.best;
  const at = (
    <button type="button" className="link" onClick={() => onSeek(ll.f2l_end_time)}>
      {fmtT(ll.f2l_end_time)}
    </button>
  );
  let body: ReactNode = null;
  if (ll.filled && b) {
    body = (
      <>
        <strong>Last layer filled in.</strong> You typed up to the end of F2L ({at}). Cube Cam worked out the cases and
        picked the way the video fits best: {steps(b)} ({b.move_count} moves, {pctFit(b.fit)} fit). It solves the cube.
        {ll.mode === "unclear"
          ? " The video doesn't show the last layer clearly, so this is a guess: type your OLL and PLL if you did them differently."
          : !ll.sure && ll.second
            ? ` The video can't clearly tell it from ${steps(ll.second)} (${pctFit(ll.second.fit)}), so check it, or type your OLL and PLL.`
            : ""}
      </>
    );
  } else if (ll.mode === "verified" && ll.typed_fit != null) {
    body = (
      <>
        <strong>Last layer checked twice.</strong> Your OLL and PLL solve the cube, and the video fits them (
        {pctFit(ll.typed_fit)}) better than any of the algorithm-list ways{b ? `, the closest being ${steps(b)} (${pctFit(b.fit)})` : ""}.
      </>
    );
  } else if (ll.mode === "mismatch" && b && ll.typed_fit != null) {
    body = (
      <>
        <strong>Check your last layer.</strong> Your OLL and PLL solve the cube, but the video fits {steps(b)} better (
        {pctFit(b.fit)} against {pctFit(ll.typed_fit)} for your moves). You may have typed a different algorithm from
        the one you did.
      </>
    );
  } else if (ll.mode === "suggest" && b) {
    body = (
      <>
        <strong>Your last layer doesn&apos;t solve the cube.</strong> From the end of F2L ({at}) the video fits {steps(b)}{" "}
        best: <code>{b.moves}</code>
      </>
    );
  } else if (ll.mode === "unclear" && ll.typed_fit != null) {
    body = <>The video doesn&apos;t show the last layer clearly enough to check your OLL and PLL against it.</>;
  }
  return body ? <p className="vid-note vid-ll">{body}</p> : null;
}

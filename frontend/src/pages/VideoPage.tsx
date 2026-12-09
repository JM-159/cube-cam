import type { ReactNode } from "react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, type LastLayer, type LastLayerOption, type VideoCheck, type VideoResult } from "../api";
import { CubePlayer } from "../components/CubePlayer";
import { fullMask } from "../cube";

type Move = { id: number; move: string; t: number; confidence: number };

const SPEEDS = [0.25, 0.5, 1];
/** below this a guessed move is shown as unsure (most right guesses sit near 0.3, lost ones at 0) */
const UNSURE = 0.1;
const KEYPAD = ["U", "D", "R", "L", "F", "B", "M", "r", "u", "x", "y", "z"];
const MOVE_RE = /^(?:[URFDLBMESxyz]|[URFDLB]w|[urfdlb])(?:2|'|2'|)$/;
let nextId = 1;

const fmtT = (t: number) => `${t.toFixed(2)} s`;

/** The video, its analysis and your edits, kept while you visit other pages (this tab only). */
const kept: {
  file: File | null;
  url: string | null;
  scramble: string;
  solution: string;
  jobId: string | null;
  result: VideoResult | null;
  edits: { moves: Move[]; start: number; end: number } | null;
  uploadId: string | null;
  marks: { start: number | null; end: number | null };
} = {
  file: null,
  url: null,
  scramble: "",
  solution: "",
  jobId: null,
  result: null,
  edits: null,
  uploadId: null,
  marks: { start: null, end: null },
};

type Prepared = { id: string; status: "uploading" | "preparing" | "ready" | "error"; progress: number; duration: number | null };

/** Typed moves without // comments. */
const stripComments = (text: string) =>
  text
    .split("\n")
    .map((l) => l.split("//")[0])
    .join(" ")
    .trim();

/** Hand the solve to the Analyze page (it reads this once on load). */
export const ANALYZE_HANDOFF = "cubecam.analyze";

export function VideoPage() {
  const [file, setFile] = useState<File | null>(kept.file);
  const [url, setUrl] = useState<string | null>(kept.url);
  const [scramble, setScramble] = useState(kept.scramble);
  const [solution, setSolution] = useState(kept.solution);
  const [errors, setErrors] = useState<string[]>([]);
  const [job, setJob] = useState<{ id: string; status: string; progress: number } | null>(null);
  const [result, setResult] = useState<VideoResult | null>(kept.result);
  const [prepared, setPrepared] = useState<Prepared | null>(
    kept.uploadId ? { id: kept.uploadId, status: "ready", progress: 1, duration: null } : null,
  );
  const [marks, setMarks] = useState(kept.marks);

  useEffect(() => {
    Object.assign(kept, { file, url, scramble, solution, result, marks });
    if (!result) kept.edits = null;
  }, [file, url, scramble, solution, result, marks]);

  // upload as soon as a video is chosen: the server makes a copy every browser can play
  const pick = async (f: File | undefined) => {
    if (!f) return;
    kept.edits = null;
    kept.uploadId = null;
    setFile(f);
    setUrl(null);
    setResult(null);
    setJob(null);
    setErrors([]);
    setMarks({ start: null, end: null });
    setPrepared({ id: "", status: "uploading", progress: 0, duration: null });
    try {
      const { id } = await api.prepareVideo(f);
      setPrepared({ id, status: "preparing", progress: 0, duration: null });
    } catch (e) {
      setPrepared(null);
      setErrors((e as ApiError).errors ?? [String(e)]);
    }
  };

  // wait for the playable copy
  useEffect(() => {
    if (!prepared || prepared.status !== "preparing") return;
    const t = window.setTimeout(async () => {
      try {
        const p = await api.preparedVideo(prepared.id);
        if (p.status === "error") {
          setErrors([p.error ?? "The video couldn't be prepared."]);
          setPrepared(null);
          return;
        }
        setPrepared({ id: p.id, status: p.status, progress: p.progress, duration: p.duration });
        if (p.status === "ready") {
          kept.uploadId = p.id;
          setUrl(api.preparedVideoUrl(p.id));
        }
      } catch (e) {
        setErrors((e as ApiError).errors ?? [String(e)]);
        setPrepared(null);
      }
    }, 600);
    return () => window.clearTimeout(t);
  }, [prepared]);

  const start = async () => {
    setErrors([]);
    if (!file && !kept.uploadId) return setErrors(["Choose a video of your solve first."]);
    if (!prepared || prepared.status !== "ready") return setErrors(["Wait until the video is ready, then mark the solve."]);
    if (!scramble.trim()) return setErrors(["Type the scramble you used, so Cube Cam knows where the solve starts."]);
    if (marks.start !== null && marks.end !== null && marks.end <= marks.start)
      return setErrors(["The solve has to end after it starts. Mark the start and end again."]);
    try {
      const { id } = await api.analyzePrepared(prepared.id, scramble, stripComments(solution), marks.start, marks.end);
      kept.jobId = id;
      setJob({ id, status: "queued", progress: 0 });
    } catch (e) {
      setErrors((e as ApiError).errors ?? [String(e)]);
    }
  };

  // poll the job
  useEffect(() => {
    if (!job || job.status === "done" || job.status === "error") return;
    const t = window.setTimeout(async () => {
      try {
        const j = await api.videoJob(job.id);
        setJob({ id: j.id, status: j.status, progress: j.progress });
        if (j.status === "error") setErrors([j.error ?? "The analysis failed."]);
        if (j.status === "done" && j.result) setResult(j.result);
      } catch (e) {
        setErrors((e as ApiError).errors ?? [String(e)]);
        setJob(null);
      }
    }, 700);
    return () => window.clearTimeout(t);
  }, [job]);

  if (result && url) {
    return <VideoEditor key={url} url={url} result={result} jobId={kept.jobId} onNew={() => { setResult(null); setJob(null); }} />;
  }

  const busy = !!job && job.status !== "error";
  return (
    <div className="video-page">
      <section className="input" aria-labelledby="vid-h">
        <h1 id="vid-h">Analyze a solve video</h1>
        <p className="lede">
          Upload a video of your solve with its scramble, and type the moves you did: Cube Cam times every move
          from the video, so you get real splits, turning speed and pauses. Leave the moves out and it makes a rough
          first guess instead.
        </p>
        <form
          className="an-form"
          onSubmit={(e) => {
            e.preventDefault();
            void start();
          }}
        >
          <label htmlFor="vid-file">Video</label>
          <input id="vid-file" type="file" accept="video/*,.mov" onChange={(e) => void pick(e.target.files?.[0])} disabled={busy} />
          <label htmlFor="vid-scramble">Scramble</label>
          <input
            id="vid-scramble"
            value={scramble}
            onChange={(e) => setScramble(e.target.value)}
            placeholder="D2 B' R2 U F2 L' B D' R U2"
            spellCheck={false}
            autoComplete="off"
            autoCapitalize="off"
            disabled={busy}
          />
          <label htmlFor="vid-solution">
            Your moves <span className="optional">(recommended)</span>
          </label>
          <textarea
            id="vid-solution"
            value={solution}
            onChange={(e) => setSolution(e.target.value)}
            rows={6}
            spellCheck={false}
            placeholder={"z2 B U' R' U R' F L  // cross\nU L' U U L  // F2L 1\n…"}
            disabled={busy}
          />
          <div className="row-actions">
            <button type="submit" className="btn btn-hot" disabled={busy} aria-busy={busy}>
              {busy ? "Analyzing…" : "Analyze video"}
            </button>
          </div>
        </form>
        {job && busy && (
          <div className="vid-progress" role="status">
            <div className="vid-bar">
              <i style={{ width: `${Math.round(job.progress * 100)}%` }} />
            </div>
            <p>
              {job.status === "tracking"
                ? solution.trim() ? "Timing your moves…" : "Working out the moves…"
                : job.status === "queued"
                  ? "Uploading…"
                  : `Reading the video… ${Math.round(job.progress * 100)}%`}
            </p>
          </div>
        )}
        {errors.length > 0 && (
          <div className="errors" role="alert">
            {errors.map((e, i) => (
              <p key={i}>{e}</p>
            ))}
          </div>
        )}
        <details className="howto" open>
          <summary>How to film a solve Cube Cam can read</summary>
          <ul>
            <li>Camera still, straight in front of you, a little above the cube. The face towards you is what gets read.</li>
            <li>Scramble with white on top and green in front, as the scramble is written.</li>
            <li>Even light, no shine on the stickers, and the cube large in the picture.</li>
            <li>Hold still for a moment before and after the solve; short pauses help the reading.</li>
            <li>Send the original file (from WhatsApp, as a Document) so it isn&apos;t shrunk. Any phone video works: Cube Cam makes a copy your browser can play.</li>
          </ul>
          <p className="note">
            The video goes to the Cube Cam server on this computer. The original is deleted once the playable copy is
            made; the copy is deleted when the server restarts or after 20 newer videos.
          </p>
        </details>
      </section>
      <div className="output">
        {url && prepared?.status === "ready" ? (
          <SolveMarker url={url} marks={marks} onMarks={setMarks} disabled={busy} />
        ) : prepared && (prepared.status === "uploading" || prepared.status === "preparing") ? (
          <div className="vid-progress" role="status">
            <div className="vid-bar">
              <i style={{ width: `${Math.round(prepared.progress * 100)}%` }} />
            </div>
            <p>
              {prepared.status === "uploading"
                ? "Uploading the video…"
                : `Making a copy your browser can play… ${Math.round(prepared.progress * 100)}%`}
            </p>
          </div>
        ) : (
          <div className="empty">
            <h2>No video yet</h2>
            <p>Choose a video of one solve. Then mark where your first turn starts and where the cube is solved.</p>
          </div>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------------------

/** Play the video and mark the solve: where the first turn starts and where the cube is solved. */
function SolveMarker({
  url,
  marks,
  onMarks,
  disabled,
}: {
  url: string;
  marks: { start: number | null; end: number | null };
  onMarks: (m: { start: number | null; end: number | null }) => void;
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
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
        onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)}
        onSeeked={(e) => setNow(e.currentTarget.currentTime)}
        onError={() => setFailed(true)}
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

function VideoEditor({ url, result, jobId, onNew }: { url: string; result: VideoResult; jobId: string | null; onNew: () => void }) {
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
    const parts: string[] = [];
    const s0 = Math.min(start, ...sorted.filter((m) => !/^[xyz]/.test(m.move)).map((m) => m.t));
    for (const m of sorted) {
      if (/^[xyz]/.test(m.move) && m.t < s0) parts.push(m.move);
      else parts.push(`${m.move}@${Math.max(0, m.t - s0).toFixed(2)}`);
    }
    sessionStorage.setItem(
      ANALYZE_HANDOFF,
      JSON.stringify({ scramble: result.scramble, solution: parts.join(" "), total: Math.max(0.01, end - s0).toFixed(2) }),
    );
    window.location.hash = "#/analyze";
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

  const lowConf = sorted.filter((m) => m.confidence < UNSURE).length;
  const verified = check?.solved;
  const firstBad = check?.first_mismatch ?? null;
  const pct = (t: number) => `${(100 * t) / duration}%`;
  const maxMotion = Math.max(1, ...result.motion);

  return (
    <div className="vid-editor">
      <header className="vid-head">
        <div>
          <h1>Check your moves</h1>
          <p className="lede">
            Play or step through the video. The 3D cube shows the moves so far; fix any move that doesn&apos;t
            match what you did.
          </p>
        </div>
        <button type="button" className="btn-quiet" onClick={onNew}>
          Another video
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
              <i key={m.id} className={`vid-tick${m.confidence < UNSURE ? " is-unsure" : ""}`} style={{ left: pct(m.t) }} />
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
          {!timed && firstBad !== null && (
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
                  className={`vid-chip${m.id === current ? " is-now" : ""}${m.id === sel ? " is-sel" : ""}${m.confidence < UNSURE ? " is-unsure" : ""}`}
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

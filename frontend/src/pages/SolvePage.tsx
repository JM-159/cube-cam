import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, type Analysis, type CfopSolution, type OptimalSolution, type ScanResult } from "../api";
import { AnalysisReport } from "../components/AnalysisReport";
import { CubeNet, Palette } from "../components/CubeNet";
import { CubePlayer } from "../components/CubePlayer";
import { CubeScanner } from "../components/CubeScanner";
import { SolutionPanel } from "../components/SolutionPanel";
import { COLOR_NAME, COLORS, EMPTY, SOLVED, countColors, fullMask, setSticker, type Color } from "../cube";
import { ANALYZE_HANDOFF, VideoDrop, VideoEditor, useVideo } from "./VideoPage";

type Cross = Color | "best";
type Source = "typed" | "scan" | "net";
type Results =
  | { kind: "solve"; cfop: CfopSolution | null; optimal: OptimalSolution | null; optimalNote: string | null; facelets: string }
  | {
      kind: "analysis";
      report: Analysis;
      made: { scr: string; sol: string; t: number | null; source: "typed" | "video" };
      /** its place in the history, once saved */
      savedId: number | null;
      /** saved just now, so it can be taken out again here */
      justSaved: boolean;
      fromVideo: boolean;
    };

type Made = Extract<Results, { kind: "analysis" }>["made"];

const FULL = fullMask();

/** What you typed, kept while you visit other pages (this tab only). */
const kept = { scramble: "", solution: "", total: "", cross: "W" as Cross, movesOpen: false };

/** The saved solve of each read video (by its job), so fixing its moves corrects that one instead of adding another. */
const savedFromVideo = new Map<string, number>();
/** The example solve isn't yours, so it stays out of the history. */
let exampleMoves: string | null = null;

const errorsOf = (e: unknown) => (e as ApiError).errors ?? [String(e)];

/**
 * One page for a cube: upload a solve video, type or scan the scramble, see it on the live cube,
 * then solve it or analyze your own solve.
 */
export function SolvePage() {
  const v = useVideo();

  // ---- the cube --------------------------------------------------------------------------
  const [scramble, setScramble] = useState(kept.scramble);
  const [facelets, setFacelets] = useState(SOLVED);
  /** moves that make the cube from solved, for the 3D view; null while there's no real cube */
  const [setup, setSetup] = useState<string | null>("");
  const [source, setSource] = useState<Source>("typed");
  const [scrambleError, setScrambleError] = useState<string | null>(null);
  const [cubeErrors, setCubeErrors] = useState<string[]>([]);
  const [bad, setBad] = useState<Set<number>>(new Set());
  const [check, setCheck] = useState<Set<number>>(new Set());
  const [netOpen, setNetOpen] = useState(false);
  const [paint, setPaint] = useState<Color>("W");
  const [scanning, setScanning] = useState(false);
  const [rolling, setRolling] = useState(false);
  const scanBtn = useRef<HTMLButtonElement>(null);
  const request = useRef(0);
  const timer = useRef<number | undefined>(undefined);

  // ---- your solve -------------------------------------------------------------------------
  const [cross, setCross] = useState<Cross>(kept.cross);
  const [solution, setSolution] = useState(kept.solution);
  const [total, setTotal] = useState(kept.total);
  const [movesWanted, setMovesWanted] = useState(kept.movesOpen);
  const [note, setNote] = useState<string | null>(null);

  // ---- results ----------------------------------------------------------------------------
  const [busy, setBusy] = useState(false);
  const [errors, setErrors] = useState<string[]>([]);
  const [results, setResults] = useState<Results | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  /** moves taken out of the history again: not saved by themselves after that */
  const unwanted = useRef<string | null>(null);
  const resultsRef = useRef<HTMLElement>(null);

  useEffect(() => {
    Object.assign(kept, { scramble, solution, total, cross, movesOpen: movesWanted });
  }, [scramble, solution, total, cross, movesWanted]);

  const counts = useMemo(() => countColors(facelets), [facelets]);
  const empty = counts["?"] ?? 0;
  const movesOpen = movesWanted || v.ready || source === "scan";
  const showEditor = !!(v.result && v.url) && results === null;

  // bring new results into view
  const reveal = () =>
    window.setTimeout(() => {
      const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      resultsRef.current?.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "start" });
    }, 60);

  // a newly read video replaces older results
  useEffect(() => {
    if (v.result) {
      setResults(null);
      reveal();
    }
  }, [v.result]);

  /** Show a scramble on the cube. */
  const loadScramble = async (text: string) => {
    const n = ++request.current;
    setSource("typed");
    setBad(new Set());
    setCheck(new Set());
    setCubeErrors([]);
    if (!text.trim()) {
      setFacelets(SOLVED);
      setSetup("");
      setScrambleError(null);
      return;
    }
    try {
      const r = await api.fromScramble(text);
      if (n !== request.current) return;
      setFacelets(r.facelets);
      setSetup(r.scramble);
      setScrambleError(null);
      setNetOpen(false);
    } catch (e) {
      if (n !== request.current) return;
      setScrambleError(errorsOf(e).join(" "));
    }
  };

  const typeScramble = (text: string) => {
    setScramble(text);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void loadScramble(text), 350);
  };

  // the scramble kept from an earlier visit
  useEffect(() => {
    if (kept.scramble) void loadScramble(kept.scramble);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /** A cube from the scanner or the net: check it, then work out moves that make it, for the 3D view. */
  const loadFacelets = async (f: string, from: Source) => {
    const n = ++request.current;
    setFacelets(f);
    setSource(from);
    setScrambleError(null);
    setSetup(null);
    if (f.includes("?")) {
      setCubeErrors([]);
      setBad(new Set());
      return;
    }
    try {
      const ok = await api.validate(f);
      if (n !== request.current) return;
      if (!ok.valid) {
        setCubeErrors(ok.errors);
        setBad(new Set(ok.bad_stickers));
        setNetOpen(true);
        return;
      }
      const c = await api.solveCfop(f, "W");
      if (n !== request.current) return;
      setCubeErrors([]);
      setBad(new Set());
      setSetup(c.setup);
      setScramble(c.setup);
    } catch (e) {
      if (n !== request.current) return;
      setCubeErrors(errorsOf(e));
      setBad(new Set((e as ApiError).badStickers ?? []));
      setNetOpen(true);
    }
  };

  const paintSticker = (i: number, c: Color) => {
    const next = setSticker(facelets, i, c);
    const rest = new Set(check);
    rest.delete(i);
    setCheck(rest);
    setScramble("");
    setFacelets(next);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void loadFacelets(next, "net"), 400);
  };

  const fillNet = (f: string) => {
    window.clearTimeout(timer.current);
    setCheck(new Set());
    setScramble("");
    if (f === SOLVED) {
      ++request.current;
      setFacelets(SOLVED);
      setSource("typed");
      setSetup("");
      setCubeErrors([]);
      setBad(new Set());
    } else void loadFacelets(f, "net");
  };

  const endScan = () => {
    setScanning(false);
    setTimeout(() => scanBtn.current?.focus(), 0);
  };

  const applyScan = (r: ScanResult) => {
    // faces not scanned keep their centre so they can be filled on the net
    const next = r.facelets
      .split("")
      .map((c, i) => (c === "?" ? EMPTY[i] : c))
      .join("");
    endScan();
    window.clearTimeout(timer.current);
    setCheck(new Set(r.uncertain));
    if (!r.complete || r.valid === false) {
      ++request.current;
      setFacelets(next);
      setSource("scan");
      setSetup(null);
      setScramble("");
      setCubeErrors(r.complete ? r.errors : []);
      setBad(new Set(r.complete ? r.bad_stickers : []));
      setNetOpen(true);
    } else {
      setNetOpen(false);
      void loadFacelets(next, "scan");
    }
  };

  const randomScramble = async () => {
    setRolling(true);
    try {
      const r = await api.randomScramble();
      window.clearTimeout(timer.current);
      setScramble(r.scramble);
      await loadScramble(r.scramble);
    } catch (e) {
      setErrors(errorsOf(e));
    } finally {
      setRolling(false);
    }
  };

  // ---- actions ----------------------------------------------------------------------------
  const solve = async () => {
    setBusy(true);
    setErrors([]);
    try {
      const [c, o] = await Promise.allSettled([api.solveCfop(facelets, cross), api.solveOptimal(facelets)]);
      if (c.status === "rejected") throw c.reason;
      setResults({
        kind: "solve",
        cfop: c.value,
        optimal: o.status === "fulfilled" ? o.value : null,
        optimalNote: o.status === "fulfilled" ? null : errorsOf(o.reason).join(" ") || "The shortest solution isn't available right now.",
        facelets,
      });
      reveal();
    } catch (e) {
      setErrors(errorsOf(e));
      setBad(new Set((e as ApiError).badStickers ?? []));
    } finally {
      setBusy(false);
    }
  };

  const analyze = async (
    scr: string,
    sol: string,
    tot: string,
    from: "typed" | "video" = "typed",
    already: number | null = null,
    fromVideo = false,
    /** the saved solve this one corrects */
    replace: number | null = null,
  ) => {
    setErrors([]);
    if (!scr.trim() || !sol.trim()) {
      setErrors(["Fill in the scramble and the moves of your solve."]);
      return;
    }
    const t = tot.trim() ? Number(tot.replace(",", ".")) : null;
    if (t !== null && !(t > 0)) {
      setErrors(["The solve time must be a number of seconds, like 14.82."]);
      return;
    }
    setBusy(true);
    setSaveError(null);
    try {
      const report = await api.analyze(scr, sol, t);
      const made: Made = { scr, sol, t, source: from };
      setResults({ kind: "analysis", report, made, savedId: already, justSaved: false, fromVideo });
      if (replace === null) reveal();
      if (report.summary.solved && already === null && sol !== exampleMoves && sol !== unwanted.current) {
        const job = fromVideo ? v.jobId : null;
        void save(made, replace ?? (job ? (savedFromVideo.get(job) ?? null) : null), job);
      }
    } catch (e) {
      setErrors(errorsOf(e));
    } finally {
      setBusy(false);
    }
  };

  /** Every analyzed solve that ends solved goes in the history. */
  const save = async (made: Made, replace: number | null = null, job: string | null = null) => {
    setSaving(true);
    setSaveError(null);
    try {
      const saved = await api.saveSolve(made.scr, made.sol, made.t, made.source, replace);
      if (job) savedFromVideo.set(job, saved.id);
      setResults((r) => (r?.kind === "analysis" && r.made === made ? { ...r, savedId: saved.id, justSaved: saved.saved === "new" } : r));
    } catch (e) {
      setSaveError(errorsOf(e).join(" "));
    } finally {
      setSaving(false);
    }
  };

  /** Take the solve that was just saved out of the history again. */
  const unsave = async () => {
    if (results?.kind !== "analysis" || results.savedId === null) return;
    const { made, savedId } = results;
    setSaving(true);
    setSaveError(null);
    try {
      await api.deleteSolve(savedId);
      unwanted.current = made.sol;
      for (const [job, id] of savedFromVideo) if (id === savedId) savedFromVideo.delete(job);
      setResults((r) => (r?.kind === "analysis" && r.made === made ? { ...r, savedId: null, justSaved: false } : r));
    } catch (e) {
      setSaveError(errorsOf(e).join(" "));
    } finally {
      setSaving(false);
    }
  };

  /** The solve time of an analyzed solve that had none: it gives the turns per second. */
  const addTime = (t: string) => {
    if (results?.kind !== "analysis") return;
    const { made, savedId, fromVideo } = results;
    setTotal(t);
    void analyze(made.scr, made.sol, t, made.source, null, fromVideo, savedId);
  };

  /** Fill everything in from a handed-over or example solve, then analyze it. */
  const loadSolve = (h: { scramble: string; solution: string; total: string; savedId?: number; note?: string | null }) => {
    window.clearTimeout(timer.current);
    setScramble(h.scramble);
    void loadScramble(h.scramble);
    setSolution(h.solution);
    setTotal(h.total);
    setMovesWanted(true);
    setNote(h.note ?? null);
    void analyze(h.scramble, h.solution, h.total, "typed", h.savedId ?? null);
  };

  const loadExample = async () => {
    try {
      const ex = await api.example();
      exampleMoves = ex.solution;
      loadSolve({ scramble: ex.scramble, solution: ex.solution, total: String(ex.total_time), note: ex.note });
    } catch (e) {
      setErrors(errorsOf(e));
    }
  };

  // a saved solve opened from the history
  useEffect(() => {
    const raw = sessionStorage.getItem(ANALYZE_HANDOFF);
    if (!raw) return;
    sessionStorage.removeItem(ANALYZE_HANDOFF);
    try {
      loadSolve(JSON.parse(raw));
    } catch {
      /* ignore a broken hand-over */
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ---- the one main action ----------------------------------------------------------------
  // moves typed next to a video are always timed by the video first
  const mode: "video" | "analyze" | "solve" =
    v.ready && (!v.result || (solution.trim() && !v.answers(setup ?? "", solution))) ? "video" : solution.trim() ? "analyze" : "solve";
  const cubeReady = setup !== null && !scrambleError;
  const working = busy || v.working;
  const act = () => {
    if (working || setup === null) return;
    if (mode === "video") void v.analyze(setup, solution);
    else if (mode === "analyze") {
      const timed = v.ready ? v.timedSolve() : null;
      if (timed) void analyze(timed.scramble, timed.solution, timed.total, "video", null, true);
      else void analyze(setup, solution, total);
    }
    else void solve();
  };
  const actLabel = working
    ? mode === "solve"
      ? "Solving…"
      : "Analyzing…"
    : setup === null
      ? empty > 0
        ? `${empty} sticker${empty > 1 ? "s" : ""} to fill`
        : "Fix the stickers first"
      : mode === "video"
        ? "Analyze video"
        : mode === "analyze"
          ? "Analyze my solve"
          : "Solve";
  // one coral thing on the screen: an analysis or the video editor brings its own
  const hot = !(results?.kind === "analysis" || showEditor);

  const stale = results?.kind === "solve" && results.facelets !== facelets;
  const caption =
    setup === null
      ? empty > 0
        ? `Fill in ${empty} more sticker${empty > 1 ? "s" : ""}, or scan the missing faces.`
        : "These colours don't make a real cube yet. Fix the marked stickers."
      : source === "scan"
        ? "From your scan. Drag to turn it."
        : source === "net"
          ? "From the stickers you painted. Drag to turn it."
          : setup
            ? `Scrambled with ${setup.split(/\s+/).filter(Boolean).length} moves. Drag to turn it.`
            : "Solved. Type a scramble or roll a random one to mix it.";

  return (
    <div className="solve-page">
      <header className="page-head">
        <h1>Your cube</h1>
        <p className="lede">Type a scramble, scan your cube or upload a video of your solve. Then solve it, or get feedback on yours.</p>
      </header>

      <div className="bench">
        <section className="bench-video" aria-label="Solve video">
          <VideoDrop v={v} />
          {v.errors.length > 0 && (
            <div className="errors" role="alert">
              {v.errors.map((e, i) => (
                <p key={i}>{e}</p>
              ))}
            </div>
          )}
        </section>

        <form
          className="bench-scramble scramble"
          onSubmit={(e) => {
            e.preventDefault();
            window.clearTimeout(timer.current);
            void loadScramble(scramble);
          }}
        >
          <label htmlFor="scramble">Scramble</label>
          <div className="scramble-row">
            <input
              id="scramble"
              value={scramble}
              onChange={(e) => typeScramble(e.target.value)}
              placeholder="R U R' U' F2 D L2 B'"
              spellCheck={false}
              autoComplete="off"
              autoCapitalize="off"
              aria-invalid={!!scrambleError}
              aria-describedby={scrambleError ? "scramble-error" : undefined}
            />
            <div className="scramble-tools">
              <button type="button" className="btn-quiet" onClick={() => void randomScramble()} disabled={rolling || working} aria-busy={rolling}>
                Random
              </button>
              <button ref={scanBtn} type="button" className="btn-quiet" onClick={() => setScanning(true)} disabled={working}>
                Scan cube
              </button>
            </div>
          </div>
          {scrambleError ? (
            <p id="scramble-error" className="field-error">
              {scrambleError}
            </p>
          ) : (
            source !== "typed" &&
            setup && <p className="field-help">Worked out from your {source === "scan" ? "scan" : "stickers"}.</p>
          )}
        </form>

        <aside className="bench-cube" aria-label="Your cube">
          <div className="cube-card">
            <div className="cube-head">
              <h2>{netOpen ? "Stickers" : "Live cube"}</h2>
              <button type="button" className="btn-quiet btn-small" onClick={() => setNetOpen(!netOpen)} aria-expanded={netOpen}>
                {netOpen ? "Show 3D cube" : "Edit stickers"}
              </button>
            </div>
            {netOpen ? (
              <div className="cube-net">
                <p className="field-help">
                  Hold the cube with white on top and green facing you. Click a sticker to paint it, or focus one and type{" "}
                  <span className="keys">W Y G B R O</span>.
                </p>
                <CubeNet facelets={facelets} paint={paint} bad={bad} check={check} onPick={setPaint} onPaint={paintSticker} />
                {check.size > 0 && (
                  <p className="check-note">
                    <span className="check-mark" aria-hidden="true" />
                    {check.size} sticker{check.size > 1 ? "s are" : " is"} marked to check against your cube. Painting a sticker clears its mark.
                  </p>
                )}
                <Palette paint={paint} counts={counts} onPick={setPaint} />
                <div className="row-actions">
                  <button type="button" className="btn-quiet btn-small" onClick={() => fillNet(EMPTY)}>
                    Clear stickers
                  </button>
                  <button type="button" className="btn-quiet btn-small" onClick={() => fillNet(SOLVED)}>
                    Fill solved cube
                  </button>
                </div>
              </div>
            ) : setup !== null ? (
              <div className="cube-live">
                <CubePlayer setup={setup} alg="" mask={FULL} playKey="live" controls={false} />
              </div>
            ) : (
              <div className="cube-missing">
                <p>The 3D cube shows once every sticker is filled in and the colours make a real cube.</p>
                <button type="button" className="btn-quiet" onClick={() => setNetOpen(true)}>
                  Edit stickers
                </button>
              </div>
            )}
            {cubeErrors.length > 0 ? (
              <div className="errors" role="alert">
                {cubeErrors.map((e, i) => (
                  <p key={i}>{e}</p>
                ))}
              </div>
            ) : (
              !scrambleError && <p className="cube-caption">{caption}</p>
            )}
          </div>
        </aside>

        <fieldset className="bench-cross cross-pick">
          <legend>Cross colour</legend>
          <div className="cross-options">
            {COLORS.map((c) => (
              <label key={c} className="cross-opt" title={COLOR_NAME[c]}>
                <input type="radio" name="cross" value={c} checked={cross === c} onChange={() => setCross(c)} />
                <span className={`cross-chip c-${c}`} aria-hidden="true" />
                <span className="sr-only">{COLOR_NAME[c]}</span>
              </label>
            ))}
            <label className="cross-opt is-best">
              <input type="radio" name="cross" value="best" checked={cross === "best"} onChange={() => setCross("best")} />
              <span>Best</span>
            </label>
          </div>
        </fieldset>

        {movesOpen ? (
          <div className="bench-moves an-form">
            <div className="moves-head">
              <label htmlFor="moves">
                Your moves <span className="optional">{v.ready ? "(recommended)" : "(times like R@0.52 add speed and pauses)"}</span>
              </label>
              {movesWanted && !v.ready && source === "typed" && (
                <button
                  type="button"
                  className="link"
                  onClick={() => {
                    setMovesWanted(false);
                    setSolution("");
                    setTotal("");
                    setNote(null);
                  }}
                >
                  Hide
                </button>
              )}
            </div>
            <textarea
              id="moves"
              value={solution}
              onChange={(e) => setSolution(e.target.value)}
              rows={v.ready ? 4 : 5}
              spellCheck={false}
              disabled={v.working}
              placeholder={"x2  // inspection\nR@0.35 D'@0.56 F@0.80  // cross\ny R@1.95 U@2.20 R'@2.45  // F2L\n…"}
            />
            {!v.ready && (
              <div className="moves-foot">
                <label htmlFor="time">
                  Solve time <span className="optional">(seconds, gives your turns per second)</span>
                </label>
                <input id="time" className="an-time" inputMode="decimal" value={total} onChange={(e) => setTotal(e.target.value)} placeholder="14.82" />
                <button type="button" className="link" onClick={() => void loadExample()} disabled={working}>
                  Load an example solve
                </button>
              </div>
            )}
            {note && <p className="note">{note}</p>}
            <details className="howto">
              <summary>How to write your moves</summary>
              <ul>
                <li>Moves as usual: R U R&apos; U2, wide moves r or Rw, slices M E S, rotations x y z.</li>
                <li>
                  Add the time of each turn with @, in seconds from the start of the timer: <code>R@0.52</code>. Smart-cube
                  exports in milliseconds (<code>R@520</code>) work too.
                </li>
                <li>Without times you still get the steps, move counts and better ways, but no speed or pauses.</li>
                <li>Anything after <code>//</code> on a line is a comment.</li>
              </ul>
            </details>
          </div>
        ) : (
          <p className="bench-moves add-moves">
            Solved it yourself?{" "}
            <button type="button" className="link" onClick={() => setMovesWanted(true)}>
              Add your moves
            </button>{" "}
            to get feedback on your solve.
          </p>
        )}

        <div className="bench-action">
          <button
            type="button"
            className={`btn btn-solve${hot ? " btn-hot" : ""}`}
            onClick={act}
            disabled={working || !cubeReady}
            aria-busy={working}
          >
            {actLabel}
          </button>
          {v.working && (
            <div className="vid-progress" role="status">
              <div className="vid-bar">
                <i style={{ width: `${Math.round((v.job?.progress ?? 0) * 100)}%` }} />
              </div>
              <p>{v.progressText}</p>
            </div>
          )}
          {errors.length > 0 && (
            <div className="errors" role="alert">
              {errors.map((e, i) => (
                <p key={i}>{e}</p>
              ))}
            </div>
          )}
        </div>
      </div>

      {scanning && <CubeScanner onUse={applyScan} onClose={endScan} />}

      {(results || showEditor) && (
        <section
          className="results"
          ref={resultsRef}
          aria-labelledby={results ? "results-h" : undefined}
          aria-label={results ? undefined : "Check your moves"}
        >
          {results?.kind === "solve" && (
            <>
              <div className="results-head">
                <h2 id="results-h">Solution</h2>
                {stale && <p className="note">The cube changed since this solution. Press Solve again.</p>}
              </div>
              <SolutionPanel key={results.facelets} cfop={results.cfop} optimal={results.optimal} optimalNote={results.optimalNote} />
            </>
          )}

          {results?.kind === "analysis" && (
            <>
              <div className="results-head">
                <h2 id="results-h">Your solve</h2>
                {results.fromVideo && (
                  <button type="button" className="btn-quiet" onClick={() => setResults(null)}>
                    Back to the video moves
                  </button>
                )}
              </div>
              {results.report.summary.solved && (
                <div className="save-bar">
                  {results.savedId ? (
                    <>
                      <p className="done-note" role="status">
                        <span>
                          Saved in your <a href="#/history">solve history</a>.
                        </span>
                      </p>
                      {results.justSaved && (
                        <button type="button" className="btn-quiet btn-small" onClick={() => void unsave()} disabled={saving || busy} aria-busy={saving}>
                          {saving ? "Removing…" : "Don't keep it"}
                        </button>
                      )}
                    </>
                  ) : saving ? (
                    <p role="status">Saving to your solve history…</p>
                  ) : (
                    <>
                      <button
                        type="button"
                        className="btn"
                        onClick={() => {
                          unwanted.current = null;
                          void save(results.made, null, results.fromVideo ? v.jobId : null);
                        }}
                        disabled={busy}
                      >
                        Save to history
                      </button>
                      <p>
                        {results.made.sol === exampleMoves
                          ? "The example solve isn't yours, so it isn't saved by itself."
                          : "This solve isn't in your history."}
                      </p>
                    </>
                  )}
                  {saveError && <p role="alert">{saveError}</p>}
                </div>
              )}
              <AnalysisReport key={results.report.moves.join(" ") + results.report.scramble} a={results.report} onTime={addTime} busy={busy} />
            </>
          )}

          {results === null && v.result && v.url && (
            <VideoEditor
              key={v.url}
              url={v.url}
              result={v.result}
              jobId={v.jobId}
              onNew={v.clear}
              onAnalyze={(scr, sol, tot) => void analyze(scr, sol, tot, "video", null, true)}
            />
          )}
        </section>
      )}
    </div>
  );
}

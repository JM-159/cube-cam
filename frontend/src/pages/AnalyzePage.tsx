import { useEffect, useState } from "react";
import { ApiError, api, type Analysis } from "../api";
import { AnalysisReport } from "../components/AnalysisReport";
import { ANALYZE_HANDOFF } from "./VideoPage";

export function AnalyzePage() {
  const [scramble, setScramble] = useState("");
  const [solution, setSolution] = useState("");
  const [total, setTotal] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [errors, setErrors] = useState<string[]>([]);
  const [report, setReport] = useState<Analysis | null>(null);
  // what the shown report was made from, for saving it
  const [made, setMade] = useState<{ scr: string; sol: string; t: number | null; source: "typed" | "video" } | null>(null);
  const [savedId, setSavedId] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const run = async (scr = scramble, sol = solution, tot = total, source: "typed" | "video" = "typed", already: number | null = null) => {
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
      setReport(await api.analyze(scr, sol, t));
      setMade({ scr, sol, t, source });
      setSavedId(already);
    } catch (e) {
      setErrors((e as ApiError).errors ?? [String(e)]);
      setReport(null);
      setMade(null);
    } finally {
      setBusy(false);
    }
  };

  const save = async () => {
    if (!made) return;
    setSaving(true);
    setSaveError(null);
    try {
      setSavedId((await api.saveSolve(made.scr, made.sol, made.t, made.source)).id);
    } catch (e) {
      setSaveError(((e as ApiError).errors ?? [String(e)]).join(" "));
    } finally {
      setSaving(false);
    }
  };

  // a solve handed over from the video page or opened from the history
  useEffect(() => {
    const raw = sessionStorage.getItem(ANALYZE_HANDOFF);
    if (!raw) return;
    sessionStorage.removeItem(ANALYZE_HANDOFF);
    try {
      const h = JSON.parse(raw) as { scramble: string; solution: string; total: string; savedId?: number; note?: string };
      setScramble(h.scramble);
      setSolution(h.solution);
      setTotal(h.total);
      setNote(h.note ?? "From your solve video. Times are from the start of the solve.");
      void run(h.scramble, h.solution, h.total, h.savedId ? "typed" : "video", h.savedId ?? null);
    } catch {
      /* ignore a broken hand-over */
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadExample = async () => {
    try {
      const ex = await api.example();
      setScramble(ex.scramble);
      setSolution(ex.solution);
      setTotal(String(ex.total_time));
      setNote(ex.note);
      await run(ex.scramble, ex.solution, String(ex.total_time));
    } catch (e) {
      setErrors((e as ApiError).errors ?? [String(e)]);
    }
  };

  return (
    <div className="analyze">
      <section className="input" aria-labelledby="an-h">
        <h1 id="an-h">Analyze a solve</h1>
        <p className="lede">
          Paste the scramble and the moves you did. Cube Cam finds your cross, pairs, OLL and PLL, checks a better way
          for each step and tells you what to practise.
        </p>
        <form
          className="an-form"
          onSubmit={(e) => {
            e.preventDefault();
            setNote(null);
            void run();
          }}
        >
          <label htmlFor="an-scramble">Scramble</label>
          <input
            id="an-scramble"
            value={scramble}
            onChange={(e) => setScramble(e.target.value)}
            placeholder="D2 B' R2 U F2 L' B D' R U2"
            spellCheck={false}
            autoComplete="off"
            autoCapitalize="off"
          />
          <label htmlFor="an-solution">Your moves</label>
          <textarea
            id="an-solution"
            value={solution}
            onChange={(e) => setSolution(e.target.value)}
            rows={9}
            spellCheck={false}
            placeholder={"x2  // inspection\nR@0.35 D'@0.56 F@0.80  // cross\ny R@1.95 U@2.20 R'@2.45  // F2L\n…"}
          />
          <label htmlFor="an-time">
            Solve time <span className="optional">(seconds, optional)</span>
          </label>
          <input
            id="an-time"
            className="an-time"
            inputMode="decimal"
            value={total}
            onChange={(e) => setTotal(e.target.value)}
            placeholder="14.82"
          />
          <div className="row-actions">
            <button type="submit" className={`btn${report ? "" : " btn-hot"}`} disabled={busy} aria-busy={busy}>
              {busy ? "Analyzing…" : "Analyze"}
            </button>
            <button type="button" className="btn-quiet" onClick={() => void loadExample()} disabled={busy}>
              Load an example solve
            </button>
          </div>
        </form>
        {note && <p className="note">{note}</p>}
        {errors.length > 0 && (
          <div className="errors" role="alert">
            {errors.map((e, i) => (
              <p key={i}>{e}</p>
            ))}
          </div>
        )}
        <details className="howto">
          <summary>How to write your moves</summary>
          <ul>
            <li>Moves as usual: R U R' U2, wide moves r or Rw, slices M E S, rotations x y z.</li>
            <li>
              Add the time of each turn with @, in seconds from the start of the timer: <code>R@0.52</code>. Smart-cube
              exports in milliseconds (<code>R@520</code>) work too.
            </li>
            <li>Without times you still get the steps, move counts and better ways, but no speed or pauses.</li>
            <li>
              Anything after <code>//</code> on a line is a comment. Cube Cam finds the steps by itself, so your labels
              don't have to be right.
            </li>
          </ul>
        </details>
      </section>

      <div className="output">
        {report ? (
          <>
            {report.summary.solved && (
              <div className="save-bar">
                {savedId ? (
                  <p className="done-note" role="status">
                    <span>
                      Saved in your <a href="#/history">solve history</a>.
                    </span>
                  </p>
                ) : (
                  <>
                    <button type="button" className="btn" onClick={() => void save()} disabled={saving || busy} aria-busy={saving}>
                      {saving ? "Saving…" : "Save to history"}
                    </button>
                    <p>Keeps this solve on this computer so you can follow your progress.</p>
                  </>
                )}
                {saveError && <p role="alert">{saveError}</p>}
              </div>
            )}
            <AnalysisReport key={report.moves.join(" ") + report.scramble} a={report} />
          </>
        ) : (
          <div className="empty">
            <h2>No solve analyzed yet</h2>
            <p>Paste a solve, or load the example to see what the report looks like.</p>
            <button type="button" className="btn" onClick={() => void loadExample()} disabled={busy}>
              Load an example solve
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

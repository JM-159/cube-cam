import { useMemo, useRef, useState } from "react";
import { ApiError, api, type CfopSolution, type OptimalSolution, type ScanResult } from "../api";
import { CubeNet, Palette } from "../components/CubeNet";
import { CubeScanner } from "../components/CubeScanner";
import { SolutionPanel } from "../components/SolutionPanel";
import { COLOR_NAME, COLORS, EMPTY, SOLVED, countColors, setSticker, type Color } from "../cube";

type Cross = Color | "best";

export function SolvePage() {
  const [facelets, setFacelets] = useState(EMPTY);
  const [paint, setPaint] = useState<Color>("W");
  const [scramble, setScramble] = useState("");
  const [cross, setCross] = useState<Cross>("W");
  const [errors, setErrors] = useState<string[]>([]);
  const [bad, setBad] = useState<Set<number>>(new Set());
  const [busy, setBusy] = useState(false);
  // which button started the running action, so only that one shows a spinner
  const [pending, setPending] = useState<"solve" | "apply" | "random">("solve");
  const [cfop, setCfop] = useState<CfopSolution | null>(null);
  const [optimal, setOptimal] = useState<OptimalSolution | null>(null);
  const [optimalNote, setOptimalNote] = useState<string | null>(null);
  const [solvedFor, setSolvedFor] = useState<string | null>(null);
  const [scanning, setScanning] = useState(false);
  const scanBtn = useRef<HTMLButtonElement>(null);
  const endScan = () => {
    setScanning(false);
    setTimeout(() => scanBtn.current?.focus(), 0);
  };
  const [check, setCheck] = useState<Set<number>>(new Set());

  const counts = useMemo(() => countColors(facelets), [facelets]);
  const empty = counts["?"] ?? 0;
  const stale = solvedFor !== null && solvedFor !== facelets;

  const changeCube = (next: string) => {
    setFacelets(next);
    setErrors([]);
    setBad(new Set());
    setCheck(new Set());
  };

  const applyScan = (r: ScanResult) => {
    // faces not scanned keep their centre so they can be filled on the net
    const next = r.facelets
      .split("")
      .map((c, i) => (c === "?" ? EMPTY[i] : c))
      .join("");
    endScan();
    setFacelets(next);
    setScramble("");
    setCheck(new Set(r.uncertain));
    if (r.complete && !r.valid) {
      setErrors(r.errors);
      setBad(new Set(r.bad_stickers));
    } else {
      setErrors([]);
      setBad(new Set());
    }
  };

  const solve = async (f = facelets, crossChoice: Cross = cross) => {
    setBusy(true);
    setErrors([]);
    setBad(new Set());
    setOptimalNote(null);
    try {
      const [c, o] = await Promise.allSettled([
        api.solveCfop(f, crossChoice),
        api.solveOptimal(f),
      ]);
      if (c.status === "rejected") throw c.reason;
      setCfop(c.value);
      if (o.status === "fulfilled") setOptimal(o.value);
      else {
        setOptimal(null);
        const e = o.reason as ApiError;
        setOptimalNote(e.errors?.join(" ") ?? "The shortest solution isn't available right now.");
      }
      setSolvedFor(f);
    } catch (e) {
      const err = e as ApiError;
      setErrors(err.errors ?? [String(e)]);
      setBad(new Set(err.badStickers ?? []));
      setCfop(null);
      setOptimal(null);
      setSolvedFor(null);
    } finally {
      setBusy(false);
    }
  };

  const applyScramble = async (text = scramble, from: "apply" | "random" = "apply") => {
    setPending(from);
    if (!text.trim()) {
      setErrors(["Type a scramble first, for example: R U R' U' F2 D L2"]);
      return;
    }
    setBusy(true); // shows the spinner while the scramble is read; solve() clears it
    try {
      const r = await api.fromScramble(text);
      setScramble(r.scramble);
      changeCube(r.facelets);
      await solve(r.facelets);
    } catch (e) {
      setErrors((e as ApiError).errors ?? [String(e)]);
      setBusy(false);
    }
  };

  const randomScramble = async () => {
    setPending("random");
    setBusy(true);
    try {
      const r = await api.randomScramble();
      setScramble(r.scramble);
      await applyScramble(r.scramble, "random");
    } catch (e) {
      setErrors((e as ApiError).errors ?? [String(e)]);
      setBusy(false);
    }
  };

  return (
    <div className="solve">
      <section className="input" aria-labelledby="your-cube">
        <h1 id="your-cube">Your cube</h1>
        <p className="lede">
          Scan it with your camera, or hold it with white on top and green facing you and copy each face onto the net.
          Click a sticker to paint it, or focus a sticker and type <span className="keys">W Y G B R O</span>.
        </p>
        <button ref={scanBtn} type="button" className="btn btn-scan" onClick={() => setScanning(true)}>
          Scan with camera
        </button>

        <CubeNet
          facelets={facelets}
          paint={paint}
          bad={bad}
          check={check}
          onPick={setPaint}
          onPaint={(i, c) => {
            const rest = new Set(check);
            rest.delete(i);
            changeCube(setSticker(facelets, i, c));
            setCheck(rest);
          }}
        />
        {check.size > 0 && (
          <p className="check-note">
            <span className="check-mark" aria-hidden="true" />
            {check.size} sticker{check.size > 1 ? "s are" : " is"} marked to check against your cube: the camera wasn&apos;t sure, or Cube Cam corrected {check.size > 1 ? "them" : "it"}. Painting a sticker clears its mark.
          </p>
        )}
        <Palette paint={paint} counts={counts} onPick={setPaint} />

        <div className="row-actions">
          <button type="button" className="btn-quiet" onClick={() => changeCube(EMPTY)}>
            Clear stickers
          </button>
          <button type="button" className="btn-quiet" onClick={() => { changeCube(SOLVED); setScramble(""); }}>
            Fill solved cube
          </button>
        </div>

        <form
          className="scramble"
          onSubmit={(e) => {
            e.preventDefault();
            void applyScramble();
          }}
        >
          <label htmlFor="scramble">Or type a scramble</label>
          <div className="scramble-row">
            <input
              id="scramble"
              value={scramble}
              onChange={(e) => setScramble(e.target.value)}
              placeholder="R U R' U' F2 D L2 B'"
              spellCheck={false}
              autoComplete="off"
              autoCapitalize="off"
            />
            <button type="submit" className="btn" disabled={busy} aria-busy={busy && pending === "apply"}>
              Apply
            </button>
          </div>
          <button type="button" className="btn-quiet" onClick={() => void randomScramble()} disabled={busy} aria-busy={busy && pending === "random"}>
            Random scramble
          </button>
        </form>

        <fieldset className="cross-pick">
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

        <button type="button" className="btn btn-solve btn-hot" onClick={() => { setPending("solve"); void solve(); }} disabled={busy || empty > 0} aria-busy={busy && pending === "solve"}>
          {busy ? "Solving…" : empty > 0 ? `${empty} sticker${empty > 1 ? "s" : ""} to fill` : "Solve"}
        </button>

        {errors.length > 0 && (
          <div className="errors" role="alert">
            {errors.map((e, i) => (
              <p key={i}>{e}</p>
            ))}
          </div>
        )}
      </section>

      {scanning && <CubeScanner onUse={applyScan} onClose={endScan} />}

      <div className="output">
        {stale && <p className="note">The cube changed since this solution. Press Solve again.</p>}
        {cfop || optimal ? (
          <SolutionPanel key={solvedFor ?? ""} cfop={cfop} optimal={optimal} optimalNote={optimalNote} />
        ) : (
          <div className="empty">
            <h2>Nothing solved yet</h2>
            <p>Fill in the stickers or type a scramble, then press Solve. You'll get a CFOP solution you can follow step by step, and the shortest solution.</p>
            <button type="button" className="btn" onClick={() => void randomScramble()} disabled={busy} aria-busy={busy && pending === "random"}>
              Try a random scramble
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

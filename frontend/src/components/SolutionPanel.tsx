import { useMemo, useState } from "react";
import type { CfopSolution, OptimalSolution, Step } from "../api";
import { fullMask, stepMask, type Color, type Phase } from "../cube";
import { CubePlayer } from "./CubePlayer";
import { MoveList } from "./MoveList";

type Props = {
  cfop: CfopSolution | null;
  optimal: OptimalSolution | null;
  optimalNote: string | null;
};

const PHASES: { key: string; label: string; match: Step["phase"][] }[] = [
  { key: "cross", label: "Cross", match: ["cross"] },
  { key: "f2l", label: "F2L", match: ["f2l"] },
  { key: "oll", label: "OLL", match: ["oll"] },
  { key: "pll", label: "PLL", match: ["pll", "auf"] },
];

const FULL = fullMask();

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className={`btn-quiet${done ? " is-done" : ""}`}
      onClick={async () => {
        await navigator.clipboard.writeText(text);
        setDone(true);
        window.setTimeout(() => setDone(false), 1500);
      }}
    >
      {done ? "Copied" : "Copy moves"}
    </button>
  );
}

export function SolutionPanel({ cfop, optimal, optimalNote }: Props) {
  const [tab, setTab] = useState<"cfop" | "shortest">("cfop");
  const [sel, setSel] = useState(-1); // -1 = whole solution
  const [playCount, setPlayCount] = useState(0);
  const [active, setActive] = useState<number | null>(null);
  const pick = (i: number) => {
    setSel(i);
    setActive(null);
  };

  const view = useMemo(() => {
    if (tab === "shortest" || !cfop) {
      if (!optimal) return null;
      return { setup: optimal.setup, alg: optimal.moves.join(" "), mask: FULL as object, key: "opt" };
    }
    if (sel < 0) return { setup: cfop.setup, alg: cfop.moves.join(" "), mask: FULL as object, key: "all" };
    const before = cfop.steps.slice(0, sel).flatMap((s) => s.moves);
    const step = cfop.steps[sel];
    const m = cfop.cross_color
      ? stepMask(step.phase as Phase, cfop.cross_color as Color, step.pair_colors ?? undefined)
      : null;
    return {
      setup: [cfop.setup, ...before].join(" ").trim(),
      alg: step.moves.join(" "),
      mask: (cfop.exact_colors && m) || FULL,
      key: `step${sel}`,
    };
  }, [tab, sel, cfop, optimal]);

  if (!cfop && !optimal) return null;

  const split = cfop
    ? PHASES.map((p) => ({
        ...p,
        moves: cfop.steps.filter((s) => p.match.includes(s.phase)).reduce((a, s) => a + s.move_count, 0),
      }))
    : [];

  const playBtn = (label: string) => (
    <button type="button" className="btn" onClick={() => setPlayCount((n) => n + 1)}>
      {label}
    </button>
  );

  return (
    <section className="solution" aria-label="Solution">
      <div className="solution-side">
        {view && <CubePlayer setup={view.setup} alg={view.alg} mask={view.mask} playKey={`${view.key}-${playCount}`} autoplay={playCount > 0} onMoveIndex={setActive} />}
        {cfop && !cfop.exact_colors && (
          <p className="note">Your colour scheme isn't the standard one, so the 3D cube shows the same position in standard colours.</p>
        )}

        <div className="tabs" role="tablist" aria-label="Solution type">
          <button role="tab" aria-selected={tab === "cfop"} className="tab" onClick={() => { setTab("cfop"); setActive(null); }} disabled={!cfop}>
            CFOP <span className="tab-count">{cfop ? cfop.total_moves : "–"}</span>
          </button>
          <button
            role="tab"
            aria-selected={tab === "shortest"}
            className="tab"
            onClick={() => { setTab("shortest"); setActive(null); }}
            disabled={!optimal}
            title={optimal ? undefined : optimalNote ?? undefined}
          >
            Shortest <span className="tab-count">{optimal ? optimal.length : "–"}</span>
          </button>
        </div>

        {tab === "cfop" && cfop && (
          <>
            <div className="split" aria-label="Moves per phase">
              {split.map((p) => (
                <div key={p.key} className={`split-seg seg-${p.key}`} style={{ flexGrow: Math.max(p.moves, 1) }}>
                  <span className="split-label">{p.label}</span>
                  <span className="split-num">{p.moves}</span>
                </div>
              ))}
            </div>
            <p className="summary">
              {cfop.total_moves} moves{cfop.total_rotations ? `, ${cfop.total_rotations} rotation${cfop.total_rotations > 1 ? "s" : ""}` : ""}.
              Pick a step to watch just that part.
            </p>
            <div className="row-actions">
              {playBtn(`Play ${sel < 0 ? "solution" : "step"}`)}
              <CopyButton text={cfop.moves.join(" ")} />
            </div>
          </>
        )}
        {tab === "shortest" && optimal && (
          <div className="row-actions">
            {playBtn("Play solution")}
            <CopyButton text={optimal.moves.join(" ")} />
          </div>
        )}
        {tab === "cfop" && optimalNote && !optimal && <p className="note">{optimalNote}</p>}
      </div>

      <div className="solution-main" role="tabpanel">
        {tab === "cfop" && cfop && (
          <ol className="steps">
            <li>
              <button className={`step${sel === -1 ? " is-sel" : ""}`} onClick={() => pick(-1)} aria-pressed={sel === -1}>
                <span className="step-title">Whole solution</span>
                <span className="step-count">{cfop.total_moves}</span>
                <MoveList moves={cfop.moves} active={sel === -1 ? active : null} />
              </button>
            </li>
            {cfop.steps.map((s, i) => (
              <li key={i}>
                <button className={`step phase-${s.phase}${sel === i ? " is-sel" : ""}`} onClick={() => pick(i)} aria-pressed={sel === i}>
                  <span className="step-title">{s.title}</span>
                  <span className="step-count">{s.phase === "inspection" ? "free" : s.move_count}</span>
                  <MoveList moves={s.moves} empty="Skip" active={sel === i ? active : null} />
                  <span className="step-text">{s.explanation}</span>
                </button>
              </li>
            ))}
          </ol>
        )}

        {tab === "shortest" && optimal && (
          <>
            <p className="summary">
              The fewest moves the computer found: {optimal.length}. Useful for checking a position, not for learning.
            </p>
            <p className="big-moves">
              <MoveList moves={optimal.moves} active={active} />
            </p>
          </>
        )}
      </div>
    </section>
  );
}

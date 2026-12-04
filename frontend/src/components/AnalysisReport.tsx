import { useMemo, useState } from "react";
import type { Analysis, AnalysisPhase } from "../api";
import { fullMask, stepMask, type Color, type Phase } from "../cube";
import { CubePlayer } from "./CubePlayer";
import { MoveList } from "./MoveList";

const FULL = fullMask();
const GROUP: Record<string, string> = { cross: "cross", f2l: "f2l", oll: "oll", pll: "pll", auf: "pll", rest: "rest" };

const sec = (t: number | null | undefined, digits = 2) => (t == null ? "–" : `${t.toFixed(digits)} s`);

function Score({ a }: { a: Analysis }) {
  const s = a.summary;
  return (
    <section className="score" aria-label="Summary">
      <div className="score-main">
        <span className="score-num">{s.score != null ? s.score.toFixed(1) : "–"}</span>
        <span className="score-of">/ 10</span>
      </div>
      <dl className="stats">
        <div>
          <dt>Time</dt>
          <dd>{s.time != null ? s.time.toFixed(2) : "–"}</dd>
        </div>
        <div>
          <dt>Moves</dt>
          <dd>{s.moves}</dd>
        </div>
        <div>
          <dt>Turns / s</dt>
          <dd>{s.tps != null ? s.tps.toFixed(1) : "–"}</dd>
        </div>
        <div>
          <dt>Rotations</dt>
          <dd>{s.rotations}</dd>
        </div>
      </dl>
      <ul className="parts">
        {s.score_parts.map((p) => (
          <li key={p.key}>
            <div className="part-head">
              <span>{p.name}</span>
              <span className="part-num">{p.score.toFixed(1)}</span>
            </div>
            <div className="part-bar" aria-hidden="true">
              <i style={{ width: `${p.score * 10}%` }} />
            </div>
            <p>{p.detail}</p>
          </li>
        ))}
      </ul>
      {!s.timed && <p className="note">Add times to your moves (like R@0.52) to also score turning speed and flow.</p>}
    </section>
  );
}

function Timeline({ a, onPick }: { a: Analysis; onPick: (i: number) => void }) {
  const total = a.summary.time;
  if (!total || !a.times) return null;
  const segs = a.phases.map((p, i) => ({ p, i })).filter(({ p }) => p.key !== "inspection" && (p.time ?? 0) > 0);
  return (
    <section aria-label="Timeline">
      <h2>Timeline</h2>
      <div className="timeline">
        <div className="tl-bar">
          {segs.map(({ p, i }) => (
            <button
              key={i}
              type="button"
              className={`tl-seg seg-${GROUP[p.key]}`}
              style={{ flexGrow: p.time ?? 0 }}
              onClick={() => onPick(i)}
              title={`${p.title}: ${sec(p.time)}`}
            >
              <span className="tl-label">{p.title.replace("F2L pair ", "P")}</span>
            </button>
          ))}
        </div>
        <div className="tl-pauses" aria-hidden="true">
          {a.pauses.map((x) => {
            const at = (x.at ?? a.times![x.index] - x.gap) / total;
            return (
              <i
                key={x.index}
                style={{ left: `${at * 100}%`, width: `${(x.gap / total) * 100}%` }}
                title={`${x.gap.toFixed(2)} s pause before ${x.before_move}`}
              />
            );
          })}
        </div>
        <p className="tl-key">
          Bar width is time. The marks under it are pauses, where no layer was turning ({a.pauses.length} in this solve).
        </p>
      </div>
    </section>
  );
}

function PhaseRow({
  p,
  selected,
  onSelect,
}: {
  p: AnalysisPhase;
  selected: boolean;
  onSelect: () => void;
}) {
  const alt = p.alternative;
  const better = alt && alt.move_count < p.move_count;
  return (
    <tr className={selected ? "is-sel" : undefined}>
      <th scope="row">
        <button type="button" className="row-btn" onClick={onSelect} aria-pressed={selected}>
          {p.title}
        </button>
        {p.case_id && <span className="row-case">{p.case_name && p.key !== "f2l" ? p.case_name : p.case_id}</span>}
      </th>
      <td>{p.move_count}</td>
      <td>{p.time != null ? p.time.toFixed(2) : "–"}</td>
      <td>{p.tps != null ? p.tps.toFixed(1) : "–"}</td>
      <td>{p.recognition != null ? p.recognition.toFixed(2) : "–"}</td>
      <td>{p.pause_time == null ? "–" : p.pauses ? `${p.pause_time.toFixed(2)} (${p.pauses})` : "0"}</td>
      <td className={better ? "is-better" : undefined}>{alt ? alt.move_count : "–"}</td>
    </tr>
  );
}

export function AnalysisReport({ a }: { a: Analysis }) {
  const [sel, setSel] = useState(-1);
  const [mode, setMode] = useState<"yours" | "better">("yours");
  const [active, setActive] = useState<number | null>(null);
  const [playCount, setPlayCount] = useState(0);

  const pick = (i: number) => {
    setSel(i);
    setMode("yours");
    setActive(null);
  };

  const phase = sel >= 0 ? a.phases[sel] : null;
  const view = useMemo(() => {
    if (!phase) return { setup: a.scramble, alg: a.moves.join(" "), mask: FULL as object, key: "all" };
    const setup = [a.scramble, ...a.moves.slice(0, phase.start)].join(" ");
    const moves = mode === "better" && phase.alternative ? phase.alternative.moves : phase.moves;
    const m = stepMask(GROUP[phase.key] === "rest" ? "full" : (phase.key as Phase), a.summary.cross_color as Color, phase.pair_colors.length === 1 ? phase.pair_colors[0] : undefined);
    return { setup, alg: moves.join(" "), mask: (m as object) ?? FULL, key: `${sel}-${mode}` };
  }, [a, phase, sel, mode]);

  const rest = a.tips.slice(3);

  return (
    <div className="report">
      {a.errors.length > 0 ? (
        <div className="errors" role="alert">
          {a.errors.map((e, i) => (
            <p key={i}>{e}</p>
          ))}
        </div>
      ) : (
        <p className="verified">
          <span className="tick" aria-hidden="true" />
          Moves checked: they solve this scramble, with the {a.summary.cross_color_name} cross.
        </p>
      )}

      {a.summary.solved && <Score a={a} />}

      {a.top.length > 0 && (
        <section aria-labelledby="practise">
          <h2 id="practise">What to practise</h2>
          <ol className="tips">
            {a.top.map((t, i) => (
              <li key={i}>
                <div className="tip-head">
                  <span className="tip-title">{t.title}</span>
                  <span className="tip-save">saves about {t.saves_s.toFixed(1)} s</span>
                </div>
                <p>{t.detail}</p>
              </li>
            ))}
          </ol>
        </section>
      )}

      <Timeline a={a} onPick={pick} />

      <section aria-labelledby="steps-h" className="phase-block">
        <h2 id="steps-h">Step by step</h2>
        <div className="phase-grid">
          <div>
            <CubePlayer
              setup={view.setup}
              alg={view.alg}
              mask={view.mask}
              playKey={`${view.key}-${playCount}`}
              autoplay={playCount > 0}
              onMoveIndex={setActive}
            />
            <div className="row-actions">
              <button type="button" className="btn" onClick={() => setPlayCount((n) => n + 1)}>
                Play {phase ? (mode === "better" ? "better way" : "your moves") : "whole solve"}
              </button>
              {phase && (
                <button type="button" className="btn-quiet" onClick={() => pick(-1)}>
                  Whole solve
                </button>
              )}
            </div>
          </div>
          <div>
            <div className="table-wrap">
              <table className="phase-table">
                <thead>
                  <tr>
                    <th scope="col">Step</th>
                    <th scope="col">Moves</th>
                    <th scope="col">Time</th>
                    <th scope="col">TPS</th>
                    <th scope="col">Recog.</th>
                    <th scope="col">Paused</th>
                    <th scope="col">Best</th>
                  </tr>
                </thead>
                <tbody>
                  {a.phases.map((p, i) => (
                    <PhaseRow key={i} p={p} selected={sel === i} onSelect={() => pick(i)} />
                  ))}
                </tbody>
              </table>
            </div>
            <p className="tl-key">Recog.: time before the first turn of the step. Paused: seconds with no turning in the step (number of stops). Best: fewest moves for that step, checked on your cube.</p>
          </div>
        </div>

        {phase ? (
          <div className="phase-detail">
            <h3>{phase.title}</h3>
            <div className="compare">
              <div>
                <button
                  type="button"
                  className={`compare-head${mode === "yours" ? " is-on" : ""}`}
                  onClick={() => { setMode("yours"); setActive(null); }}
                  aria-pressed={mode === "yours"}
                >
                  Your moves <span>{phase.move_count}</span>
                </button>
                <MoveList moves={phase.moves} empty="Skip" active={mode === "yours" ? active : null} />
              </div>
              {phase.alternative && (
                <div>
                  <button
                    type="button"
                    className={`compare-head${mode === "better" ? " is-on" : ""}`}
                    onClick={() => { setMode("better"); setActive(null); }}
                    aria-pressed={mode === "better"}
                  >
                    {phase.alternative.move_count < phase.move_count ? "Better way" : "Best known way"}{" "}
                    <span>{phase.alternative.move_count}</span>
                  </button>
                  <MoveList moves={phase.alternative.moves} active={mode === "better" ? active : null} />
                  <p className="alt-note">
                    {phase.alternative.label}
                    {phase.alternative.verified ? ", checked on your cube." : "."}
                    {phase.alternative.move_count >= phase.move_count && " Your way was already as short."}
                    {phase.alternative.fewest != null && phase.alternative.fewest < phase.alternative.move_count &&
                      ` The fewest possible is ${phase.alternative.fewest}, with harder turns.`}
                  </p>
                </div>
              )}
            </div>
            {phase.notes.map((n, i) => (
              <p key={i} className="note">
                {n}
              </p>
            ))}
          </div>
        ) : (
          <div className="phase-detail">
            <MoveList moves={a.moves} active={active} />
            <p className="note">Pick a step in the table to compare your moves with the best known way.</p>
          </div>
        )}
      </section>

      {rest.length > 0 && (
        <section aria-labelledby="more-h">
          <h2 id="more-h">More notes</h2>
          <ul className="tips is-more">
            {rest.map((t, i) => (
              <li key={i}>
                <div className="tip-head">
                  <span className="tip-title">{t.title}</span>
                  <span className="tip-save">about {t.saves_s.toFixed(1)} s</span>
                </div>
                <p>{t.detail}</p>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

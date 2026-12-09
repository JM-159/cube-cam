import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, type SavedSolve, type Trends } from "../api";
import { ANALYZE_HANDOFF } from "./VideoPage";

const SERIES = [
  { key: "time", label: "Solve time", color: "#020826" },
  { key: "pause_time", label: "Paused", color: "#a07c3c" },
] as const;

function when(iso: string) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

const sec = (x: number | null | undefined, d = 2) => (x == null ? "–" : x.toFixed(d));

/** Average of 5 as cubers count it: the last five timed solves without the best and the worst. */
function ao5(timed: SavedSolve[]): number | null {
  if (timed.length < 5) return null;
  const t = timed
    .slice(-5)
    .map((s) => s.time as number)
    .sort((a, b) => a - b);
  return (t[1] + t[2] + t[3]) / 3;
}

function niceMax(v: number) {
  const step = v <= 10 ? 2 : v <= 30 ? 5 : v <= 60 ? 10 : 20;
  return { max: Math.ceil(v / step) * step, step };
}

function ProgressChart({ solves }: { solves: SavedSolve[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);
  // draw at the plot's real width, so text keeps its size on a phone
  const [W, setW] = useState(720);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(280, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const narrow = W < 480;
  const H = narrow ? 220 : 260;
  const pad = { l: 36, r: narrow ? 44 : 104, t: 12, b: 32 };
  const n = solves.length;
  const { max, step } = niceMax(Math.max(...solves.map((s) => s.time ?? 0)) * 1.05);
  const x = (i: number) => pad.l + (n === 1 ? (W - pad.l - pad.r) / 2 : (i * (W - pad.l - pad.r)) / (n - 1));
  const y = (v: number) => pad.t + (1 - v / max) * (H - pad.t - pad.b);
  const ticks = Array.from({ length: Math.round(max / step) + 1 }, (_, k) => k * step);
  const every = Math.max(1, Math.ceil(n / (narrow ? 5 : 10)));
  const colW = n === 1 ? W - pad.l - pad.r : (W - pad.l - pad.r) / (n - 1);
  const h = hover != null ? solves[hover] : null;

  return (
    <figure className="hist-chart">
      <figcaption>
        <span className="hist-legend">
          {SERIES.map((s) => (
            <span key={s.key}>
              <i style={{ background: s.color }} aria-hidden="true" />
              {s.label}
            </span>
          ))}
        </span>
        <span className="hist-unit">seconds, by solve, oldest first</span>
      </figcaption>
      <div className="hist-plot" ref={box} onMouseLeave={() => setHover(null)}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          width={W}
          height={H}
          role="img"
          aria-label={`Solve time and paused time over your last ${n} solves`}
        >
          {ticks.map((t) => (
            <g key={t}>
              <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="grid" />
              <text x={pad.l - 8} y={y(t) + 4} className="tick" textAnchor="end">
                {t}
              </text>
            </g>
          ))}
          {solves.map((_, i) =>
            i % every === 0 || i === n - 1 ? (
              <text key={i} x={x(i)} y={H - 10} className="tick" textAnchor="middle">
                {i + 1}
              </text>
            ) : null,
          )}
          {hover != null && <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={H - pad.b} className="cross" />}
          {SERIES.map((s) => {
            const pts = solves.map((v, i) => [i, v[s.key]] as const).filter(([, v]) => v != null) as [number, number][];
            const last = pts[pts.length - 1];
            return (
              <g key={s.key}>
                {pts.length > 1 && (
                  <polyline
                    points={pts.map(([i, v]) => `${x(i)},${y(v)}`).join(" ")}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={2}
                    strokeLinejoin="round"
                  />
                )}
                {pts.map(([i, v]) => (
                  <circle
                    key={i}
                    cx={x(i)}
                    cy={y(v)}
                    r={hover === i ? 5 : 4}
                    fill={s.color}
                    stroke="#fffffe"
                    strokeWidth={2}
                  />
                ))}
                {last && (
                  <text x={x(last[0]) + 10} y={y(last[1]) + 4} className="end-label">
                    {narrow ? last[1].toFixed(1) : `${s.label} ${last[1].toFixed(1)}`}
                  </text>
                )}
              </g>
            );
          })}
          {solves.map((_, i) => (
            <rect
              key={i}
              x={x(i) - colW / 2}
              y={pad.t}
              width={colW}
              height={H - pad.t - pad.b}
              fill="transparent"
              onMouseEnter={() => setHover(i)}
            />
          ))}
        </svg>
        {h && hover != null && (
          <div
            className="hist-tip"
            style={{
              left: `${(x(hover) / W) * 100}%`,
              transform: `translateX(${hover > n / 2 ? "-105%" : "5%"})`,
            }}
          >
            <strong>Solve {hover + 1}</strong>
            <span>{when(h.created_at)}</span>
            <span>
              <i style={{ background: SERIES[0].color }} aria-hidden="true" />
              Solve time {sec(h.time)} s
            </span>
            <span>
              <i style={{ background: SERIES[1].color }} aria-hidden="true" />
              Paused {sec(h.pause_time)} s{h.pauses != null ? ` (${h.pauses} stops)` : ""}
            </span>
          </div>
        )}
      </div>
    </figure>
  );
}

function Spark({ values, label }: { values: number[]; label: string }) {
  const W = 96;
  const H = 28;
  const max = Math.max(...values, 0.01);
  const min = Math.min(...values);
  const x = (i: number) => (values.length === 1 ? W / 2 : 4 + (i * (W - 8)) / (values.length - 1));
  const y = (v: number) => 4 + (1 - (v - min) / Math.max(max - min, 0.01)) * (H - 8);
  return (
    <svg
      className="spark"
      width={W}
      height={H}
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`${label}, oldest first: ${values.map((v) => v.toFixed(1)).join(", ")} s`}
    >
      <polyline
        points={values.map((v, i) => `${x(i)},${y(v)}`).join(" ")}
        fill="none"
        stroke="#716040"
        strokeWidth={2}
        strokeLinejoin="round"
      />
      {values.map((v, i) => (
        <circle key={i} cx={x(i)} cy={y(v)} r={i === values.length - 1 ? 3 : 2} fill="#716040">
          <title>{`Solve ${i + 1}: ${v.toFixed(2)} s`}</title>
        </circle>
      ))}
    </svg>
  );
}

function StepTrends({ t }: { t: Trends }) {
  return (
    <section className="trends" aria-labelledby="trends-h">
      <h2 id="trends-h">Your steps</h2>
      <p className="note">
        What's typical across your last {t.solves} solves (the middle value, so one bad solve doesn't decide it).
      </p>
      {t.notes.length > 0 && (
        <ul className="trend-notes">
          {t.notes.map((n) => (
            <li key={n.key}>
              <strong>{n.title}</strong>
              <span>{n.detail}</span>
            </li>
          ))}
        </ul>
      )}
      <div className="table-wrap">
        <table className="phase-table trend-table">
          <caption className="sr-only">Typical time, share of the solve, pauses and moves for each step</caption>
          <thead>
            <tr>
              <th scope="col">Step</th>
              <th scope="col">Time</th>
              <th scope="col">Share of solve</th>
              <th scope="col">Paused</th>
              <th scope="col">Moves</th>
              <th scope="col">Each solve</th>
            </tr>
          </thead>
          <tbody>
            {t.steps.map((r) => {
              const over = r.share - r.typical_share > 0.02;
              return (
                <tr key={r.key}>
                  <th scope="row">
                    {r.title}
                    {r.two_look != null && r.two_look > 0 && (
                      <span className="row-case">
                        2-look in {r.two_look} of {t.solves}
                      </span>
                    )}
                  </th>
                  <td>{r.avg_time.toFixed(2)}</td>
                  <td>
                    <span className="share">
                      <span className="share-bar" aria-hidden="true">
                        <i style={{ width: `${Math.min(100, r.share * 100 * 1.6)}%` }} />
                        <b style={{ left: `${Math.min(100, r.typical_share * 100 * 1.6)}%` }} />
                      </span>
                      <span className={over ? "is-over" : undefined}>{Math.round(r.share * 100)}%</span>
                      <span className="share-typ">typical {Math.round(r.typical_share * 100)}%</span>
                    </span>
                  </td>
                  <td>{r.avg_pause.toFixed(2)}</td>
                  <td>{Math.round(r.avg_moves)}</td>
                  <td>
                    <Spark values={r.times} label={`${r.title} time per solve`} />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {t.pairs.length > 0 && (
        <p className="tl-key">
          F2L pairs, in the order you solve them:{" "}
          {t.pairs.map((p, i) => (
            <span key={p.title}>
              {i > 0 && ", "}
              {p.title.toLowerCase()} {p.avg_time.toFixed(2)} s ({p.avg_pause.toFixed(2)} paused)
            </span>
          ))}
          . The bar shows your share of the solve; the mark is what's typical for CFOP.
        </p>
      )}
    </section>
  );
}

export function HistoryPage() {
  const [solves, setSolves] = useState<SavedSolve[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<number | null>(null);
  const [acting, setActing] = useState<"open" | "delete">("open");
  const [trends, setTrends] = useState<Trends | null>(null);

  const load = async () => {
    try {
      const h = await api.history();
      setSolves(h.solves);
      setTrends(h.trends);
      setError(null);
    } catch (e) {
      setError(((e as ApiError).errors ?? [String(e)]).join(" "));
    }
  };
  useEffect(() => {
    void load();
  }, []);

  const oldestFirst = useMemo(() => (solves ? [...solves].reverse() : []), [solves]);
  const timed = useMemo(() => oldestFirst.filter((s) => s.time != null), [oldestFirst]);
  const best = timed.length ? Math.min(...timed.map((s) => s.time as number)) : null;
  const avg5 = ao5(timed);
  const recent = timed.slice(-5).filter((s) => s.pause_time != null);
  const pauseShare = recent.length
    ? recent.reduce((a, s) => a + (s.pause_time as number), 0) / recent.reduce((a, s) => a + (s.time as number), 0)
    : null;

  const open = async (s: SavedSolve) => {
    setBusy(s.id);
    setActing("open");
    try {
      const full = await api.savedSolve(s.id);
      sessionStorage.setItem(
        ANALYZE_HANDOFF,
        JSON.stringify({
          scramble: full.scramble,
          solution: full.solution ?? "",
          total: full.total_time != null ? String(full.total_time) : "",
          savedId: full.id,
          note: `Saved solve from ${when(full.created_at)}.`,
        }),
      );
      window.location.hash = "#/analyze";
    } catch (e) {
      setError(((e as ApiError).errors ?? [String(e)]).join(" "));
      setBusy(null);
    }
  };

  const remove = async (s: SavedSolve) => {
    if (!window.confirm(`Delete the ${sec(s.time)} s solve from ${when(s.created_at)}? This can't be undone.`)) return;
    setBusy(s.id);
    setActing("delete");
    try {
      await api.deleteSolve(s.id);
      await load();
    } catch (e) {
      setError(((e as ApiError).errors ?? [String(e)]).join(" "));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="history">
      <h1>Solve history</h1>
      <p className="lede">Solves you saved from the analysis, kept on this computer only.</p>
      {error && (
        <div className="errors" role="alert">
          <p>{error}</p>
        </div>
      )}
      {solves && solves.length === 0 && (
        <div className="empty">
          <h2>No saved solves yet</h2>
          <p>
            Analyze a solve, typed or from a video, then choose Save to history. Your times and pauses show up here.
          </p>
          <a className="btn btn-hot" href="#/analyze">
            Analyze a solve
          </a>
        </div>
      )}
      {solves && solves.length > 0 && (
        <>
          <dl className="stats hist-stats">
            <div>
              <dt>Solves</dt>
              <dd>{solves.length}</dd>
            </div>
            <div className="is-hot">
              <dt>Best</dt>
              <dd>{sec(best)}</dd>
            </div>
            <div>
              <dt>Average of 5</dt>
              <dd>{avg5 != null ? avg5.toFixed(2) : "–"}</dd>
            </div>
            <div>
              <dt>Paused, last 5</dt>
              <dd>{pauseShare != null ? `${Math.round(pauseShare * 100)}%` : "–"}</dd>
            </div>
          </dl>
          {avg5 == null && <p className="note">The average of 5 shows once you have saved five timed solves.</p>}
          {timed.length > 0 && <ProgressChart solves={timed} />}
          {trends && <StepTrends t={trends} />}
          <div className="table-wrap">
            <table className="phase-table hist-table">
              <caption className="sr-only">Saved solves, newest first</caption>
              <thead>
                <tr>
                  <th scope="col">Saved</th>
                  <th scope="col">Time</th>
                  <th scope="col">Moves</th>
                  <th scope="col">TPS</th>
                  <th scope="col">Paused</th>
                  <th scope="col">Score</th>
                  <th scope="col">From</th>
                  <th scope="col">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {solves.map((s) => (
                  <tr key={s.id}>
                    <th scope="row">{when(s.created_at)}</th>
                    <td>{sec(s.time)}</td>
                    <td>{s.moves}</td>
                    <td>{sec(s.tps, 1)}</td>
                    <td>{s.pause_time == null ? "–" : `${s.pause_time.toFixed(2)} (${s.pauses})`}</td>
                    <td>{sec(s.score, 1)}</td>
                    <td>{s.source === "video" ? "Video" : "Typed"}</td>
                    <td>
                      <div className="hist-actions">
                        <button
                          type="button"
                          className="btn-quiet"
                          onClick={() => void open(s)}
                          disabled={busy === s.id}
                          aria-busy={busy === s.id && acting === "open"}
                        >
                          Open
                        </button>
                        <button
                          type="button"
                          className="btn-quiet"
                          onClick={() => void remove(s)}
                          disabled={busy === s.id}
                          aria-busy={busy === s.id && acting === "delete"}
                        >
                          Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

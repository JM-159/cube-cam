import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, type SavedSolve } from "../api";
import { ANALYZE_HANDOFF } from "./VideoPage";

const SERIES = [
  { key: "time", label: "Solve time", color: "#3366cc" },
  { key: "pause_time", label: "Paused", color: "#f05a00" },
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
                    stroke="#f7f8f9"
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

export function HistoryPage() {
  const [solves, setSolves] = useState<SavedSolve[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<number | null>(null);

  const load = async () => {
    try {
      setSolves((await api.history()).solves);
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
          <a className="btn" href="#/analyze">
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
            <div>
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
                        >
                          Open
                        </button>
                        <button
                          type="button"
                          className="btn-quiet"
                          onClick={() => void remove(s)}
                          disabled={busy === s.id}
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

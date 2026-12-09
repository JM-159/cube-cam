import { useEffect, useState } from "react";
import { ApiError, api } from "../api";

type Data = Awaited<ReturnType<typeof api.algs>>;

const ORDER = ["F2L", "OLL", "PLL"];
const SET_TEXT: Record<string, string> = {
  F2L: "Insert a corner and edge pair into the front-right slot. Left slots use the mirror automatically.",
  OLL: "Make the whole top layer one colour.",
  PLL: "Move the last-layer pieces to their places.",
};

export function AlgorithmsPage() {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [set, setSet] = useState("PLL");

  useEffect(() => {
    api.algs().then(setData, (e: ApiError) => setError(e.errors.join(" ")));
  }, []);

  if (error) return <p className="errors" role="alert">{error}</p>;
  if (!data) return <p className="note">Loading algorithms…</p>;

  const cases = data.sets[set] ?? [];
  const groups = [...new Set(cases.map((c) => c.group))];

  return (
    <div className="algs">
      <h1>Algorithms</h1>
      <p className="lede">
        The solver uses these algorithms and recognises each case from the algorithm itself.{" "}
        {ORDER.filter((s) => data.origin?.[s] && data.origin[s] !== "files").length > 0 ? (
          <>
            {ORDER.filter((s) => data.origin?.[s] && data.origin[s] !== "files").join(" and ")} come from your Cube Cam
            Supabase project
            {ORDER.some((s) => data.origin?.[s] === "cache") ? " (the last copy, as Supabase couldn't be reached)" : ""};
            edit them in the <code>algorithms</code> table there.{" "}
            {ORDER.filter((s) => data.origin?.[s] === "files").join(" and ")} come from the files in{" "}
            <code>backend/cubecam/algs/data/</code>. Restart the server after editing.
          </>
        ) : (
          <>
            To use your own, edit the files in <code>backend/cubecam/algs/data/</code> and restart the server.
          </>
        )}
      </p>
      <div className={`coverage${data.ok ? "" : " is-bad"}`}>
        {data.report.map((l, i) => (
          <p key={i}>{l}</p>
        ))}
      </div>

      <div className="tabs is-hot" role="tablist" aria-label="Algorithm set">
        {ORDER.map((s) => (
          <button key={s} role="tab" className="tab" aria-selected={set === s} onClick={() => setSet(s)}>
            {s} <span className="tab-count">{data.sets[s]?.length ?? 0}</span>
          </button>
        ))}
      </div>
      <p className="summary">{SET_TEXT[set]}</p>

      {groups.map((g) => (
        <section key={g} className="alg-group">
          <h2>{g}</h2>
          <table className="alg-table">
            <thead>
              <tr>
                <th scope="col">Case</th>
                <th scope="col">Algorithm</th>
              </tr>
            </thead>
            <tbody>
              {cases
                .filter((c) => c.group === g)
                .map((c) => (
                  <tr key={c.id}>
                    <th scope="row">
                      {c.id}
                      {c.name && c.name !== c.id && !c.name.includes("#") && <span className="alg-name">{c.name}</span>}
                      {c.source === "generated" && <span className="alg-tag">found by search</span>}
                    </th>
                    <td>
                      {c.algs.map((a, i) => (
                        <div key={i} className={`moves${i === c.preferred ? "" : " is-alt"}`}>
                          {a}
                        </div>
                      ))}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </section>
      ))}
    </div>
  );
}

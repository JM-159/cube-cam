import { useEffect, useState } from "react";
import { ApiError, api } from "../api";
import { CasePicture } from "../components/CasePicture";

type Data = Awaited<ReturnType<typeof api.algs>>;

const CFOP = ["F2L", "OLL", "PLL"];
const FALLBACK_TEXT: Record<string, string> = {
  F2L: "Insert a corner and edge pair into the front-right slot. Left slots use the mirror automatically.",
  OLL: "Make the whole top layer one colour.",
  PLL: "Move the last-layer pieces to their places.",
};
const ALL = "All";
const BIG = 60; // sets with more cases than this open on their first group

export function AlgorithmsPage() {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [set, setSet] = useState("PLL");
  const [group, setGroup] = useState(ALL);

  useEffect(() => {
    api.algs().then(setData, (e: ApiError) => setError(e.errors.join(" ")));
  }, []);

  if (error) return <p className="errors" role="alert">{error}</p>;
  if (!data) return <p className="note">Loading algorithms…</p>;

  const order = data.order ?? CFOP;
  const cases = data.sets[set] ?? [];
  const groups = [...new Set(cases.map((c) => c.group))];
  const shown = group === ALL ? cases : cases.filter((c) => c.group === group);
  const shownGroups = group === ALL ? groups : [group];
  const info = data.info?.[set];
  const fromSupabase = order.filter((s) => data.origin?.[s] && data.origin[s] !== "files");
  const fromFiles = order.filter((s) => data.origin?.[s] === "files");

  const pickSet = (s: string) => {
    setSet(s);
    const n = data.sets[s]?.length ?? 0;
    const first = data.sets[s]?.[0]?.group;
    setGroup(n > BIG && first ? first : ALL);
  };

  return (
    <div className="algs">
      <h1>Algorithms</h1>
      <p className="lede">
        The solver uses F2L, OLL and PLL and recognises each case from the algorithm itself; the other sets are here to
        browse and learn.{" "}
        {fromSupabase.length > 0 ? (
          <>
            {fromSupabase.join(", ")} come from your Cube Cam Supabase project
            {order.some((s) => data.origin?.[s] === "cache") ? " (the last copy, as Supabase couldn't be reached)" : ""};
            edit them in the <code>algorithms</code> table there.{" "}
            {fromFiles.length > 0 && (
              <>
                {fromFiles.join(", ")} come from the files in <code>backend/cubecam/algs/data/</code>.{" "}
              </>
            )}
            Restart the server after editing.
          </>
        ) : (
          <>
            To use your own, edit the files in <code>backend/cubecam/algs/data/</code> and restart the server.
          </>
        )}
      </p>
      <div className="tabs is-hot" role="tablist" aria-label="Algorithm set">
        {order.map((s) => (
          <button key={s} role="tab" className="tab" aria-selected={set === s} onClick={() => pickSet(s)}>
            {data.info?.[s]?.title ?? s} <span className="tab-count">{data.sets[s]?.length ?? 0}</span>
          </button>
        ))}
      </div>
      <p className="summary">
        {info?.text ?? FALLBACK_TEXT[set]}
        {info && !info.solver && " Found by search and checked on a virtual cube; the most fluent algorithm is listed first."}
      </p>
      <p className="note">
        Each picture is the cube before the algorithm, held with yellow on top and green in front. Grey stickers don't
        matter. {set === "PLL" && "Arrows show where the pieces go. "}A turn in brackets, like (U2), comes first when an
        algorithm starts from another angle than the picture.
      </p>

      {groups.length > 1 && (
        <div className="tabs is-small" role="tablist" aria-label="Group">
          {[ALL, ...groups].map((g) => (
            <button key={g} role="tab" className="tab" aria-selected={group === g} onClick={() => setGroup(g)}>
              {g}{" "}
              <span className="tab-count">{g === ALL ? cases.length : cases.filter((c) => c.group === g).length}</span>
            </button>
          ))}
        </div>
      )}

      {shownGroups.map((g) => (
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
              {shown
                .filter((c) => c.group === g)
                .map((c) => (
                  <tr key={c.id}>
                    <th scope="row">
                      <div className="alg-case">
                        {c.picture && <CasePicture set={set} picture={c.picture} label={c.id} />}
                        <div>
                          {c.id}
                          {c.name && c.name !== c.id && !c.name.includes("#") && <span className="alg-name">{c.name}</span>}
                          {c.source === "generated" && CFOP.includes(set) && <span className="alg-tag">found by search</span>}
                        </div>
                      </div>
                    </th>
                    <td>
                      {(c.lines ?? c.algs.map((a) => ({ turn: "", moves: a }))).map((l, i) => (
                        <div key={i} className={`moves${i === c.preferred ? "" : " is-alt"}`}>
                          {l.turn && `(${l.turn}) `}
                          {l.moves}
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

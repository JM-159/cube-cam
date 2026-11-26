import { useEffect, useState } from "react";
import { AlgorithmsPage } from "./pages/AlgorithmsPage";
import { AnalyzePage } from "./pages/AnalyzePage";
import { HistoryPage } from "./pages/HistoryPage";
import { SolvePage } from "./pages/SolvePage";
import { VideoPage } from "./pages/VideoPage";

const ROUTES = {
  solve: { label: "Solve", render: () => <SolvePage /> },
  analyze: { label: "Analyze a solve", render: () => <AnalyzePage /> },
  video: { label: "Solve video", render: () => <VideoPage /> },
  history: { label: "History", render: () => <HistoryPage /> },
  algorithms: { label: "Algorithms", render: () => <AlgorithmsPage /> },
} as const;
type Route = keyof typeof ROUTES;

function current(): Route {
  const h = window.location.hash.replace("#/", "");
  return h in ROUTES ? (h as Route) : "solve";
}

export function App() {
  const [route, setRoute] = useState<Route>(current);
  useEffect(() => {
    const on = () => setRoute(current());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  return (
    <>
      <header className="top">
        <a className="brand" href="#/solve" aria-label="Cube Cam home">
          <span className="brand-mark" aria-hidden="true">
            {["W", "G", "R", "Y", "W", "B", "O", "G", "W"].map((c, i) => (
              <i key={i} className={`c-${c}`} />
            ))}
          </span>
          Cube Cam
        </a>
        <nav aria-label="Main">
          {(Object.keys(ROUTES) as Route[]).map((r) => (
            <a key={r} href={`#/${r}`} aria-current={route === r ? "page" : undefined}>
              {ROUTES[r].label}
            </a>
          ))}
        </nav>
      </header>
      <main className="page">{ROUTES[route].render()}</main>
    </>
  );
}

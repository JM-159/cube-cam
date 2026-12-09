import { useEffect, useRef } from "react";
import { TwistyPlayer } from "cubing/twisty";

type Props = {
  setup: string;
  alg: string;
  mask: object;
  /** change this to restart playback from the beginning */
  playKey: string;
  autoplay?: boolean;
  /** show the play/step buttons (off for a cube that only shows a position) */
  controls?: boolean;
  /** index of the move being played (or last played), null at the start */
  onMoveIndex?: (index: number | null) => void;
};

type MoveInfo = {
  patternIndex: number;
  currentMoves: unknown[];
  movesStarting?: unknown[];
  movesFinishing?: unknown[];
  movesFinished?: unknown[];
};

/** cubing.js TwistyPlayer: the animated 3D cube with play/step controls. */
export function CubePlayer({ setup, alg, mask, playKey, autoplay = false, controls = true, onMoveIndex }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const player = useRef<TwistyPlayer | null>(null);
  const report = useRef(onMoveIndex);
  report.current = onMoveIndex;

  useEffect(() => {
    const p = new TwistyPlayer({
      puzzle: "3x3x3",
      background: "none",
      controlPanel: controls ? "bottom-row" : "none",
      hintFacelets: "floating",
      backView: "none",
      tempoScale: 1.6,
      experimentalDragInput: "auto",
      viewerLink: "none",
    });
    p.className = "twisty";
    host.current?.appendChild(p);
    player.current = p;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const prop = (p.experimentalModel as any).currentMoveInfo;
    const listener = (info: MoveInfo) => {
      // patternIndex counts the moves fully behind us; a move that is turning or has just
      // finished is not in it, so the last move that has started is the counter plus those.
      const started = info.currentMoves.length + (info.movesFinishing?.length ?? 0) + (info.movesFinished?.length ?? 0);
      const i = info.patternIndex + started - 1;
      report.current?.(i >= 0 ? i : null);
    };
    prop.addFreshListener(listener);
    return () => {
      prop.removeFreshListener(listener);
      p.remove();
      player.current = null;
    };
  }, []);

  useEffect(() => {
    const p = player.current;
    if (!p) return;
    p.experimentalSetupAlg = setup;
    p.alg = alg;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    p.experimentalStickeringMaskOrbits = mask as any;
    p.jumpToStart();
    if (autoplay && alg) {
      // let the new alg load before starting
      const t = window.setTimeout(() => p.play(), 250);
      return () => window.clearTimeout(t);
    }
  }, [setup, alg, mask, playKey, autoplay]);

  return <div className="player" ref={host} />;
}

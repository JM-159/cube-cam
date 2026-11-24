import { useEffect, useRef } from "react";
import { TwistyPlayer } from "cubing/twisty";

type Props = {
  setup: string;
  alg: string;
  mask: object;
  /** change this to restart playback from the beginning */
  playKey: string;
  autoplay?: boolean;
  /** index of the move being played (or last played), null at the start */
  onMoveIndex?: (index: number | null) => void;
};

type MoveInfo = { patternIndex: number; currentMoves: unknown[] };

/** cubing.js TwistyPlayer: the animated 3D cube with play/step controls. */
export function CubePlayer({ setup, alg, mask, playKey, autoplay = false, onMoveIndex }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const player = useRef<TwistyPlayer | null>(null);
  const report = useRef(onMoveIndex);
  report.current = onMoveIndex;

  useEffect(() => {
    const p = new TwistyPlayer({
      puzzle: "3x3x3",
      background: "none",
      controlPanel: "bottom-row",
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
      const i = info.currentMoves.length > 0 ? info.patternIndex : info.patternIndex - 1;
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

import { Fragment } from "react";

type Props = {
  moves: string[];
  /** index of the move the 3D cube is playing, lit up */
  active?: number | null;
  empty?: string;
  className?: string;
};

/** A move sequence; the move being played on the 3D cube is lit up. */
export function MoveList({ moves, active = null, empty = "No moves", className = "" }: Props) {
  if (!moves.length) return <span className={`moves is-empty ${className}`}>{empty}</span>;
  return (
    <span className={`moves ${className}`}>
      {moves.map((m, i) => (
        <Fragment key={i}>
          <span className={`mv${i === active ? " is-now" : ""}${i < (active ?? -1) ? " is-done" : ""}`}>{m}</span>{" "}
        </Fragment>
      ))}
    </span>
  );
}

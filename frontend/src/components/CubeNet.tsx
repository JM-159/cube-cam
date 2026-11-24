import { useRef } from "react";
import { COLOR_NAME, COLORS, FACE_NAME, FACES, NET_POS, isCenter, type Color, type Face, type Sticker } from "../cube";

type Props = {
  facelets: string;
  paint: Color;
  bad: Set<number>;
  /** stickers the camera was unsure of: worth checking against the real cube */
  check?: Set<number>;
  onPaint: (index: number, color: Color) => void;
  onPick: (color: Color) => void;
};

const KEY_TO_COLOR: Record<string, Color> = { w: "W", y: "Y", g: "G", b: "B", r: "R", o: "O" };

/**
 * The cube unfolded as a cross: the memorable element of the page.  Each face is a block of
 * black plastic with nine stickers; centres are fixed and show which face is which.
 */
export function CubeNet({ facelets, paint, bad, check, onPaint, onPick }: Props) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);

  const focusNext = (i: number) => {
    // next non-centre sticker, wrapping through the faces in net reading order
    for (let k = 1; k < 54; k++) {
      const j = (i + k) % 54;
      if (!isCenter(j)) {
        refs.current[j]?.focus();
        return;
      }
    }
  };

  const onKey = (e: React.KeyboardEvent, i: number) => {
    const c = KEY_TO_COLOR[e.key.toLowerCase()];
    if (c) {
      e.preventDefault();
      onPick(c);
      if (!isCenter(i)) {
        onPaint(i, c);
        focusNext(i);
      }
      return;
    }
    const face = Math.floor(i / 9);
    const r = Math.floor((i % 9) / 3);
    const col = i % 3;
    const move: Record<string, [number, number]> = {
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
    };
    const d = move[e.key];
    if (d) {
      e.preventDefault();
      const nr = r + d[0];
      const nc = col + d[1];
      if (nr >= 0 && nr < 3 && nc >= 0 && nc < 3) refs.current[face * 9 + nr * 3 + nc]?.focus();
    }
  };

  return (
    <div className="net" role="group" aria-label="Cube colours, unfolded">
      {FACES.map((face: Face, fi) => {
        const [x, y] = NET_POS[face];
        return (
          <div
            key={face}
            className="net-face"
            style={{ gridColumn: x + 1, gridRow: y + 1 }}
            role="group"
            aria-label={`${FACE_NAME[face]} face`}
          >
            {Array.from({ length: 9 }, (_, k) => {
              const i = fi * 9 + k;
              const s = facelets[i] as Sticker;
              const center = k === 4;
              const label = center
                ? `${FACE_NAME[face]} centre, ${COLOR_NAME[s as Color]}`
                : `${FACE_NAME[face]} sticker ${k + 1}: ${s === "?" ? "empty" : COLOR_NAME[s as Color]}${check?.has(i) ? ", check this one" : ""}`;
              return (
                <button
                  key={k}
                  ref={(el) => {
                    refs.current[i] = el;
                  }}
                  type="button"
                  className={`sticker c-${s === "?" ? "none" : s}${center ? " is-center" : ""}${bad.has(i) ? " is-bad" : ""}${check?.has(i) && !bad.has(i) ? " is-check" : ""}`}
                  aria-label={label}
                  aria-disabled={center || undefined}
                  title={center ? `${FACE_NAME[face]} (centre stays fixed)` : undefined}
                  onClick={() => !center && onPaint(i, paint)}
                  onKeyDown={(e) => onKey(e, i)}
                >
                  {center && <span className="face-letter">{face}</span>}
                </button>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

export function Palette({ paint, counts, onPick }: { paint: Color; counts: Record<string, number>; onPick: (c: Color) => void }) {
  return (
    <div className="palette" role="radiogroup" aria-label="Paint colour">
      {COLORS.map((c) => {
        const n = counts[c] ?? 0;
        return (
          <button
            key={c}
            type="button"
            role="radio"
            aria-checked={paint === c}
            className={`swatch${paint === c ? " is-active" : ""}`}
            onClick={() => onPick(c)}
            title={`${COLOR_NAME[c]} (key ${c})`}
          >
            <span className={`swatch-chip c-${c}`} aria-hidden="true" />
            <span className="swatch-name">{COLOR_NAME[c]}</span>
            <span className={`swatch-count${n !== 9 ? " is-off" : ""}`} aria-label={`${n} of 9 placed`}>
              {n}/9
            </span>
          </button>
        );
      })}
    </div>
  );
}

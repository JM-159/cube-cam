import type { Color } from "../cube";

// Algorithms are shown the usual way to hold them: yellow on top, green in front.
const FACE_FILL: Record<string, Color> = { U: "Y", D: "W", F: "G", B: "B", R: "O", L: "R" };
const fill = (ch: string) => (FACE_FILL[ch] ? `var(--${FACE_FILL[ch]})` : "var(--no-sticker)");

type Props = {
  set: string;
  /** 54 letters in URFDLB order: a face letter, or "-" for a sticker that doesn't matter */
  picture: string;
  label: string;
};

/** The pictures of a case: pairs on a 3D cube, the last layer from above, last-slot cases both. */
export function CasePicture({ set, picture, label }: Props) {
  const cube = ["F2L", "AF2L", "WV", "SV", "VLS"].includes(set);
  const top = !["F2L", "AF2L"].includes(set);
  return (
    <span className="case-pic" role="img" aria-label={`${label}: the cube before the algorithm`}>
      {cube && <CubeView s={picture} />}
      {top && <TopView s={picture} arrows={set === "PLL"} />}
    </span>
  );
}

const CELL = 22;
const X0 = 17;
const centre = (i: number): [number, number] => [X0 + CELL * ((i % 3) + 0.5), X0 + CELL * (Math.floor(i / 3) + 0.5)];

// the side stickers of the top layer, in reading order from above
const BACK = [47, 46, 45];
const LEFT = [36, 37, 38];
const RIGHT = [11, 10, 9];
const FRONT = [18, 19, 20];

/** Looking down on the top layer, its side stickers folded out around it. */
function TopView({ s, arrows }: { s: string; arrows: boolean }) {
  const along = (k: number) => X0 + CELL * k + 1.5;
  const long = CELL - 3;
  return (
    <svg viewBox="0 0 100 100" aria-hidden="true">
      <rect x={X0 - 1.5} y={X0 - 1.5} width={CELL * 3 + 3} height={CELL * 3 + 3} rx="4" fill={arrows ? "var(--grid-soft)" : "var(--plastic)"} stroke="var(--plastic)" strokeWidth="1.5" />
      {Array.from({ length: 9 }, (_, i) => (
        <rect
          key={i}
          x={X0 + CELL * (i % 3) + 1.2}
          y={X0 + CELL * Math.floor(i / 3) + 1.2}
          width={CELL - 2.4}
          height={CELL - 2.4}
          rx="2.5"
          fill={fill(s[i])}
        />
      ))}
      <g stroke="var(--plastic)" strokeWidth="1.5">
        {BACK.map((i, k) => (
          <rect key={i} x={along(k)} y={4} width={long} height={9} rx="2" fill={fill(s[i])} />
        ))}
        {FRONT.map((i, k) => (
          <rect key={i} x={along(k)} y={87} width={long} height={9} rx="2" fill={fill(s[i])} />
        ))}
        {LEFT.map((i, k) => (
          <rect key={i} x={4} y={along(k)} width={9} height={long} rx="2" fill={fill(s[i])} />
        ))}
        {RIGHT.map((i, k) => (
          <rect key={i} x={87} y={along(k)} width={9} height={long} rx="2" fill={fill(s[i])} />
        ))}
      </g>
      {arrows && pieceMoves(s).map(([a, b, both]) => <Arrow key={`${a}-${b}`} from={a} to={b} both={both} />)}
    </svg>
  );
}

// place in the top layer (0-8, reading order) -> the side stickers of the piece there
const SIDES: Record<number, number[]> = { 0: [36, 47], 1: [46], 2: [45, 11], 3: [37], 5: [10], 6: [18, 38], 7: [19], 8: [20, 9] };
const HOME: Record<string, number> = { BL: 0, B: 1, BR: 2, L: 3, R: 5, FL: 6, F: 7, FR: 8 };

/** Where each top-layer piece has to go: [from, to, swapped both ways]. */
function pieceMoves(s: string): [number, number, boolean][] {
  const to = new Map(Object.entries(SIDES).map(([p, st]) => [Number(p), HOME[st.map((i) => s[i]).sort().join("")]]));
  const out: [number, number, boolean][] = [];
  for (const [a, b] of to) {
    if (b === undefined || a === b) continue;
    const both = to.get(b) === a;
    if (!both || a < b) out.push([a, b, both]);
  }
  return out;
}

function Arrow({ from, to, both }: { from: number; to: number; both: boolean }) {
  const [ax, ay] = centre(from);
  const [bx, by] = centre(to);
  const len = Math.hypot(bx - ax, by - ay);
  const [ux, uy] = [(bx - ax) / len, (by - ay) / len];
  const head = (x: number, y: number, dir: number) => {
    const [bx0, by0] = [x - ux * 8 * dir, y - uy * 8 * dir];
    return `${x},${y} ${bx0 - uy * 4},${by0 + ux * 4} ${bx0 + uy * 4},${by0 - ux * 4}`;
  };
  const trim = both ? 5 : 0;
  return (
    <g fill="var(--plastic)" stroke="none">
      <line x1={ax + ux * trim} y1={ay + uy * trim} x2={bx - ux * 5} y2={by - uy * 5} stroke="var(--plastic)" strokeWidth="3" />
      <polygon points={head(bx, by, 1)} />
      {both && <polygon points={head(ax, ay, -1)} />}
    </g>
  );
}

// Cube corner (x right, y towards you, z up; 0-3) -> picture
const at = (x: number, y: number, z: number): [number, number] => [50 + (x - y) * 15, 5 + (x + y) * 7.8 + (3 - z) * 14.5];

const FACES: { first: number; quad: (r: number, c: number) => [number, number, number][] }[] = [
  { first: 0, quad: (r, c) => [[c, r, 3], [c + 1, r, 3], [c + 1, r + 1, 3], [c, r + 1, 3]] },
  { first: 18, quad: (r, c) => [[c, 3, 3 - r], [c + 1, 3, 3 - r], [c + 1, 3, 2 - r], [c, 3, 2 - r]] },
  { first: 9, quad: (r, c) => [[3, 3 - c, 3 - r], [3, 2 - c, 3 - r], [3, 2 - c, 2 - r], [3, 3 - c, 2 - r]] },
];

/** The cube seen from the front-right, showing the top, front and right faces. */
function CubeView({ s }: { s: string }) {
  return (
    <svg viewBox="0 0 100 100" aria-hidden="true">
      <g stroke="var(--plastic)" strokeWidth="2" strokeLinejoin="round">
        {FACES.flatMap(({ first, quad }) =>
          Array.from({ length: 9 }, (_, k) => (
            <polygon
              key={first + k}
              points={quad(Math.floor(k / 3), k % 3).map((p) => at(...p).join(",")).join(" ")}
              fill={fill(s[first + k])}
            />
          )),
        )}
      </g>
    </svg>
  );
}

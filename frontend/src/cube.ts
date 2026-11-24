// Facelet helpers shared by the editor and the player.
// The cube is a 54-letter string in URFDLB order (same as the backend).

export const FACES = ["U", "R", "F", "D", "L", "B"] as const;
export type Face = (typeof FACES)[number];

export const COLORS = ["W", "Y", "G", "B", "R", "O"] as const;
export type Color = (typeof COLORS)[number];
export type Sticker = Color | "?";

export const COLOR_NAME: Record<Color, string> = {
  W: "White",
  Y: "Yellow",
  G: "Green",
  B: "Blue",
  R: "Red",
  O: "Orange",
};

// Standard scheme: white top, green front.
export const FACE_COLOR: Record<Face, Color> = { U: "W", R: "R", F: "G", D: "Y", L: "O", B: "B" };
export const COLOR_FACE: Record<Color, Face> = { W: "U", R: "R", G: "F", Y: "D", O: "L", B: "B" };

export const FACE_NAME: Record<Face, string> = {
  U: "Top",
  R: "Right",
  F: "Front",
  D: "Bottom",
  L: "Left",
  B: "Back",
};

export const SOLVED = FACES.map((f) => FACE_COLOR[f].repeat(9)).join("");
export const CENTER_INDEX = (face: Face) => FACES.indexOf(face) * 9 + 4;
export const isCenter = (i: number) => i % 9 === 4;

/** A cube with only the centres filled in. */
export const EMPTY = FACES.map((f) => "????" + FACE_COLOR[f] + "????").join("");

// Position of each face in the unfolded net (column, row) in units of one face.
export const NET_POS: Record<Face, [number, number]> = {
  U: [1, 0],
  L: [0, 1],
  F: [1, 1],
  R: [2, 1],
  B: [3, 1],
  D: [1, 2],
};

export function countColors(facelets: string): Record<string, number> {
  const out: Record<string, number> = {};
  for (const c of facelets) out[c] = (out[c] ?? 0) + 1;
  return out;
}

export function setSticker(facelets: string, i: number, c: Sticker): string {
  return facelets.slice(0, i) + c + facelets.slice(i + 1);
}

// ---------------------------------------------------------------------------------------
// Sticker masks for the 3D player (cubing.js), computed by piece identity in the
// standard orientation.  cubing.js 3x3x3 piece order:
const EDGES = ["UF", "UR", "UB", "UL", "DF", "DR", "DB", "DL", "FR", "FL", "BR", "BL"];
const CORNERS = ["UFR", "URB", "UBL", "ULF", "DRF", "DFL", "DLB", "DBR"];
const CENTERS = ["U", "L", "F", "R", "B", "D"];

const OPPOSITE: Record<Face, Face> = { U: "D", D: "U", R: "L", L: "R", F: "B", B: "F" };

type FaceletMask = "regular" | "dim" | "ignored" | "oriented";
type PieceRule = (name: string) => FaceletMask[];

function orbit(names: string[], rule: PieceRule) {
  return { pieces: names.map((n) => ({ facelets: rule(n) })) };
}

function mask(rule: PieceRule) {
  return {
    orbits: {
      EDGES: orbit(EDGES, rule),
      CORNERS: orbit(CORNERS, rule),
      CENTERS: orbit(CENTERS, rule),
    },
  };
}

export type Phase = "inspection" | "cross" | "f2l" | "oll" | "pll" | "auf" | "full";

/**
 * Mask for one CFOP step.  crossColor = colour of the cross; pairColors = the slot's two
 * side colours for an F2L step (that pair is shown bright, solved pieces dimmed).
 */
export function stepMask(phase: Phase, crossColor: Color, pairColors?: string[]) {
  if (phase === "full" || phase === "inspection" || phase === "auf") return null;
  const down = COLOR_FACE[crossColor];
  const up = OPPOSITE[down];
  const pair = new Set((pairColors ?? []).map((c) => COLOR_FACE[c as Color]));
  const all = (n: string, m: FaceletMask) => n.split("").map(() => m);
  const isLL = (n: string) => n.includes(up);
  const isCenterPiece = (n: string) => n.length === 1;

  if (phase === "cross") {
    return mask((n) => (isCenterPiece(n) || (n.length === 2 && n.includes(down)) ? all(n, "regular") : all(n, "ignored")));
  }
  if (phase === "f2l") {
    return mask((n) => {
      if (isCenterPiece(n)) return all(n, "regular");
      if (isLL(n)) return all(n, "ignored");
      const isPair = pair.size === 2 && [...pair].every((f) => n.includes(f)) && (n.length === 2 || n.includes(down));
      return all(n, isPair ? "regular" : "dim");
    });
  }
  if (phase === "oll") {
    return mask((n) => {
      if (isCenterPiece(n)) return all(n, n === up ? "regular" : "dim");
      if (!isLL(n)) return all(n, "dim");
      return n.split("").map((f) => (f === up ? "regular" : "ignored"));
    });
  }
  // pll
  return mask((n) => (isLL(n) || isCenterPiece(n) ? all(n, "regular") : all(n, "dim")));
}

/** Every sticker shown normally. */
export function fullMask() {
  return mask((n) => n.split("").map(() => "regular" as FaceletMask));
}

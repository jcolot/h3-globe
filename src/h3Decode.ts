import { BASE_CELL_HOME, FACE_NEIGHBORS, PENTAGONS } from "./h3Tables";
import { AP7_ROT, FACE_C64, FACES, RES0_U_GNOMONIC, SQRT7 } from "./h3Math";

/**
 * cellToLatLng, step by step: H3's _h3ToFaceIjk and _faceIjkToVec3 from
 * uber/h3 v4.5.0 (h3Index.c, faceijk.c, coordijk.c), the core h3-js 4.5.0
 * wraps, kept as a trace the decode animation can play back.
 */

export type IJK = [number, number, number];

export interface DigitStep {
  /** Resolution this step lands on. */
  r: number;
  /** Odd resolutions are Class III: the lattice turns by AP7_ROT. */
  classIII: boolean;
  digit: number;
  /** The cell before the step, at r − 1. */
  parent: IJK;
  /** The parent's centre child at r: _downAp7 (III) or _downAp7r (II). */
  centre: IJK;
  /** centre + UNIT_VECS[digit]. */
  ijk: IJK;
}

export interface DecodeTrace {
  cell: string;
  res: number;
  baseCell: number;
  /** Digits 1…res as stored in the index. */
  digits: number[];
  pentagon: boolean;
  /** A pentagon with a leading 5 is rotated 60° cw first; these are the digits walked. */
  pentRotated: boolean;
  walked: number[];
  homeFace: number;
  homeIjk: IJK;
  steps: DigitStep[];
  /** The walk ended off the home face: the same cell on its neighbour. */
  overage: { face: number; ijk: IJK } | null;
  /** The test behind it, on the Class II grid (res + 1 when res is odd): off face when sum > maxDim. Null when no overage is possible. */
  overageCheck: { sum: number; maxDim: number; res: number } | null;
  face: number;
  ijk: IJK;
  /** Lattice position at res, H3 hex2d units. */
  hex2d: [number, number];
  /** Gnomonic coordinates on `face`: the tangent plane, in Earth radii. */
  gnomonic: [number, number];
  /** Unit vector of the centre, MapLibre's globe frame. */
  vec3: [number, number, number];
}

const H3_CW = [0, 3, 6, 2, 5, 1, 4, 7];
const SQRT3_2 = Math.sqrt(3) / 2;
const MAX_DIM_CII = [2, -1, 14, -1, 98, -1, 686, -1, 4802, -1, 33614, -1, 235298, -1, 1647086, -1, 11529602];
const UNIT_SCALE_CII = [1, -1, 7, -1, 49, -1, 343, -1, 2401, -1, 16807, -1, 117649, -1, 823543, -1, 5764801];

const PENT_BASE = new Set(PENTAGONS.map((p) => p[0]));

export function normalize(c: IJK): IJK {
  let [i, j, k] = c;
  if (i < 0) { j -= i; k -= i; i = 0; }
  if (j < 0) { i -= j; k -= j; j = 0; }
  if (k < 0) { i -= k; j -= k; k = 0; }
  const m = Math.min(i, j, k);
  return [i - m, j - m, k - m];
}

const lin = (c: IJK, a: IJK, b: IJK, d: IJK): IJK =>
  normalize([0, 1, 2].map((n) => c[0] * a[n] + c[1] * b[n] + c[2] * d[n]) as IJK);

export const downAp7 = (c: IJK) => lin(c, [3, 0, 1], [1, 3, 0], [0, 1, 3]);
export const downAp7r = (c: IJK) => lin(c, [3, 1, 0], [0, 3, 1], [1, 0, 3]);
const rotate60ccw = (c: IJK) => lin(c, [1, 1, 0], [0, 1, 1], [1, 0, 1]);
const rotate60cw = (c: IJK) => lin(c, [1, 0, 1], [1, 1, 0], [0, 1, 1]);

function upAp7r(c: IJK): IJK {
  const i = c[0] - c[2];
  const j = c[1] - c[2];
  return normalize([Math.round((2 * i + j) / 7), Math.round((3 * j - i) / 7), 0]);
}

/** UNIT_VECS[d] = (d >> 2, d >> 1, d) & 1. */
export const unitVec = (d: number): IJK => [(d >> 2) & 1, (d >> 1) & 1, d & 1];

const add = (a: IJK, b: IJK): IJK => normalize([a[0] + b[0], a[1] + b[1], a[2] + b[2]]);

export function ijkToHex2d(c: IJK): [number, number] {
  const i = c[0] - c[2];
  const j = c[1] - c[2];
  return [i - 0.5 * j, j * SQRT3_2];
}

/** Lattice (hex2d) at `res` → gnomonic coordinates on the face, in Earth radii. */
export function hex2dToGnomonic(v: [number, number], res: number): [number, number] {
  const s = RES0_U_GNOMONIC / SQRT7 ** res;
  const a = res % 2 ? AP7_ROT : 0;
  const c = Math.cos(a);
  const n = Math.sin(a);
  return [(v[0] * c - v[1] * n) * s, (v[0] * n + v[1] * c) * s];
}

/** A point on face f's tangent plane, MapLibre's globe frame, unit sphere. */
export function planePoint(face: number, g: [number, number]): [number, number, number] {
  const c = FACE_C64[face];
  const i = face * 3;
  return [0, 1, 2].map((k) => c[k] + g[0] * FACES.x64[i + k] + g[1] * FACES.y64[i + k]) as [
    number,
    number,
    number,
  ];
}

export function toUnit(p: number[]): [number, number, number] {
  const l = Math.hypot(p[0], p[1], p[2]);
  return [p[0] / l, p[1] / l, p[2] / l];
}

/** _adjustOverageClassII without substrate; mutates nothing, returns null when on face. */
function adjustOverage(face: number, c: IJK, res: number, pentLeading4: boolean): { face: number; ijk: IJK } | null {
  const maxDim = MAX_DIM_CII[res];
  if (c[0] + c[1] + c[2] <= maxDim) return null;
  let ijk = c;
  let quadrant: number;
  if (ijk[2] > 0) {
    if (ijk[1] > 0) quadrant = 3; // jk
    else {
      quadrant = 2; // ki
      if (pentLeading4) {
        const t = rotate60cw([ijk[0] - maxDim, ijk[1], ijk[2]]);
        ijk = normalize([t[0] + maxDim, t[1], t[2]]);
      }
    }
  } else quadrant = 1; // ij
  const [nf, ti, tj, tk, rot] = FACE_NEIGHBORS[face][quadrant];
  for (let n = 0; n < rot; n++) ijk = rotate60ccw(ijk);
  const s = UNIT_SCALE_CII[res];
  return { face: nf, ijk: add(ijk, [ti * s, tj * s, tk * s]) };
}

export function decodeCell(cell: string): DecodeTrace {
  const h = BigInt(`0x${cell}`);
  const res = Number((h >> 52n) & 15n);
  const baseCell = Number((h >> 45n) & 127n);
  const digits: number[] = [];
  for (let r = 1; r <= res; r++) digits.push(Number((h >> BigInt((15 - r) * 3)) & 7n));

  const pentagon = PENT_BASE.has(baseCell);
  const leading = digits.find((d) => d !== 0) ?? 0;
  const pentRotated = pentagon && leading === 5;
  const walked = pentRotated ? digits.map((d) => H3_CW[d]) : digits.slice();

  const [homeFace, hi, hj, hk] = BASE_CELL_HOME[baseCell];
  const homeIjk: IJK = [hi, hj, hk];

  const steps: DigitStep[] = [];
  let ijk = homeIjk;
  for (let r = 1; r <= res; r++) {
    const classIII = r % 2 === 1;
    const centre = classIII ? downAp7(ijk) : downAp7r(ijk);
    const digit = walked[r - 1];
    const next = digit >= 1 && digit <= 6 ? add(centre, unitVec(digit)) : centre;
    steps.push({ r, classIII, digit, parent: ijk, centre, ijk: next });
    ijk = next;
  }

  let face = homeFace;
  let overage: DecodeTrace["overage"] = null;
  let overageCheck: DecodeTrace["overageCheck"] = null;
  const possibleOverage = pentagon || (res > 0 && !(hi === 0 && hj === 0 && hk === 0));
  if (possibleOverage) {
    let c = ijk;
    let r = res;
    if (r % 2) {
      c = downAp7r(c);
      r++;
    }
    overageCheck = { sum: c[0] + c[1] + c[2], maxDim: MAX_DIM_CII[r], res: r };
    const walkedLeading = walked.find((d) => d !== 0) ?? 0;
    let o = adjustOverage(face, c, r, pentagon && walkedLeading === 4);
    if (o) {
      if (pentagon) {
        for (let next = adjustOverage(o.face, o.ijk, r, false); next; next = adjustOverage(o.face, o.ijk, r, false))
          o = next;
      }
      const fin = r !== res ? upAp7r(o.ijk) : o.ijk;
      overage = { face: o.face, ijk: fin };
      face = o.face;
      ijk = fin;
    }
  }

  const hex2d = ijkToHex2d(ijk);
  const gnomonic = hex2dToGnomonic(hex2d, res);
  return {
    cell,
    res,
    baseCell,
    digits,
    pentagon,
    pentRotated,
    walked,
    homeFace,
    homeIjk,
    steps,
    overage,
    overageCheck,
    face,
    ijk,
    hex2d,
    gnomonic,
    vec3: toUnit(planePoint(face, gnomonic)),
  };
}

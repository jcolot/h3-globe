import { FACE_C64, FACES, RES0_U_GNOMONIC, SQRT7 } from "./h3Math";
import {
  type DecodeTrace,
  type IJK,
  hex2dToGnomonic,
  ijkToHex2d,
  planePoint,
  toUnit,
  unitVec,
} from "./h3Decode";
import { type Line, type RGBA, type Scene, type Tri, type Vec3, toLngLat } from "./decodeLayer";

/**
 * The decode animation: what each step draws at progress t ∈ [0, 1], and
 * where the camera looks. All 3D, in MapLibre's globe frame: the face
 * planes are drawn where they are, tangent to the sphere at the face centre,
 * and the camera follows the walk up there.
 */

export type DecodeStep =
  | { kind: "icosa" }
  | { kind: "base" }
  | { kind: "digit"; r: number }
  | { kind: "overage" }
  | { kind: "gnomonic" }
  | { kind: "done" };

export function buildSteps(t: DecodeTrace): DecodeStep[] {
  return [
    { kind: "icosa" },
    { kind: "base" },
    ...t.steps.map((s) => ({ kind: "digit" as const, r: s.r })),
    ...(t.overage ? [{ kind: "overage" as const }] : []),
    { kind: "gnomonic" },
    { kind: "done" },
  ];
}

const R_EARTH = 6371008.8;
const HEX_R = 1 / Math.sqrt(3);

const WHITE: RGBA = [1, 1, 1, 0.5];
const FAINT: RGBA = [1, 1, 1, 0.2];
// The cell being followed: plain white, its fill near opaque.
const ACCENT: RGBA = [0.96, 0.96, 0.96, 1];
// The centre child: a muted grey-blue, set apart from the white.
const CENTRE: RGBA = [0.6, 0.7, 0.82, 1];
/** The ijk basis: i, j, k. */
export const AXIS_COLORS: RGBA[] = [
  [1, 0.36, 0.36, 1],
  [0.4, 0.9, 0.45, 1],
  [0.45, 0.6, 1, 1],
];
export const AXIS_CSS = AXIS_COLORS.map(([r, g, b]) => `rgb(${r * 255}, ${g * 255}, ${b * 255})`);

const alpha = (c: RGBA, a: number): RGBA => [c[0], c[1], c[2], c[3] * a];
const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
/** 0 → 1 over [a, b] of t, eased. */
const phase = (t: number, a: number, b: number) => {
  const x = clamp01((t - a) / (b - a));
  return x * x * (3 - 2 * x);
};
const lerp3 = (a: Vec3, b: Vec3, s: number): Vec3 => [
  a[0] + (b[0] - a[0]) * s,
  a[1] + (b[1] - a[1]) * s,
  a[2] + (b[2] - a[2]) * s,
];

/** Centre of the cell ijk at res on face's plane. */
export function cellPoint(face: number, res: number, ijk: IJK): Vec3 {
  return planePoint(face, hex2dToGnomonic(ijkToHex2d(ijk), res));
}

/** The cell's six corners on the face plane, scaled about its centre by s. */
function hexCorners(face: number, res: number, ijk: IJK, s = 1): Vec3[] {
  const [cx, cy] = ijkToHex2d(ijk);
  return Array.from({ length: 6 }, (_, k) => {
    const a = Math.PI / 6 + (k * Math.PI) / 3;
    return planePoint(face, hex2dToGnomonic([cx + HEX_R * s * Math.cos(a), cy + HEX_R * s * Math.sin(a)], res));
  });
}

function ring(pts: Vec3[], color: RGBA, width: number, out: Line[]) {
  pts.forEach((a, k) => out.push({ a, b: pts[(k + 1) % pts.length], color, width }));
}

function fan(pts: Vec3[], color: RGBA, out: Tri[]) {
  const c = pts.reduce<Vec3>((m, p) => [m[0] + p[0] / pts.length, m[1] + p[1] / pts.length, m[2] + p[2] / pts.length], [0, 0, 0]);
  pts.forEach((a, k) => out.push({ p: [c, a, pts[(k + 1) % pts.length]], color }));
}

/** Straight segment a → b in n pieces, so a long edge near the camera clips piecewise. */
function segment(a: Vec3, b: Vec3, color: RGBA, width: number, out: Line[], n = 12) {
  for (let i = 0; i < n; i++) out.push({ a: lerp3(a, b, i / n), b: lerp3(a, b, (i + 1) / n), color, width });
}

/** Face f's triangle on its tangent plane: the res 0 lattice points (2,0,0), (0,2,0), (0,0,2). */
export function faceTriangle(f: number): Vec3[] {
  return [
    cellPoint(f, 0, [2, 0, 0]),
    cellPoint(f, 0, [0, 2, 0]),
    cellPoint(f, 0, [0, 0, 2]),
  ];
}

const FACE_TRIS = Array.from({ length: 20 }, (_, f) => faceTriangle(f));

function icosahedron(build: number, highlight: number | null, dim: number, lines: Line[], tris: Tri[]) {
  for (let f = 0; f < 20; f++) {
    // Faces arrive one by one, each growing out of its tangent point.
    const s = phase(build, (f / 20) * 0.7, (f / 20) * 0.7 + 0.3);
    if (s <= 0) continue;
    const c = FACE_C64[f] as Vec3;
    const tri = FACE_TRIS[f].map((p) => lerp3(c, p, s));
    const hot = f === highlight;
    tris.push({ p: tri as [Vec3, Vec3, Vec3], color: hot ? alpha(ACCENT, 0.1 * s) : [1, 1, 1, 0.035 * s * dim] });
    const col = hot ? ACCENT : alpha(WHITE, dim * s);
    for (let k = 0; k < 3; k++) segment(tri[k], tri[(k + 1) % 3], col, hot ? 2 : 1.2, lines);
  }
}

/** Arrow from → tip in face f's plane, head h long. */
function arrow(f: number, from: Vec3, tip: Vec3, h: number, color: RGBA, width: number, lines: Line[], n = 1) {
  segment(from, tip, color, width, lines, n);
  const len = Math.hypot(tip[0] - from[0], tip[1] - from[1], tip[2] - from[2]);
  if (len < 1e-15) return;
  const dir: Vec3 = [(tip[0] - from[0]) / len, (tip[1] - from[1]) / len, (tip[2] - from[2]) / len];
  const nrm = FACE_C64[f];
  const side: Vec3 = toUnit([
    dir[1] * nrm[2] - dir[2] * nrm[1],
    dir[2] * nrm[0] - dir[0] * nrm[2],
    dir[0] * nrm[1] - dir[1] * nrm[0],
  ]);
  for (const sg of [-1, 1]) {
    segment(tip, [
      tip[0] - dir[0] * h + side[0] * h * 0.6 * sg,
      tip[1] - dir[1] * h + side[1] * h * 0.6 * sg,
      tip[2] - dir[2] * h + side[2] * h * 0.6 * sg,
    ], color, width, lines, 1);
  }
}

/**
 * Face f's i, j, k basis, drawn large: from the face centre to the res 0
 * lattice points (1,0,0), (0,1,0), (0,0,1), grown by s.
 */
function basis(f: number, s: number, a: number, width: number, lines: Line[]) {
  if (s <= 0 || a <= 0) return;
  const c = FACE_C64[f] as Vec3;
  const units: IJK[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  units.forEach((u, k) => {
    const tip = lerp3(c, cellPoint(f, 0, u), s);
    arrow(f, c, tip, 0.06 * s, alpha(AXIS_COLORS[k], a), width, lines, 8);
  });
}

/** A small hexagonal dot at p on face f's plane, `radius` in globe radii. */
function dot(f: number, p: Vec3, radius: number, color: RGBA, tris: Tri[]) {
  const i = f * 3;
  const pts = Array.from({ length: 6 }, (_, k): Vec3 => {
    const a = (k * Math.PI) / 3;
    const c = Math.cos(a) * radius;
    const n = Math.sin(a) * radius;
    return [0, 1, 2].map((m) => p[m] + c * FACES.x64[i + m] + n * FACES.y64[i + m]) as Vec3;
  });
  fan(pts, color, tris);
}

/**
 * The walk so far, up to res r − 1: every earlier cell outlined, fainter the
 * older, and its lattice point marked, the points joined into the path.
 * Dots are sized for res r, so they stay readable however far up they sit.
 */
function walkSoFar(trace: DecodeTrace, r: number, lines: Line[], tris: Tri[]) {
  const home = trace.homeFace;
  const cells: { res: number; ijk: IJK }[] = [{ res: 0, ijk: trace.homeIjk }];
  for (const s of trace.steps.slice(0, r - 1)) cells.push({ res: s.r, ijk: s.ijk });
  const dotR = (0.12 * HEX_R * RES0_U_GNOMONIC) / SQRT7 ** r;
  const points = cells.map((c) => cellPoint(home, c.res, c.ijk));
  cells.forEach((c, n) => {
    const age = r - 1 - c.res; // 0: the parent
    if (age > 0) {
      const pts = hexCorners(home, c.res, c.ijk);
      // Old cells are large next to the view: cut their edges so they clip piecewise.
      pts.forEach((a, k) => segment(a, pts[(k + 1) % 6], alpha(WHITE, Math.max(0.25, 0.8 - 0.12 * age)), 1.5, lines, 16));
    }
    dot(home, points[n], dotR, alpha(ACCENT, 0.9), tris);
  });
  for (let n = 1; n < points.length; n++) segment(points[n - 1], points[n], alpha(WHITE, 0.6), 1.5, lines, 4);
}

/** A face's triangle outline, finely cut: from close up only a short stretch is in view. */
function faceEdges(f: number, color: RGBA, lines: Line[]) {
  const tri = FACE_TRIS[f];
  for (let k = 0; k < 3; k++) segment(tri[k], tri[(k + 1) % 3], color, 1.5, lines, 256);
}

/** The res 0 lattice on a face: every base cell position with i + j + k ≤ 2. */
const RES0_IJK: IJK[] = [];
for (let i = 0; i <= 2; i++) for (let j = 0; j <= 2; j++) for (let k = 0; k <= 2; k++) {
  if (i + j + k <= 2 && Math.min(i, j, k) === 0) RES0_IJK.push([i, j, k]);
}

/** Centre child and its six neighbours at res r around a centre ijk. */
function aperture(centre: IJK): IJK[] {
  const out: IJK[] = [centre];
  for (let d = 1; d <= 6; d++) {
    const u = unitVec(d);
    out.push([centre[0] + u[0], centre[1] + u[1], centre[2] + u[2]]);
  }
  return out;
}

/** The second ring around a centre, for context. */
function ring2(centre: IJK): IJK[] {
  const seen = new Set<string>();
  const key = (c: IJK) => {
    const m = Math.min(...c);
    return `${c[0] - m},${c[1] - m},${c[2] - m}`;
  };
  const first = aperture(centre);
  first.forEach((c) => seen.add(key(c)));
  const out: IJK[] = [];
  for (const c of first.slice(1)) {
    for (const n of aperture(c).slice(1)) {
      if (!seen.has(key(n))) {
        seen.add(key(n));
        out.push(n);
      }
    }
  }
  return out;
}

export function sceneAt(trace: DecodeTrace, steps: DecodeStep[], index: number, t: number): Scene {
  const step = steps[index];
  const lines: Line[] = [];
  const tris: Tri[] = [];
  const home = trace.homeFace;
  const res = trace.res;
  const final = cellPoint(trace.face, res, trace.ijk);
  let focus: Vec3 = toUnit(final);
  let occlude = true;

  // The cell where the walk stands at the end of digit step r (r = 0: the base cell).
  const walkIjk = (r: number): IJK => (r === 0 ? trace.homeIjk : trace.steps[r - 1].ijk);

  switch (step.kind) {
    case "icosa": {
      icosahedron(t, null, 1, lines, tris);
      // Once the faces are up, each face's own ijk basis.
      const g = phase(t, 0.75, 1);
      for (let f = 0; f < 20; f++) basis(f, g, 0.85, 3, lines);
      focus = toUnit(final);
      break;
    }
    case "base": {
      icosahedron(1, home, 1, lines, tris);
      for (let f = 0; f < 20; f++) if (f !== home) basis(f, 1, 0.3 * (1 - phase(t, 0, 0.3)), 2, lines);
      basis(home, 1, 1, 4, lines);
      const a = phase(t, 0.25, 0.6);
      for (const c of RES0_IJK) ring(hexCorners(home, 0, c), alpha(WHITE, a), 1.2, lines);
      const b = phase(t, 0.55, 0.9);
      const hex = hexCorners(home, 0, trace.homeIjk);
      fan(hex, alpha(ACCENT, 0.7 * b), tris);
      ring(hex, alpha(ACCENT, b), 2.5, lines);
      focus = toUnit(FACE_C64[home] as Vec3);
      break;
    }
    case "digit": {
      occlude = step.r <= 2;
      if (step.r <= 2) icosahedron(1, home, 0.6, lines, tris);
      // Closer in, the home face's edges alone, so the walk can be seen nearing them.
      else faceEdges(home, alpha(ACCENT, 0.7), lines);
      const s = trace.steps[step.r - 1];
      const r = s.r;
      walkSoFar(trace, r, lines, tris);
      // The parent, a resolution up, stays outlined while its children appear.
      const parent = hexCorners(home, r - 1, s.parent);
      ring(parent, alpha(ACCENT, 1 - 0.5 * phase(t, 0.6, 1)), 2.5, lines);
      fan(parent, alpha(ACCENT, 0.18 * (1 - phase(t, 0, 0.4))), tris);

      const a = phase(t, 0.05, 0.35);
      for (const c of ring2(s.centre)) ring(hexCorners(home, r, c), alpha(FAINT, a), 1, lines);
      for (const c of aperture(s.centre)) ring(hexCorners(home, r, c), alpha(WHITE, a), 1.4, lines);

      // Centre child, from downAp7 / downAp7r.
      const b = phase(t, 0.3, 0.5);
      const ch = hexCorners(home, r, s.centre);
      fan(ch, alpha(CENTRE, 0.3 * b * (s.digit ? 1 - phase(t, 0.75, 1) * 0.6 : 1)), tris);
      ring(ch, alpha(CENTRE, b), 2, lines);

      // The digit's unit vector to the child.
      const from = cellPoint(home, r, s.centre);
      const to = cellPoint(home, r, s.ijk);
      const m = phase(t, 0.5, 0.85);
      // Drawn as its i, j, k unit components, head to tail, in the axis colours.
      if (s.digit && m > 0) {
        const u = unitVec(s.digit);
        const h = Math.hypot(to[0] - from[0], to[1] - from[1], to[2] - from[2]) * 0.22;
        const parts = [0, 1, 2].filter((k) => u[k]);
        let at: IJK = [...s.centre];
        parts.forEach((k, n) => {
          const g = Math.min(1, Math.max(0, m * parts.length - n));
          if (g <= 0) return;
          const next: IJK = [...at];
          next[k] += 1;
          const p0 = cellPoint(home, r, at);
          arrow(home, p0, lerp3(p0, cellPoint(home, r, next), g), h, AXIS_COLORS[k], 3, lines);
          at = next;
        });
      }
      const c = phase(t, 0.8, 1);
      const child = hexCorners(home, r, s.ijk);
      fan(child, alpha(ACCENT, 0.7 * c), tris);
      ring(child, alpha(ACCENT, c), 2.5, lines);
      focus = toUnit(cellPoint(home, r, s.centre));
      break;
    }
    case "overage": {
      occlude = true;
      if (res <= 2) icosahedron(1, trace.face, 0.6, lines, tris);
      const o = trace.overage!;
      const fromHex = hexCorners(home, res, walkIjk(res));
      const toHex = hexCorners(o.face, res, o.ijk);
      // Both faces' edges near the cell, then the hexagon hops across.
      faceEdges(home, WHITE, lines);
      faceEdges(o.face, ACCENT, lines);
      const m = phase(t, 0.3, 0.8);
      const hex = fromHex.map((p, k) => lerp3(p, toHex[k], m));
      fan(hex, alpha(ACCENT, 0.7), tris);
      ring(hex, ACCENT, 2.5, lines);
      focus = toUnit(lerp3(cellPoint(home, res, walkIjk(res)), final, m));
      break;
    }
    case "gnomonic":
    case "done": {
      const m = step.kind === "done" ? 1 : phase(t, 0.3, 0.9);
      occlude = true;
      if (res <= 2) icosahedron(1, trace.face, 0.6 * (1 - m), lines, tris);
      else if (step.kind === "gnomonic") {
        const fade = 1 - phase(t, 0.85, 1);
        if (trace.overage) faceEdges(trace.homeFace, alpha(WHITE, fade), lines);
        faceEdges(trace.face, alpha(ACCENT, 0.8 * fade), lines);
      }
      const plane = hexCorners(trace.face, res, trace.ijk);
      const ground = plane.map(toUnit);
      // Rays from the Earth's centre through the plane's corners.
      if (step.kind === "gnomonic") {
        const ra = phase(t, 0, 0.3) * (1 - phase(t, 0.85, 1));
        for (const p of plane) segment(p, [p[0] * 0.98, p[1] * 0.98, p[2] * 0.98], alpha(CENTRE, ra), 1.2, lines, 1);
        for (const p of plane) segment([0, 0, 0], p, alpha(CENTRE, ra * 0.5), 1, lines, 24);
        ring(plane, alpha(WHITE, 1 - m * 0.6), 1.5, lines);
      }
      const hex = plane.map((p, k) => lerp3(p, ground[k], m));
      fan(hex, alpha(ACCENT, 0.7), tris);
      ring(hex, ACCENT, 2.5, lines);
      focus = toUnit(final);
      break;
    }
  }
  return { lines, tris, focus, occlude };
}

/** Zoom at which `metres` spans `px` screen pixels at latitude lat (degrees). */
function zoomFor(metres: number, px: number, lat: number): number {
  const mpp = metres / px;
  return Math.log2((2 * Math.PI * R_EARTH * Math.cos((lat * Math.PI) / 180)) / (512 * mpp));
}

export interface DecodeCamera {
  /** The 3D point to put at the centre of the view: on the ground or up on a face plane. */
  focus: Vec3;
  /** Zoom as it would be with `focus` on the ground: sets the scale at the focus. */
  zoom: number;
  pitch: number;
  bearing: number;
  /** Large moves fly; small ones ease. */
  fly: boolean;
}

/** Camera for a step: looking at the point of the plane where it happens. */
export function cameraFor(trace: DecodeTrace, steps: DecodeStep[], index: number, viewPx: number): DecodeCamera {
  const step = steps[index];
  // A res-r cell is this wide on its face plane, in metres.
  const cellM = (r: number) => (2 * HEX_R * 0.381966011250105 * R_EARTH) / Math.sqrt(7) ** r;
  const fit = (p: Vec3, r: number, cells: number) => ({
    focus: p,
    zoom: zoomFor(cellM(r) * cells, viewPx, toLngLat(p)[1]),
  });
  switch (step.kind) {
    case "icosa": {
      const focus = toUnit(cellPoint(trace.face, trace.res, trace.ijk));
      return { focus, zoom: zoomFor(R_EARTH * 3.4, viewPx, toLngLat(focus)[1]), pitch: 0, bearing: 0, fly: true };
    }
    case "base":
      // The face plane touches the sphere at the face centre.
      return { ...fit(FACE_C64[trace.homeFace] as Vec3, 0, 5.5), pitch: 25, bearing: 0, fly: true };
    case "digit": {
      const s = trace.steps[step.r - 1];
      return { ...fit(cellPoint(trace.homeFace, s.r, s.centre), s.r, 10), pitch: 30, bearing: 0, fly: step.r === 1 };
    }
    case "overage":
    case "gnomonic": {
      // Every face involved, whole: the home face and the one the cell moved to.
      const faces = [...new Set([trace.homeFace, trace.face])];
      const corners = faces.flatMap((f) => FACE_TRIS[f]);
      const focus = toUnit(corners.reduce<Vec3>((m, p) => [m[0] + p[0], m[1] + p[1], m[2] + p[2]], [0, 0, 0]));
      const extent = Math.max(...corners.map((p) => Math.hypot(p[0] - focus[0], p[1] - focus[1], p[2] - focus[2]))) * 2 * R_EARTH;
      return { focus, zoom: zoomFor(extent * 1.25, viewPx, toLngLat(focus)[1]), pitch: 0, bearing: 0, fly: true };
    }
    case "done":
      return { ...fit(toUnit(cellPoint(trace.face, trace.res, trace.ijk)), trace.res, 6), pitch: 0, bearing: 0, fly: true };
  }
}

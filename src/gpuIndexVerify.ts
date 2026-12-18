import * as h3 from "h3-js";
import { GpuIndexer, makeJob } from "./gpuIndex";
import { FACE_C64, RES0_U_GNOMONIC, SQRT7, toSphere } from "./h3Math";

/**
 * Checks GpuIndexer against h3-js latLngToCell. Three kinds of points, each
 * anchored a little away from itself (as a tile centre would be):
 * uniform over the globe, clustered on the 12 pentagons, and hugging
 * icosahedron edges. A mismatch whose cell neighbours h3-js's is float
 * rounding on a cell boundary; anything else is a logic error.
 */

export interface VerifyReport {
  total: number;
  match: number;
  /** GPU cell is a neighbour of h3-js's: a point within rounding of a boundary. */
  boundary: number;
  wrong: number;
  byKind: Record<string, { total: number; match: number; boundary: number; wrong: number }>;
  examples: { kind: string; lat: number; lng: number; res: number; gpu: string; cpu: string }[];
  ms: number;
}

type V3 = [number, number, number];

function norm(v: number[]): V3 {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
}

function latLngDeg(p: number[]): [number, number] {
  return [(Math.asin(Math.max(-1, Math.min(1, p[1]))) * 180) / Math.PI, (Math.atan2(p[0], p[2]) * 180) / Math.PI];
}

function randomUnit(rand: () => number): V3 {
  const z = rand() * 2 - 1;
  const t = rand() * 2 * Math.PI;
  const r = Math.sqrt(1 - z * z);
  return [r * Math.cos(t), z, r * Math.sin(t)];
}

/** p moved by up to `angle` radians in a random direction. */
function jitter(p: V3, angle: number, rand: () => number): V3 {
  const q = randomUnit(rand);
  const d = q[0] * p[0] + q[1] * p[1] + q[2] * p[2];
  const t = norm([q[0] - d * p[0], q[1] - d * p[1], q[2] - d * p[2]]);
  const a = angle * Math.sqrt(rand());
  return norm([p[0] * Math.cos(a) + t[0] * Math.sin(a), p[1] * Math.cos(a) + t[1] * Math.sin(a), p[2] * Math.cos(a) + t[2] * Math.sin(a)]);
}

/** Approximate cell spacing at `res`, radians. */
const cellAngle = (res: number) => RES0_U_GNOMONIC / SQRT7 ** res;

function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function verifyGpuIndex(indexer: GpuIndexer, perKind = 20000, seed = 1): VerifyReport {
  const t0 = performance.now();
  const rand = mulberry32(seed);
  const points: { kind: string; p: V3; anchor: V3; res: number }[] = [];
  const randRes = () => Math.floor(rand() * 16);
  // Anchor up to ~1000 cells away: the far edge of a tile at the zooms that show `res`.
  const anchorNear = (p: V3, res: number) => jitter(p, Math.min(0.3, 1000 * cellAngle(res)), rand);

  for (let k = 0; k < perKind; k++) {
    const res = randRes();
    const p = randomUnit(rand);
    points.push({ kind: "global", p, anchor: anchorNear(p, res), res });
  }

  const pentagons = h3.getPentagons(0).map((c) => {
    const [lat, lng] = h3.cellToLatLng(c);
    return toSphere((lat * Math.PI) / 180, (lng * Math.PI) / 180);
  });
  for (let k = 0; k < perKind; k++) {
    const res = randRes();
    const c = pentagons[k % 12];
    const p = jitter(c, 4 * cellAngle(res), rand);
    points.push({ kind: "pentagon", p, anchor: anchorNear(c, res), res });
  }

  // Points on the plane equidistant from two adjacent face centres, nudged by a few cells.
  const pairs: [number, number][] = [];
  for (let a = 0; a < 20; a++)
    for (let b = a + 1; b < 20; b++) {
      const d = FACE_C64[a][0] * FACE_C64[b][0] + FACE_C64[a][1] * FACE_C64[b][1] + FACE_C64[a][2] * FACE_C64[b][2];
      if (d > 0.7) pairs.push([a, b]); // edge-adjacent faces: cos ≈ 0.745
    }
  for (let k = 0; k < perKind; k++) {
    const res = randRes();
    const [a, b] = pairs[k % pairs.length];
    const n = norm([0, 1, 2].map((i) => FACE_C64[a][i] - FACE_C64[b][i]));
    const mid = norm([0, 1, 2].map((i) => FACE_C64[a][i] + FACE_C64[b][i]));
    // Along the shared edge (±~0.5 rad from its midpoint), then off it.
    const along = norm([n[1] * mid[2] - n[2] * mid[1], n[2] * mid[0] - n[0] * mid[2], n[0] * mid[1] - n[1] * mid[0]]);
    const s = (rand() - 0.5) * 1.0;
    const e = norm([0, 1, 2].map((i) => mid[i] * Math.cos(s) + along[i] * Math.sin(s)));
    const p = jitter(e, 3 * cellAngle(res), rand);
    points.push({ kind: "edge", p, anchor: anchorNear(e, res), res });
  }

  const gpu = indexer.run(points.map((q) => makeJob(q.p, q.anchor, q.res)));

  const report: VerifyReport = { total: 0, match: 0, boundary: 0, wrong: 0, byKind: {}, examples: [], ms: 0 };
  points.forEach((q, k) => {
    const [lat, lng] = latLngDeg(q.p);
    const cpu = h3.latLngToCell(lat, lng, q.res);
    const kind = (report.byKind[q.kind] ??= { total: 0, match: 0, boundary: 0, wrong: 0 });
    report.total++;
    kind.total++;
    if (gpu[k] === cpu) {
      report.match++;
      kind.match++;
      return;
    }
    const near = h3.isValidCell(gpu[k]) && h3.areNeighborCells(gpu[k], cpu);
    if (near) {
      report.boundary++;
      kind.boundary++;
    } else {
      report.wrong++;
      kind.wrong++;
    }
    if (report.examples.length < 20 && (!near || report.examples.length < 5))
      report.examples.push({ kind: q.kind, lat, lng, res: q.res, gpu: gpu[k], cpu });
  });
  report.ms = Math.round(performance.now() - t0);
  return report;
}

import { FACE_IJK_BASE_CELLS, PENTAGONS } from "./h3Tables";
import { apply, FACE_C64, gnomonic, nearestFace, resMatrix64 } from "./h3Math";

/**
 * latLngToCell on the GPU: the full 64-bit H3 index, computed by a WebGL2
 * vertex shader and read back through transform feedback.
 *
 * Precision split, as in the grid layer's anchored tiles. The CPU, in
 * doubles, picks the point's icosahedron face and snaps an anchor (a tile
 * centre, the view centre…) to its nearest lattice cell at the target
 * resolution: an exact integer (i0, j0) plus a small float phase. The GPU
 * gets only the point's small gnomonic offset from that anchor, finds the
 * nearest lattice cell to phase + offset in float32, adds the integer anchor
 * back, and does everything else in exact integer arithmetic: aperture-7
 * digits, base cell lookup, pentagon rotations, bit packing.
 *
 * Ported from uber/h3 v4.5.0 (h3Index.c _faceIjkToH3, coordijk.h), the core
 * h3-js 4.5.0 wraps. Runs on its own small context, so MapLibre's GL state
 * is never touched.
 */

export interface IndexJob {
  face: number;
  res: number;
  /** Integer lattice anchor at `res`, H3 ij axes. */
  i0: number;
  j0: number;
  /** Anchor's offset from (i0, j0), lattice units. */
  ph: [number, number];
  /** Point's gnomonic offset from the anchor, on `face`. */
  dg: [number, number];
}

const SQRT3_2 = Math.sqrt(3) / 2;

/** Nearest H3 lattice cell (ij, k = 0) to gnomonic g on a face at `res`, and the offset from it. */
export function latticeAnchor(g: [number, number], res: number) {
  const v = apply(resMatrix64(res), g);
  // H3 hex2d: x = i − j/2, y = j·√3/2.
  const jf = v[1] / SQRT3_2;
  const fi = Math.floor(v[0] + jf / 2);
  const fj = Math.floor(jf);
  let best = { i0: fi, j0: fj, ph: [0, 0] as [number, number] };
  let bd = Infinity;
  for (let di = 0; di <= 1; di++) {
    for (let dj = 0; dj <= 1; dj++) {
      const i = fi + di;
      const j = fj + dj;
      const dx = v[0] - (i - j / 2);
      const dy = v[1] - j * SQRT3_2;
      const d = dx * dx + dy * dy;
      if (d < bd) {
        bd = d;
        best = { i0: i, j0: j, ph: [dx, dy] };
      }
    }
  }
  return best;
}

/**
 * Job for unit vector p (doubles), anchored at unit vector `anchor`: p's own
 * face, the anchor projected onto it. An anchor too far round the face falls
 * back to p itself.
 */
export function makeJob(p: number[], anchor: number[], res: number): IndexJob {
  const face = nearestFace(p);
  const c = FACE_C64[face];
  const a = anchor[0] * c[0] + anchor[1] * c[1] + anchor[2] * c[2] > 0.5 ? anchor : p;
  const g0 = gnomonic(a, face);
  const g = gnomonic(p, face);
  const { i0, j0, ph } = latticeAnchor(g0, res);
  return { face, res, i0, j0, ph, dg: [g[0] - g0[0], g[1] - g0[1]] };
}

/**
 * GLSL ES 3.00: H3's encoding from a face and exact ijk at `res` to the
 * 64-bit index as uvec2(hi, lo), plus the nearest H3 lattice cell to a
 * small 2D lattice position. Needs highp int and usampler2D precision; bind
 * the tables with uploadH3Tables.
 */
export const H3_ENCODE_GLSL = `
uniform highp usampler2D u_bc; // faceIjkBaseCells, 540 × 1: baseCell | ccwRot60 << 8
uniform ivec3 u_pent[12];      // pentagon base cell, cw-offset faces

const int H3_CCW[8] = int[8](0, 5, 3, 1, 6, 4, 2, 7);
const int H3_CW[8] = int[8](0, 3, 6, 2, 5, 1, 4, 7);

ivec3 ijkNormalize(ivec3 c) {
  if (c.x < 0) { c.y -= c.x; c.z -= c.x; c.x = 0; }
  if (c.y < 0) { c.x -= c.y; c.z -= c.y; c.y = 0; }
  if (c.z < 0) { c.x -= c.z; c.y -= c.z; c.z = 0; }
  return c - min(c.x, min(c.y, c.z));
}

// lround(n / 7): n / 7 is never a tie, so nearest.
int div7(int n) { return n >= 0 ? (n + 3) / 7 : -((3 - n) / 7); }

ivec3 upAp7(ivec3 c) {
  int i = c.x - c.z, j = c.y - c.z;
  return ijkNormalize(ivec3(div7(3 * i - j), div7(i + 2 * j), 0));
}
ivec3 upAp7r(ivec3 c) {
  int i = c.x - c.z, j = c.y - c.z;
  return ijkNormalize(ivec3(div7(2 * i + j), div7(3 * j - i), 0));
}
ivec3 downAp7(ivec3 c) {
  return ijkNormalize(c.x * ivec3(3, 0, 1) + c.y * ivec3(1, 3, 0) + c.z * ivec3(0, 1, 3));
}
ivec3 downAp7r(ivec3 c) {
  return ijkNormalize(c.x * ivec3(3, 1, 0) + c.y * ivec3(0, 3, 1) + c.z * ivec3(1, 0, 3));
}
// UNIT_VECS[d] = (d >> 2, d >> 1, d) & 1.
int unitDigit(ivec3 c) {
  c = ijkNormalize(c);
  if (any(greaterThan(c, ivec3(1)))) return 7;
  return c.x * 4 + c.y * 2 + c.z;
}

// Nearest H3 lattice cell (hex2d x = i − j/2, y = j·√3/2) to v.
ivec2 nearestIJ(vec2 v) {
  float jf = v.y / 0.8660254037844386;
  ivec2 b = ivec2(floor(vec2(v.x + 0.5 * jf, jf)));
  ivec2 cell = b;
  float bd = 1e30;
  for (int k = 0; k < 4; k++) {
    ivec2 ij = b + ivec2(k & 1, k >> 1);
    vec2 d = v - vec2(float(ij.x) - 0.5 * float(ij.y), float(ij.y) * 0.8660254037844386);
    float dd = dot(d, d);
    if (dd < bd) { bd = dd; cell = ij; }
  }
  return cell;
}

// _faceIjkToH3. uvec2(0) is H3_NULL.
uvec2 h3Encode(int face, int res, ivec3 ijk) {
  ijk = ijkNormalize(ijk);
  int dg[16];
  for (int r = 0; r < 16; r++) dg[r] = 7;
  // Digits from the finest resolution up.
  for (int r = res - 1; r >= 0; r--) {
    ivec3 last = ijk;
    ivec3 centre;
    if (((r + 1) & 1) == 1) { ijk = upAp7(ijk); centre = downAp7(ijk); }
    else { ijk = upAp7r(ijk); centre = downAp7r(ijk); }
    dg[r + 1] = unitDigit(last - centre);
  }
  if (any(greaterThan(ijk, ivec3(2))) || any(lessThan(ijk, ivec3(0)))) return uvec2(0u);
  uint t = texelFetch(u_bc, ivec2(face * 27 + ijk.x * 9 + ijk.y * 3 + ijk.z, 0), 0).r;
  int bc = int(t & 255u);
  int rots = int(t >> 8);

  bool pent = false;
  bool cwOffset = false;
  for (int i = 0; i < 12; i++) {
    if (u_pent[i].x == bc) { pent = true; cwOffset = u_pent[i].y == face || u_pent[i].z == face; }
  }
  if (pent) {
    // Force rotation out of the deleted k-axes subsequence.
    int lead = 0;
    for (int r = 1; r <= res; r++) { if (dg[r] != 0) { lead = dg[r]; break; } }
    if (lead == 1) {
      for (int r = 1; r <= res; r++) dg[r] = cwOffset ? H3_CW[dg[r]] : H3_CCW[dg[r]];
    }
    for (int n = 0; n < rots; n++) {
      // _h3RotatePent60ccw
      bool found = false;
      for (int r = 1; r <= res; r++) {
        dg[r] = H3_CCW[dg[r]];
        if (!found && dg[r] != 0) {
          found = true;
          if (dg[r] == 1) {
            for (int s = 1; s <= res; s++) dg[s] = H3_CCW[dg[s]];
          }
        }
      }
    }
  } else {
    for (int n = 0; n < rots; n++) {
      for (int r = 1; r <= res; r++) dg[r] = H3_CCW[dg[r]];
    }
  }

  // Mode 1 at bit 59, res at 52, base cell at 45, digit r at (15 − r)·3.
  uint hi = (1u << 27) | (uint(res) << 20) | (uint(bc) << 13);
  uint lo = 0u;
  for (int r = 1; r <= 15; r++) {
    uint d = uint(dg[r]);
    int o = (15 - r) * 3;
    if (o >= 32) hi |= d << uint(o - 32);
    else if (o <= 29) lo |= d << uint(o);
    else { lo |= (d & 3u) << 30; hi |= d >> 2; }
  }
  return uvec2(hi, lo);
}
`;

/**
 * Sets the table uniforms of `program` (which must be in use) and, unless an
 * `existing` one is passed, creates the base-cell texture on `unit`. Returns
 * the texture, owned by the caller; bind it on `unit` before drawing.
 */
export function uploadH3Tables(
  gl: WebGL2RenderingContext,
  program: WebGLProgram,
  unit: number,
  existing?: WebGLTexture,
): WebGLTexture {
  gl.uniform1i(gl.getUniformLocation(program, "u_bc"), unit);
  gl.uniform3iv(gl.getUniformLocation(program, "u_pent"), new Int32Array(PENTAGONS.flat()));
  if (existing) return existing;
  const tex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16UI, FACE_IJK_BASE_CELLS.length, 1, 0, gl.RED_INTEGER, gl.UNSIGNED_SHORT, FACE_IJK_BASE_CELLS);
  return tex;
}

const VERTEX = `#version 300 es
precision highp float;
precision highp int;

uniform mat2 u_M[16]; // gnomonic → lattice, per resolution

in vec2 a_dg;
in vec2 a_ph;
in ivec2 a_ij0;
in ivec2 a_faceRes;

flat out uvec2 v_index; // hi, lo
${H3_ENCODE_GLSL}
void main() {
  // Nearest lattice cell to the small relative position, then the exact anchor.
  ivec2 cell = nearestIJ(a_ph + u_M[a_faceRes.y] * a_dg);
  v_index = h3Encode(a_faceRes.x, a_faceRes.y, ivec3(a_ij0 + cell, 0));
  gl_Position = vec4(0.0);
}`;

const FRAGMENT = `#version 300 es
precision mediump float;
out vec4 o;
void main() { o = vec4(0.0); }`;

export function indexToHex(hi: number, lo: number): string {
  if (!hi && !lo) return "0";
  return hi.toString(16) + lo.toString(16).padStart(8, "0");
}

export class GpuIndexer {
  private gl: WebGL2RenderingContext;
  private program: WebGLProgram;
  private loc: Record<string, number>;

  constructor() {
    const gl = document.createElement("canvas").getContext("webgl2");
    if (!gl) throw new Error("WebGL2 unavailable");
    this.gl = gl;
    const shader = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
      return s;
    };
    const program = gl.createProgram()!;
    gl.attachShader(program, shader(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FRAGMENT));
    gl.transformFeedbackVaryings(program, ["v_index"], gl.SEPARATE_ATTRIBS);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? "link");
    this.program = program;
    this.loc = Object.fromEntries(
      ["a_dg", "a_ph", "a_ij0", "a_faceRes"].map((n) => [n, gl.getAttribLocation(program, n)]),
    );

    gl.useProgram(program);
    uploadH3Tables(gl, program, 0);
    const mats = new Float32Array(64);
    for (let r = 0; r < 16; r++) mats.set(resMatrix64(r), r * 4);
    gl.uniformMatrix2fv(gl.getUniformLocation(program, "u_M"), false, mats);
  }

  /** H3 indices (hex strings, as h3-js returns them) for the jobs, in order. */
  run(jobs: IndexJob[]): string[] {
    const { gl, loc } = this;
    const n = jobs.length;
    if (!n) return [];
    const dg = new Float32Array(n * 2);
    const ph = new Float32Array(n * 2);
    const ij0 = new Int32Array(n * 2);
    const faceRes = new Int32Array(n * 2);
    jobs.forEach((j, k) => {
      dg.set(j.dg, k * 2);
      ph.set(j.ph, k * 2);
      ij0.set([j.i0, j.j0], k * 2);
      faceRes.set([j.face, j.res], k * 2);
    });

    gl.useProgram(this.program);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buffers: WebGLBuffer[] = [];
    const attrib = (name: string, data: Float32Array | Int32Array) => {
      const buf = gl.createBuffer()!;
      buffers.push(buf);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc[name]);
      if (data instanceof Int32Array) gl.vertexAttribIPointer(loc[name], 2, gl.INT, 0, 0);
      else gl.vertexAttribPointer(loc[name], 2, gl.FLOAT, false, 0, 0);
    };
    attrib("a_dg", dg);
    attrib("a_ph", ph);
    attrib("a_ij0", ij0);
    attrib("a_faceRes", faceRes);

    const out = gl.createBuffer()!;
    gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, out);
    gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, n * 8, gl.STREAM_READ);
    const tf = gl.createTransformFeedback();
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, tf);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, out);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.beginTransformFeedback(gl.POINTS);
    gl.drawArrays(gl.POINTS, 0, n);
    gl.endTransformFeedback();
    gl.disable(gl.RASTERIZER_DISCARD);
    // WebGL refuses a read while the buffer is still bound for feedback.
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null);
    gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, null);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);

    const result = new Uint32Array(n * 2);
    gl.bindBuffer(gl.COPY_READ_BUFFER, out);
    gl.getBufferSubData(gl.COPY_READ_BUFFER, 0, result);

    gl.bindVertexArray(null);
    gl.deleteVertexArray(vao);
    gl.deleteTransformFeedback(tf);
    for (const b of [...buffers, out]) gl.deleteBuffer(b);

    const hex: string[] = [];
    for (let k = 0; k < n; k++) hex.push(indexToHex(result[k * 2], result[k * 2 + 1]));
    return hex;
  }
}

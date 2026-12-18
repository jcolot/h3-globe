import { createTileMesh, type CustomLayerInterface, type CustomRenderMethodInput, type Map as MapLibreMap } from "maplibre-gl";
import {
  AP7_ROT,
  apply,
  FACE_C64,
  FACES,
  gnomonic,
  nearestFace,
  RES0_U_GNOMONIC,
  resMatrix64,
  SQRT7,
  toSphere,
} from "./h3Math";
import { H3_ENCODE_GLSL, indexToHex, latticeAnchor, uploadH3Tables } from "./gpuIndex";

/**
 * Draws up to three H3 grids, plus one highlighted cell, entirely in the
 * fragment shader: no cell or edge is ever computed on the CPU.
 *
 * H3 cells are a flat hexagonal lattice on each of the 20 faces of an
 * icosahedron, in that face's gnomonic projection. Per pixel: take its point
 * on the unit sphere, pick the nearest face centre, project gnomonically onto
 * the face's axes, scale by √7^res (and rotate on Class III resolutions),
 * then measure the distance to the nearest hexagon's edge. The 12 pentagons
 * fall out on their own where five faces meet.
 *
 * Geometry is a subdivided mesh per visible map tile, through MapLibre's own
 * projection prelude, so the grid follows the globe ↔ mercator transition and
 * reaches the poles (which GeoJSON sources, tiled in Web Mercator, cannot).
 *
 * Precision. float32 alone is sharp up to res ≈ 11: beyond that both the
 * sphere position and the lattice coordinates (≈ 10⁶ at res 15) run out of
 * bits. So tiles past a zoom are "anchored": the CPU computes, in doubles,
 * each mesh vertex's gnomonic offset from the tile centre on the tile
 * centre's face (cached per tile), and per frame the lattice phase of that
 * centre at each resolution. The GPU then only handles small numbers, and
 * the grid stays exact down to res 15. A tile that straddles icosahedron
 * edges (always the case around a pentagon, where five faces meet) is anchored
 * once per face it touches. Each pass discards pixels that belong to another
 * face: H3 assigns a point to the face with the nearest centre, and in a
 * face's gnomonic plane the boundary with a neighbour is a straight line,
 * computed in doubles relative to the tile centre.
 */

const EXTENT = 8192;

function resMatrix(res: number): Float32Array {
  return new Float32Array(resMatrix64(res));
}

function inverse2(m: Float32Array): Float32Array {
  const det = m[0] * m[3] - m[2] * m[1];
  return new Float32Array([m[3] / det, -m[1] / det, -m[2] / det, m[0] / det]);
}

const VERTEX = (prelude: string, define: string) => `#version 300 es
${prelude}
${define}
uniform highp vec4 u_tile; // lng0 (rad), lng span (rad), mercator y0, mercator y span
in vec2 a_pos;
in vec2 a_dg;              // anchored tiles: gnomonic offset from the tile centre
out highp vec3 v_sphere;
out highp vec2 v_dg;
void main() {
  float lng = u_tile.x + a_pos.x / ${EXTENT}.0 * u_tile.y;
  float my = u_tile.z + a_pos.y / ${EXTENT}.0 * u_tile.w;
  // Gudermannian without atan/sin/cos, as MapLibre's own prelude does.
  float t = exp(PI - my * 2.0 * PI);
  float d = t * t + 1.0;
  float sinLat = (t * t - 1.0) / d;
  float cosLat = 2.0 * t / d;
  vec3 s = vec3(sin(lng) * cosLat, sinLat, cos(lng) * cosLat);
  if (a_pos.y < -32767.5) s = vec3(0.0, 1.0, 0.0);
  if (a_pos.y > 32766.5) s = vec3(0.0, -1.0, 0.0);
  v_sphere = s;
  v_dg = a_dg;
  gl_Position = projectTile(a_pos, a_pos);
}`;

const MAX_CLIP = 6;

/**
 * The grid, or with `hover` the H3 index of the pixel at the hover
 * resolution: uvec4(hi, lo, covered, 0), drawn into a 1 × 1 integer target.
 */
export const FRAGMENT = (hover: boolean) => `#version 300 es
precision highp float;
precision highp int;
#define MAX_CLIP ${MAX_CLIP}
in highp vec3 v_sphere;
in highp vec2 v_dg;
${
  hover
    ? `#define HOVER
layout(location = 0) out highp uvec4 fragIndex;
layout(location = 1) out highp uvec4 fragPoint; // the point indexed, for the CPU check
uniform int u_hres;
uniform mat2 u_hM;        // gnomonic → H3 lattice at u_hres
uniform ivec2 u_hij0;     // anchored: tile centre's lattice cell, exact
uniform vec2 u_hph;       // anchored: tile centre's offset from it
uniform int u_aface;      // anchored: this pass's face
uniform int u_hanchor;    // anchored: this pass's number in the CPU's list
${H3_ENCODE_GLSL}`
    : "out vec4 fragColor;"
}

uniform float u_anchored;
uniform vec2 u_off[4];      // anchored: lattice phase of the tile centre, grids 0–2 then pick
uniform vec2 u_pick_rel;    // anchored: picked centre in the pick lattice of this tile
uniform vec3 u_clip[MAX_CLIP]; // anchored: keep where dot(xy, v_dg) + z >= 0
uniform int u_nclip;

uniform vec3 u_face_c[20];
uniform vec3 u_face_x[20];
uniform vec3 u_face_y[20];
uniform mat2 u_grid[3];     // coarse, middle, fine
uniform vec3 u_opacity;
uniform vec3 u_width;       // px
uniform vec3 u_color;
uniform float u_alpha;     // whole layer, from the HUD slider

uniform float u_pick_on;
uniform mat2 u_pick;        // the picked cell's resolution
uniform mat2 u_pick_inv;
uniform vec3 u_pick_center;
uniform float u_pick_cos;   // cos of the tolerance angle around its centre

const vec2 N1 = vec2(1.0, 0.0);
const vec2 N2 = vec2(0.5, 0.8660254);
const vec2 N3 = vec2(-0.5, 0.8660254);

// Offset from the nearest lattice point; lattice basis (1,0), (½, √3/2).
vec2 hexOffset(vec2 v) {
  const vec2 s = vec2(1.0, 1.7320508);
  vec4 c = floor(vec4(v, v - vec2(0.5, 0.8660254)) / s.xyxy) + 0.5;
  vec2 a = v - c.xy * s;
  vec2 b = v - (c.zw + 0.5) * s;
  return dot(a, a) < dot(b, b) ? a : b;
}

// Distance to the hexagon's edge in screen pixels, from the lattice offset
// and the screen-space derivatives of the lattice coordinate.
float edgePx(vec2 q, vec2 vdx, vec2 vdy) {
  float d1 = dot(q, N1), d2 = dot(q, N2), d3 = dot(q, N3);
  vec2 n = N1; float m = abs(d1); float sg = sign(d1);
  if (abs(d2) > m) { n = N2; m = abs(d2); sg = sign(d2); }
  if (abs(d3) > m) { n = N3; m = abs(d3); sg = sign(d3); }
  float d = 0.5 - m;
  vec2 grad = sg * vec2(dot(n, vdx), dot(n, vdy));
  return d / max(length(grad), 1e-6);
}

void main() {
  vec3 p = normalize(v_sphere);
  // Derivatives of the sphere position are continuous across face seams,
  // so chain-rule them through the gnomonic map instead of taking dFdx of
  // per-face values (which would break along the 30 icosahedron edges).
  vec3 pdx = dFdx(p);
  vec3 pdy = dFdy(p);
  vec2 adx = dFdx(v_dg);
  vec2 ady = dFdy(v_dg);
  bool anchored = u_anchored > 0.5;

  vec2 g, gdx, gdy;
  vec3 C = vec3(0.0), X = vec3(0.0), Y = vec3(0.0);
  int f = 0;
  if (anchored) {
    for (int i = 0; i < MAX_CLIP; i++) {
      if (i >= u_nclip) break;
      if (dot(u_clip[i].xy, v_dg) + u_clip[i].z < 0.0) discard;
    }
    g = v_dg; gdx = adx; gdy = ady;
  } else {
    float best = -2.0;
    for (int i = 0; i < 20; i++) {
      float d = dot(p, u_face_c[i]);
      if (d > best) { best = d; f = i; }
    }
    C = u_face_c[f]; X = u_face_x[f]; Y = u_face_y[f];
    float w = dot(p, C);
    g = vec2(dot(p, X), dot(p, Y)) / w;
    float wdx = dot(pdx, C), wdy = dot(pdy, C);
    gdx = (vec2(dot(pdx, X), dot(pdx, Y)) - g * wdx) / w;
    gdy = (vec2(dot(pdy, X), dot(pdy, Y)) - g * wdy) / w;
  }

#ifdef HOVER
  // Small numbers only: the tile centre's exact cell is added back as integers.
  vec2 hv = anchored ? u_hph + u_hM * v_dg : u_hM * g;
  ivec2 hc = nearestIJ(hv) + (anchored ? u_hij0 : ivec2(0));
  int face = anchored ? u_aface : f;
  fragIndex = uvec4(h3Encode(face, u_hres, ivec3(hc, 0)), 0u, 0u);
  // Exactly what was indexed: gnomonic g on the face, or the offset from the
  // anchor's centre, which the CPU adds back in doubles.
  fragPoint = uvec4(floatBitsToUint(g), uint(face), anchored ? uint(u_hanchor + 1) : 0u);
#else

  float alpha = 0.0;
  for (int k = 0; k < 3; k++) {
    if (u_opacity[k] <= 0.0) continue;
    vec2 v = u_grid[k] * g + (anchored ? u_off[k] : vec2(0.0));
    float px = edgePx(hexOffset(v), u_grid[k] * gdx, u_grid[k] * gdy);
    float cov = clamp(u_width[k] * 0.5 - px + 0.5, 0.0, 1.0) * u_opacity[k];
    alpha = 1.0 - (1.0 - alpha) * (1.0 - cov);
  }
  vec4 col = vec4(u_color * alpha, alpha); // premultiplied

  // The picked cell, drawn over the grid and kept clear of the opacity slider.
  vec4 pickCol = vec4(0.0);
  if (u_pick_on > 0.5) {
    vec2 v = u_pick * g + (anchored ? u_off[3] : vec2(0.0));
    vec2 q = hexOffset(v);
    bool hit;
    if (anchored) {
      hit = length(v - q - u_pick_rel) < 0.25;
    } else {
      vec2 cg = u_pick_inv * (v - q);
      hit = dot(normalize(C + cg.x * X + cg.y * Y), u_pick_center) > u_pick_cos;
    }
    if (hit) {
      const vec3 hl = vec3(1.0);
      float px = edgePx(q, u_pick * gdx, u_pick * gdy);
      float line = clamp(1.0 - px + 0.5, 0.0, 1.0);
      float a = max(0.55, line);
      pickCol = vec4(hl * a, a);
    }
  }
  fragColor = pickCol + col * u_alpha * (1.0 - pickCol.a);
#endif
}`;

export interface GridState {
  res: [number, number, number];
  opacity: [number, number, number];
  width: [number, number, number];
  /** Whole-layer opacity, 0–1: grids and picked cell alike. */
  alpha: number;
}

export interface PickState {
  res: number;
  /** Unit vector, in doubles: anchored tiles project it on the CPU. */
  center: [number, number, number];
}

/** A request for the H3 index under a canvas point, computed on the GPU. */
export interface HoverRequest {
  /** CSS pixels from the canvas's top left. */
  x: number;
  y: number;
  res: number;
}

export interface HoverSource {
  get: () => HoverRequest | null;
  /**
   * The index under the request's point, a frame or so later, with the
   * lat/lng (degrees) the GPU indexed there; null: no globe there.
   */
  onResult: (
    request: HoverRequest,
    hit: { index: string; lat: number; lng: number } | null,
  ) => void;
}

interface Mesh {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  positions: Int16Array;
  count: number;
}

/** One face's pass over an anchored tile: the shared mesh plus its own a_dg buffer. */
interface Anchor {
  vao: WebGLVertexArrayObject;
  dg: WebGLBuffer;
  face: number;
  g0: [number, number]; // tile centre, gnomonic, on `face`
  clip: Float32Array; // MAX_CLIP × (ax, ay, b), relative to g0
  nclip: number;
}

// Tiles at or past this zoom are anchored (see the header). Below it the
// per-pixel face lookup is exact enough for the resolutions shown there.
const ANCHOR_Z = 9;
const MAX_ANCHORS = 400;

// Angle from a face centre to its corners: no point of the face lies farther.
const FACE_CIRCUM = Math.acos(Math.sqrt((5 + 2 * Math.sqrt(5)) / 15));

/** Offset of v from its nearest lattice point; lattice basis (1,0), (½, √3/2). */
function latticePhase(v: [number, number]): [number, number] {
  const h = Math.sqrt(3) / 2;
  const j0 = Math.floor(v[1] / h);
  let best: [number, number] = [0, 0];
  let bd = Infinity;
  for (let j = j0 - 1; j <= j0 + 2; j++) {
    const i0 = Math.round(v[0] - 0.5 * j);
    for (let i = i0 - 1; i <= i0 + 1; i++) {
      const dx = v[0] - (i + 0.5 * j);
      const dy = v[1] - j * h;
      const d = dx * dx + dy * dy;
      if (d < bd) {
        bd = d;
        best = [dx, dy];
      }
    }
  }
  return best;
}

/** Unit-sphere position of a tile-local vertex, in doubles; ±32768 rows are the poles. */
function vertexSphere(x: number, y: number, n: number, ux: number, uy: number): [number, number, number] {
  if (uy < -32767.5) return [0, 1, 0];
  if (uy > 32766.5) return [0, -1, 0];
  const lng = ((x + ux / EXTENT) / n) * 2 * Math.PI - Math.PI;
  const my = (y + uy / EXTENT) / n;
  const lat = Math.atan(Math.sinh(Math.PI * (1 - 2 * my)));
  return toSphere(lat, lng);
}

interface Program {
  program: WebGLProgram;
  u: Record<string, WebGLUniformLocation | null>;
}

const UNIFORMS = [
  "u_tile",
  "u_face_c",
  "u_face_x",
  "u_face_y",
  "u_grid",
  "u_opacity",
  "u_width",
  "u_color",
  "u_alpha",
  "u_pick_on",
  "u_pick",
  "u_pick_inv",
  "u_pick_center",
  "u_pick_cos",
  "u_anchored",
  "u_off",
  "u_pick_rel",
  "u_clip",
  "u_nclip",
  "u_hres",
  "u_hM",
  "u_hij0",
  "u_hph",
  "u_aface",
  "u_hanchor",
  "u_projection_matrix",
  "u_projection_fallback_matrix",
  "u_projection_tile_mercator_coords",
  "u_projection_clipping_plane",
  "u_projection_transition",
];

function compile(gl: WebGL2RenderingContext, vs: string, fs: string): Program {
  const shader = (type: number, src: string) => {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
    return s;
  };
  const program = gl.createProgram()!;
  gl.attachShader(program, shader(gl.VERTEX_SHADER, vs));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(program, 0, "a_pos");
  gl.bindAttribLocation(program, 1, "a_dg");
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? "link");
  const u: Program["u"] = {};
  for (const name of UNIFORMS) u[name] = gl.getUniformLocation(program, name);
  return { program, u };
}

export function createH3GridLayer(
  map: MapLibreMap,
  getGrid: () => GridState,
  getPick: () => PickState | null,
  hover?: HoverSource,
): CustomLayerInterface {
  let gl: WebGL2RenderingContext;
  const programs = new Map<string, Program>();
  const meshes = new Map<string, Mesh>();

  const mesh = (granularity: number, north: boolean, south: boolean): Mesh => {
    const key = `${granularity}|${north}|${south}`;
    let m = meshes.get(key);
    if (m) return m;
    const data = createTileMesh(
      { granularity, generateBorders: false, extendToNorthPole: north, extendToSouthPole: south },
      "16bit",
    );
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, data.vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.SHORT, false, 4, 0);
    const ibo = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    m = { vao, vbo, ibo, positions: new Int16Array(data.vertices), count: data.indices.byteLength / 2 };
    meshes.set(key, m);
    return m;
  };

  // Keyed by canonical tile + mesh, one pass per face the tile touches;
  // Map order doubles as LRU order.
  const anchors = new Map<string, Anchor[]>();

  const anchor = (key: string, x: number, y: number, z: number, m: Mesh): Anchor[] => {
    let list = anchors.get(key);
    if (list) {
      anchors.delete(key);
      anchors.set(key, list);
      return list;
    }
    const n = 1 << z;
    const centre = vertexSphere(x, y, n, EXTENT / 2, EXTENT / 2);
    const pos = m.positions;
    const sphere: number[][] = [];
    let cosR = 1;
    for (let i = 0; i < pos.length; i += 2) {
      const s = vertexSphere(x, y, n, pos[i], pos[i + 1]);
      sphere.push(s);
      cosR = Math.min(cosR, s[0] * centre[0] + s[1] * centre[1] + s[2] * centre[2]);
    }
    // Faces that can reach the tile: centre within circumradius + tile radius.
    const reach = Math.cos(Math.min(Math.PI, FACE_CIRCUM + Math.acos(Math.max(-1, cosR)) + 1e-6));
    const faces: number[] = [];
    for (let f = 0; f < 20; f++) {
      const c = FACE_C64[f];
      if (c[0] * centre[0] + c[1] * centre[1] + c[2] * centre[2] >= reach) faces.push(f);
    }
    list = faces.map((face) => {
      const c = FACE_C64[face];
      const g0 = gnomonic(centre, face);
      const dg = new Float32Array(pos.length);
      sphere.forEach((s, k) => {
        const g = gnomonic(s, face);
        dg[k * 2] = g[0] - g0[0];
        dg[k * 2 + 1] = g[1] - g0[1];
      });
      // p ∝ c + gx·X + gy·Y is on this face iff dot(p, c − c_h) ≥ 0 for every
      // other face h: b + a·g ≥ 0, i.e. a·dg + (b + a·g0) ≥ 0.
      const clip = new Float32Array(MAX_CLIP * 3);
      let nclip = 0;
      const i3 = face * 3;
      for (const h of faces) {
        if (h === face || nclip === MAX_CLIP) continue;
        const ch = FACE_C64[h];
        const d = [c[0] - ch[0], c[1] - ch[1], c[2] - ch[2]];
        const ax = FACES.x64[i3] * d[0] + FACES.x64[i3 + 1] * d[1] + FACES.x64[i3 + 2] * d[2];
        const ay = FACES.y64[i3] * d[0] + FACES.y64[i3 + 1] * d[1] + FACES.y64[i3 + 2] * d[2];
        const b = 1 - (c[0] * ch[0] + c[1] * ch[1] + c[2] * ch[2]);
        clip.set([ax, ay, b + ax * g0[0] + ay * g0[1]], nclip * 3);
        nclip++;
      }
      const vao = gl.createVertexArray()!;
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.vbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.SHORT, false, 4, 0);
      const buf = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, dg, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 8, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ibo);
      gl.bindVertexArray(null);
      return { vao, dg: buf, face, g0, clip, nclip };
    });
    anchors.set(key, list);
    return list;
  };

  const release = (list: Anchor[]) => {
    for (const a of list) {
      gl.deleteVertexArray(a.vao);
      gl.deleteBuffer(a.dg);
    }
  };

  const evict = () => {
    for (const [key, list] of anchors) {
      if (anchors.size <= MAX_ANCHORS) break;
      release(list);
      anchors.delete(key);
    }
  };

  const program = (args: CustomRenderMethodInput, hoverPass: boolean): Program => {
    const { variantName, vertexShaderPrelude, define } = args.shaderData;
    const key = `${variantName}|${hoverPass}`;
    let prog = programs.get(key);
    if (!prog) {
      prog = compile(gl, VERTEX(vertexShaderPrelude, define), FRAGMENT(hoverPass));
      if (hoverPass) {
        gl.useProgram(prog.program);
        h3Tables = uploadH3Tables(gl, prog.program, 0, h3Tables);
      }
      programs.set(key, prog);
    }
    return prog;
  };

  /**
   * Draws every covering tile with `u` in use; anchored tiles once per face,
   * after `perFace` has set that face's uniforms.
   */
  const drawTiles = (args: CustomRenderMethodInput, u: Program["u"], perFace: (a: Anchor) => void) => {
    const isGlobe = args.shaderData.define.includes("GLOBE");
    gl.uniform3fv(u.u_face_c, FACES.c);
    gl.uniform3fv(u.u_face_x, FACES.x);
    gl.uniform3fv(u.u_face_y, FACES.y);
    for (const tile of map.coveringTiles({ tileSize: 512 })) {
      const { x, y, z } = tile.canonical;
      const n = 1 << z;
      const pd = args.getProjectionData({ tileID: { wrap: tile.wrap, canonical: { x, y, z } }, applyGlobeMatrix: true });
      gl.uniformMatrix4fv(u.u_projection_matrix, false, pd.mainMatrix);
      gl.uniformMatrix4fv(u.u_projection_fallback_matrix, false, pd.fallbackMatrix);
      gl.uniform4fv(u.u_projection_tile_mercator_coords, pd.tileMercatorCoords);
      gl.uniform4fv(u.u_projection_clipping_plane, pd.clippingPlane);
      gl.uniform1f(u.u_projection_transition, pd.projectionTransition);
      const span = (2 * Math.PI) / n;
      gl.uniform4f(u.u_tile, (x / n) * 2 * Math.PI - Math.PI, span, y / n, 1 / n);

      // Same subdivision MapLibre uses for its own globe raster tiles.
      const granularity = isGlobe ? Math.max(Math.floor(128 / n), 32) : 8;
      const north = isGlobe && y === 0;
      const south = isGlobe && y === n - 1;
      const m = mesh(granularity, north, south);
      if (z >= ANCHOR_Z) {
        gl.uniform1f(u.u_anchored, 1);
        for (const a of anchor(`${z}/${x}/${y}|${granularity}|${north}|${south}`, x, y, z, m)) {
          perFace(a);
          gl.uniform3fv(u.u_clip, a.clip);
          gl.uniform1i(u.u_nclip, a.nclip);
          gl.bindVertexArray(a.vao);
          gl.drawElements(gl.TRIANGLES, m.count, gl.UNSIGNED_SHORT, 0);
        }
      } else {
        gl.uniform1f(u.u_anchored, 0);
        gl.bindVertexArray(m.vao);
        gl.drawElements(gl.TRIANGLES, m.count, gl.UNSIGNED_SHORT, 0);
      }
    }
    gl.bindVertexArray(null);
  };

  // Hover: one pixel, shaded into a 1 × 1 RGBA32UI target, read back
  // asynchronously through a pixel buffer and a fence.
  let h3Tables: WebGLTexture | undefined;
  let hoverFbo: WebGLFramebuffer | null = null;
  let hoverRbo: WebGLRenderbuffer | null = null;
  let hoverRbo1: WebGLRenderbuffer | null = null;
  let hoverPbo: WebGLBuffer | null = null;
  // g0 of each anchored pass, by the number the shader writes back.
  let pending: { sync: WebGLSync; request: HoverRequest; g0s: [number, number][] } | null = null;
  let lastKey = "";
  const readout = new Uint32Array(8);
  const readPoint = new Float32Array(readout.buffer, 16, 2);

  const collectHover = () => {
    if (!pending || !hover) return;
    const status = gl.getSyncParameter(pending.sync, gl.SYNC_STATUS);
    if (status !== gl.SIGNALED) return;
    gl.deleteSync(pending.sync);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, hoverPbo);
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, readout);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    const { request, g0s } = pending;
    pending = null;
    // A valid index always has its mode bit set in the high word.
    if (!readout[0]) return hover.onResult(request, null);
    // Rebuild the indexed point in doubles: g = g0 + offset when anchored.
    const face = readout[6];
    const g0 = readout[7] ? g0s[readout[7] - 1] : [0, 0];
    const gx = g0[0] + readPoint[0];
    const gy = g0[1] + readPoint[1];
    const c = FACE_C64[face];
    const i3 = face * 3;
    const q = [0, 1, 2].map((k) => c[k] + gx * FACES.x64[i3 + k] + gy * FACES.y64[i3 + k]);
    const n = Math.hypot(q[0], q[1], q[2]);
    hover.onResult(request, {
      index: indexToHex(readout[0], readout[1]),
      lat: (Math.asin(q[1] / n) * 180) / Math.PI,
      lng: (Math.atan2(q[0], q[2]) * 180) / Math.PI,
    });
  };

  const hoverPass = (args: CustomRenderMethodInput) => {
    if (!hover) return;
    collectHover();
    if (pending) {
      map.triggerRepaint(); // come back for the result
      return;
    }
    const request = hover.get();
    if (!request) {
      lastKey = "";
      return;
    }
    // Only when the point, resolution or view moved.
    const t = map.getCenter();
    const key = [request.x, request.y, request.res, t.lng, t.lat, map.getZoom(), map.getBearing(), map.getPitch()].join();
    if (key === lastKey) return;
    lastKey = key;

    const canvas = map.getCanvas();
    const W = gl.drawingBufferWidth;
    const H = gl.drawingBufferHeight;
    const scale = W / canvas.clientWidth;
    const px = Math.floor(request.x * scale);
    const py = H - 1 - Math.floor(request.y * scale);
    if (px < 0 || py < 0 || px >= W || py >= H) return;

    if (!hoverFbo) {
      hoverRbo = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, hoverRbo);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA32UI, 1, 1);
      hoverRbo1 = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, hoverRbo1);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA32UI, 1, 1);
      hoverFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, hoverFbo);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, hoverRbo);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.RENDERBUFFER, hoverRbo1);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      hoverPbo = gl.createBuffer();
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, hoverPbo);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, 32, gl.STREAM_READ);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }

    const { program: prog, u } = program(args, true);
    gl.useProgram(prog);
    gl.bindFramebuffer(gl.FRAMEBUFFER, hoverFbo);
    // The whole view, shifted so the requested pixel lands on the target's only one.
    gl.viewport(-px, -py, W, H);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.CULL_FACE);
    gl.clearBufferuiv(gl.COLOR, 0, new Uint32Array(4));
    gl.clearBufferuiv(gl.COLOR, 1, new Uint32Array(4));
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, h3Tables!);

    const res = request.res;
    const M64 = resMatrix64(res);
    gl.uniform1i(u.u_hres, res);
    gl.uniformMatrix2fv(u.u_hM, false, new Float32Array(M64));
    const g0s: [number, number][] = [];
    drawTiles(args, u, (a) => {
      gl.uniform1i(u.u_hanchor, g0s.length);
      g0s.push(a.g0);
      const { i0, j0, ph } = latticeAnchor(a.g0, res);
      gl.uniform2i(u.u_hij0, i0, j0);
      gl.uniform2f(u.u_hph, ph[0], ph[1]);
      gl.uniform1i(u.u_aface, a.face);
    });

    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, hoverPbo);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.readPixels(0, 0, 1, 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 0);
    gl.readBuffer(gl.COLOR_ATTACHMENT1);
    gl.readPixels(0, 0, 1, 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 16);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (sync) {
      pending = { sync, request, g0s };
      gl.flush();
      map.triggerRepaint();
    }
    // MapLibre restores its own framebuffer, viewport and state after prerender.
  };

  return {
    id: "h3-grid",
    type: "custom",
    renderingMode: "2d",

    onAdd(_map, context) {
      gl = context as WebGL2RenderingContext;
    },

    prerender(_gl, args: CustomRenderMethodInput) {
      hoverPass(args);
    },

    render(_gl, args: CustomRenderMethodInput) {
      const { program: prog, u } = program(args, false);
      gl.useProgram(prog);

      const grid = getGrid();
      const mats = new Float32Array(12);
      grid.res.forEach((r, i) => mats.set(resMatrix(r), i * 4));
      gl.uniformMatrix2fv(u.u_grid, false, mats);
      gl.uniform3fv(u.u_opacity, grid.opacity);
      gl.uniform3fv(u.u_width, grid.width);
      gl.uniform1f(u.u_alpha, grid.alpha);
      gl.uniform3f(u.u_color, 0.925, 0.925, 0.925);

      const pick = getPick();
      gl.uniform1f(u.u_pick_on, pick ? 1 : 0);
      const gridM64 = grid.res.map(resMatrix64);
      const pickM64 = pick ? resMatrix64(pick.res) : null;
      if (pick) {
        const m = resMatrix(pick.res);
        gl.uniformMatrix2fv(u.u_pick, false, m);
        gl.uniformMatrix2fv(u.u_pick_inv, false, inverse2(m));
        gl.uniform3fv(u.u_pick_center, pick.center);
        // A quarter of the centre-to-centre spacing: neighbours never match.
        gl.uniform1f(u.u_pick_cos, Math.cos((0.25 * RES0_U_GNOMONIC) / SQRT7 ** pick.res));
      }

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      drawTiles(args, u, (a) => {
        // Lattice phase of the tile centre at each resolution, in doubles.
        const off = new Float32Array(8);
        gridM64.forEach((mm, i) => off.set(latticePhase(apply(mm, a.g0)), i * 2));
        if (pick && pickM64) {
          const v0 = apply(pickM64, a.g0);
          const ph = latticePhase(v0);
          off.set(ph, 6);
          const c = FACE_C64[a.face];
          const w = pick.center[0] * c[0] + pick.center[1] * c[1] + pick.center[2] * c[2];
          if (w > 0) {
            const pc = apply(pickM64, gnomonic(pick.center, a.face));
            // Picked centre relative to the tile centre's lattice frame.
            gl.uniform2f(u.u_pick_rel, pc[0] - v0[0] + ph[0], pc[1] - v0[1] + ph[1]);
          } else {
            // Behind the face plane: gnomonic would land it on its antipode.
            gl.uniform2f(u.u_pick_rel, 1e9, 1e9);
          }
        }
        gl.uniform2fv(u.u_off, off);
      });
      evict();
    },

    onRemove() {
      for (const list of anchors.values()) release(list);
      anchors.clear();
      for (const m of meshes.values()) {
        gl.deleteVertexArray(m.vao);
        gl.deleteBuffer(m.vbo);
        gl.deleteBuffer(m.ibo);
      }
      for (const p of programs.values()) gl.deleteProgram(p.program);
      if (pending) gl.deleteSync(pending.sync);
      pending = null;
      if (h3Tables) gl.deleteTexture(h3Tables);
      gl.deleteFramebuffer(hoverFbo);
      gl.deleteRenderbuffer(hoverRbo);
      gl.deleteRenderbuffer(hoverRbo1);
      gl.deleteBuffer(hoverPbo);
      h3Tables = undefined;
      hoverFbo = hoverRbo = hoverRbo1 = hoverPbo = null;
      meshes.clear();
      programs.clear();
    },
  };
}

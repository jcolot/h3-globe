import type * as maplibregl from "maplibre-gl";
import type { CustomLayerInterface, CustomRenderMethodInput } from "maplibre-gl";

/**
 * The decode animation's 3D scene: thick lines and translucent triangles at
 * any height above the globe (the icosahedron, face planes, lattices, rays),
 * in MapLibre's globe frame on the unit sphere.
 *
 * Positions are uploaded relative to a point of the scene, in doubles on the
 * CPU, so they stay precise at high zoom. Near the ground, where the decode's
 * projection turns to mercator, they are offsets in mercator units instead.
 */

export type Vec3 = [number, number, number];
export type RGBA = [number, number, number, number];

export interface Line {
  a: Vec3;
  b: Vec3;
  color: RGBA;
  /** Screen pixels. */
  width: number;
}

export interface Tri {
  p: [Vec3, Vec3, Vec3];
  color: RGBA;
}

export interface Scene {
  lines: Line[];
  tris: Tri[];
  /** The point the camera looks at: picks the tile whose origin positions are relative to. */
  focus: Vec3;
  /** Dim what the sphere hides. Off at close range, where nothing is behind it. */
  occlude: boolean;
}

const LINE_VS = `#version 300 es
precision highp float;
uniform mat4 u_m;
uniform vec2 u_viewport;
in vec3 a_a;
in vec3 a_b;
in vec2 a_end;   // 0 / 1 along the segment, side ±1
in vec4 a_color;
in float a_width;
out vec4 v_color;
out vec3 v_pos;
void main() {
  vec4 a = u_m * vec4(a_a, 1.0);
  vec4 b = u_m * vec4(a_b, 1.0);
  v_color = a_color;
  v_pos = mix(a_a, a_b, a_end.x);
  if (a.w <= 1e-6 || b.w <= 1e-6) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 d = (b.xy / b.w - a.xy / a.w) * u_viewport;
  vec2 dir = length(d) > 1e-9 ? normalize(d) : vec2(1.0, 0.0);
  vec2 n = vec2(-dir.y, dir.x);
  vec4 p = a_end.x < 0.5 ? a : b;
  p.xy += n * a_end.y * a_width / u_viewport * p.w;
  p.z = 0.0; // no depth test, and fine cells sit closer than the near plane
  gl_Position = p;
}`;

const TRI_VS = `#version 300 es
precision highp float;
uniform mat4 u_m;
in vec3 a_p;
in vec4 a_color;
out vec4 v_color;
out vec3 v_pos;
void main() {
  v_color = a_color;
  v_pos = a_p;
  gl_Position = u_m * vec4(a_p, 1.0);
  gl_Position.z = 0.0; // as for the lines
}`;

// Premultiplied output. A fragment the unit sphere hides from the eye is
// drawn faint, so the icosahedron's far side still reads as a wireframe.
const FS = `#version 300 es
precision highp float;
uniform vec3 u_eye;     // relative to the origin
uniform vec3 u_centre;  // the sphere's centre, relative to the origin
uniform float u_occlude;
in vec4 v_color;
in vec3 v_pos;
out vec4 o;
void main() {
  float a = v_color.a;
  if (u_occlude > 0.5) {
    vec3 d = v_pos - u_eye;
    vec3 m = u_eye - u_centre;
    float A = dot(d, d);
    float B = dot(m, d);
    float C = dot(m, m) - 1.0;
    float disc = B * B - A * C;
    if (disc > 0.0) {
      float t = (-B - sqrt(disc)) / A;
      if (t > 0.0 && t < 0.999) a *= 0.12;
    }
  }
  o = vec4(v_color.rgb * a, a);
}`;

function compile(gl: WebGL2RenderingContext, vs: string, fs: string) {
  const shader = (type: number, src: string) => {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
    return s;
  };
  const p = gl.createProgram()!;
  gl.attachShader(p, shader(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? "link");
  const u = (n: string) => gl.getUniformLocation(p, n);
  const a = (n: string) => gl.getAttribLocation(p, n);
  return { p, u, a };
}

/** Inverse of a column-major 4×4, in doubles. */
function invert(m: ArrayLike<number>): number[] | null {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = Array.from(m);
  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return null;
  const d = 1 / det;
  return [
    (a11 * b11 - a12 * b10 + a13 * b09) * d,
    (a02 * b10 - a01 * b11 - a03 * b09) * d,
    (a31 * b05 - a32 * b04 + a33 * b03) * d,
    (a22 * b04 - a21 * b05 - a23 * b03) * d,
    (a12 * b08 - a10 * b11 - a13 * b07) * d,
    (a00 * b11 - a02 * b08 + a03 * b07) * d,
    (a32 * b02 - a30 * b05 - a33 * b01) * d,
    (a20 * b05 - a22 * b02 + a23 * b01) * d,
    (a10 * b10 - a11 * b08 + a13 * b06) * d,
    (a01 * b08 - a00 * b10 - a03 * b06) * d,
    (a30 * b04 - a31 * b02 + a33 * b00) * d,
    (a21 * b02 - a20 * b04 - a23 * b00) * d,
    (a11 * b07 - a10 * b09 - a12 * b06) * d,
    (a00 * b09 - a01 * b07 + a02 * b06) * d,
    (a31 * b01 - a30 * b03 - a32 * b00) * d,
    (a20 * b03 - a21 * b01 + a22 * b00) * d,
  ];
}

export function toLngLat(p: number[]): [number, number] {
  const l = Math.hypot(p[0], p[1], p[2]);
  return [(Math.atan2(p[0], p[2]) * 180) / Math.PI, (Math.asin(p[1] / l) * 180) / Math.PI];
}

/** A point in mercator units, its height scaled at latitude `lat0` (degrees), as MapLibre does at its centre. */
function toMercator(p: Vec3, lat0: number): Vec3 {
  const [lng, lat] = toLngLat(p);
  const r = Math.PI / 180;
  return [
    (lng + 180) / 360,
    (1 - Math.asinh(Math.tan(lat * r)) / Math.PI) / 2,
    (Math.hypot(p[0], p[1], p[2]) - 1) / (2 * Math.PI * Math.cos(lat0 * r)),
  ];
}

/** m · translate(o), for a column-major 4×4, in doubles. */
function translated(m: ArrayLike<number>, o: Vec3): number[] {
  const out = Array.from(m);
  for (let k = 0; k < 4; k++) out[12 + k] += m[k] * o[0] + m[4 + k] * o[1] + m[8 + k] * o[2];
  return out;
}

export function createDecodeLayer(map: maplibregl.Map) {
  let gl: WebGL2RenderingContext;
  let line: ReturnType<typeof compile>;
  let tri: ReturnType<typeof compile>;
  let lineBuf: WebGLBuffer;
  let triBuf: WebGLBuffer;
  let lineVao: WebGLVertexArrayObject;
  let triVao: WebGLVertexArrayObject;
  let scene: Scene | null = null;

  // Per line vertex: a (3), b (3), end (2), color (4), width (1).
  const LINE_STRIDE = 13;
  const TRI_STRIDE = 7;

  const layer: CustomLayerInterface = {
    id: "h3-decode",
    type: "custom",
    renderingMode: "3d",
    onAdd(_map, context) {
      gl = context as WebGL2RenderingContext;
      line = compile(gl, LINE_VS, FS);
      tri = compile(gl, TRI_VS, FS);
      lineBuf = gl.createBuffer()!;
      triBuf = gl.createBuffer()!;

      lineVao = gl.createVertexArray()!;
      gl.bindVertexArray(lineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
      const lattr = (name: string, size: number, offset: number) => {
        const loc = line.a(name);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, LINE_STRIDE * 4, offset * 4);
      };
      lattr("a_a", 3, 0);
      lattr("a_b", 3, 3);
      lattr("a_end", 2, 6);
      lattr("a_color", 4, 8);
      lattr("a_width", 1, 12);

      triVao = gl.createVertexArray()!;
      gl.bindVertexArray(triVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, triBuf);
      const tattr = (name: string, size: number, offset: number) => {
        const loc = tri.a(name);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, TRI_STRIDE * 4, offset * 4);
      };
      tattr("a_p", 3, 0);
      tattr("a_color", 4, 3);
      gl.bindVertexArray(null);
    },
    render(_gl, args: CustomRenderMethodInput) {
      if (!scene) return;
      const flat = !args.shaderData.define.includes("GLOBE");
      let { lines, tris } = scene;
      // Positions are relative to the last line drawn: it is on the step's own
      // cell, which can be metres from the camera and far above the ground.
      let o: Vec3 = lines.at(-1)?.a ?? scene.focus;
      if (flat) {
        const lat = toLngLat(scene.focus)[1];
        o = toMercator(scene.focus, lat);
        const at = (p: Vec3): Vec3 => {
          const q = toMercator(p, lat);
          q[0] -= Math.round(q[0] - o[0]); // the copy of the world nearest the focus
          return q;
        };
        // Mercator has no Earth's centre for rays to start from.
        const deep = (p: Vec3) => Math.hypot(p[0], p[1], p[2]) < 0.5;
        lines = lines.filter((l) => !deep(l.a) && !deep(l.b)).map((l) => ({ ...l, a: at(l.a), b: at(l.b) }));
        tris = tris.map((t) => ({ ...t, p: [at(t.p[0]), at(t.p[1]), at(t.p[2])] }));
      }
      const matrix = translated(args.defaultProjectionData.mainMatrix as ArrayLike<number>, o);
      const inv = invert(matrix);
      // The eye maps to clip w = 0 at x = y = 0: column 2 of the inverse.
      const eye: Vec3 = inv ? [inv[8] / inv[11], inv[9] / inv[11], inv[10] / inv[11]] : [0, 0, 10];

      const dpr = window.devicePixelRatio || 1;
      const lv = new Float32Array(lines.length * 6 * LINE_STRIDE);
      let k = 0;
      for (const l of lines) {
        const a = [l.a[0] - o[0], l.a[1] - o[1], l.a[2] - o[2]];
        const b = [l.b[0] - o[0], l.b[1] - o[1], l.b[2] - o[2]];
        for (const [e, s] of [[0, -1], [1, -1], [1, 1], [0, -1], [1, 1], [0, 1]]) {
          lv.set([a[0], a[1], a[2], b[0], b[1], b[2], e, s, l.color[0], l.color[1], l.color[2], l.color[3], l.width * dpr], k);
          k += LINE_STRIDE;
        }
      }
      const tv = new Float32Array(tris.length * 3 * TRI_STRIDE);
      k = 0;
      for (const t of tris) {
        for (const p of t.p) {
          tv.set([p[0] - o[0], p[1] - o[1], p[2] - o[2], t.color[0], t.color[1], t.color[2], t.color[3]], k);
          k += TRI_STRIDE;
        }
      }

      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      const common = (prog: ReturnType<typeof compile>) => {
        gl.useProgram(prog.p);
        gl.uniformMatrix4fv(prog.u("u_m"), false, matrix);
        gl.uniform3f(prog.u("u_eye"), eye[0], eye[1], eye[2]);
        gl.uniform3f(prog.u("u_centre"), -o[0], -o[1], -o[2]);
        gl.uniform1f(prog.u("u_occlude"), scene!.occlude && !flat ? 1 : 0);
      };

      if (tv.length) {
        common(tri);
        gl.bindVertexArray(triVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, triBuf);
        gl.bufferData(gl.ARRAY_BUFFER, tv, gl.STREAM_DRAW);
        gl.drawArrays(gl.TRIANGLES, 0, tv.length / TRI_STRIDE);
      }
      if (lv.length) {
        common(line);
        gl.uniform2f(line.u("u_viewport"), gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.bindVertexArray(lineVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
        gl.bufferData(gl.ARRAY_BUFFER, lv, gl.STREAM_DRAW);
        gl.drawArrays(gl.TRIANGLES, 0, lv.length / LINE_STRIDE);
      }
      gl.bindVertexArray(null);
    },
    onRemove() {
      gl.deleteBuffer(lineBuf);
      gl.deleteBuffer(triBuf);
      gl.deleteVertexArray(lineVao);
      gl.deleteVertexArray(triVao);
      gl.deleteProgram(line.p);
      gl.deleteProgram(tri.p);
    },
  };

  return {
    layer,
    setScene(s: Scene | null) {
      scene = s;
      map.triggerRepaint();
    },
  };
}

/** H3 face geometry shared by the grid layer and the GPU indexer, in doubles. */

// From H3's faceijk.c: face centres (lat, lng radians) and each face's
// Class II i-axis azimuth.
export const FACE_CENTER: [number, number][] = [
  [0.803582649718989942, 1.248397419617396099],
  [1.307747883455638156, 2.536945009877921159],
  [1.054751253523952054, -1.347517358900396623],
  [0.600191595538186799, -0.450603909469755746],
  [0.491715428198773866, 0.401988202911306943],
  [0.172745327415618701, 1.678146885280433686],
  [0.60592932157135069, 2.953923329812411617],
  [0.427370518328979641, -1.888876200336285401],
  [-0.079066118549212831, -0.733429513380867741],
  [-0.230961644455383637, 0.506495587332349035],
  [0.079066118549212831, 2.408163140208925497],
  [0.230961644455383637, -2.635097066257444203],
  [-0.172745327415618701, -1.463445768309359553],
  [-0.60592932157135069, -0.187669323777381622],
  [-0.427370518328979641, 1.252716453253507838],
  [-0.600191595538186799, 2.690988744120037492],
  [-0.491715428198773866, -2.739604450678486295],
  [-0.803582649718989942, -1.893195233972397139],
  [-1.307747883455638156, -0.60464764371187208],
  [-1.054751253523952054, 1.794075294689396615],
];
export const FACE_AXIS_AZ = [
  5.619958268523939882, 5.760339081714187279, 0.780213654393430055, 0.430469363979999913, 6.1302691233351114,
  2.692877706530642877, 2.982963003477243874, 3.532912002790141181, 3.494305004259568154, 3.003214169499538391,
  5.930472956509811562, 0.138378484090254847, 0.448714947059150361, 0.158629650112549365, 5.891865957979238535,
  2.711123289609793325, 3.294508837434268316, 3.804819692245439833, 3.664438879055192436, 2.361378999196363184,
];
export const RES0_U_GNOMONIC = 0.381966011250105;
export const AP7_ROT = 0.3334731722518321;
export const SQRT7 = Math.sqrt(7);

/** MapLibre's globe frame: y up, lng 0 towards +z. */
export function toSphere(latRad: number, lngRad: number): [number, number, number] {
  const c = Math.cos(latRad);
  return [Math.sin(lngRad) * c, Math.sin(latRad), Math.cos(lngRad) * c];
}

// Per face: centre, and the 3D tangent directions of the hex2d x and y axes.
export const FACES = (() => {
  const x64: number[] = [];
  const y64: number[] = [];
  FACE_CENTER.forEach(([lat, lng], f) => {
    const east = [Math.cos(lng), 0, -Math.sin(lng)];
    const north = [-Math.sin(lng) * Math.sin(lat), Math.cos(lat), -Math.cos(lng) * Math.sin(lat)];
    // H3: θ = axisAz − azimuth, so +x lies at azimuth axisAz and +y at axisAz − 90°.
    const dir = (az: number) => [0, 1, 2].map((k) => Math.cos(az) * north[k] + Math.sin(az) * east[k]);
    x64.push(...dir(FACE_AXIS_AZ[f]));
    y64.push(...dir(FACE_AXIS_AZ[f] - Math.PI / 2));
  });
  return {
    c: new Float32Array(FACE_CENTER.flatMap(([lat, lng]) => toSphere(lat, lng))),
    x: new Float32Array(x64),
    y: new Float32Array(y64),
    x64,
    y64,
  };
})();

/** Gnomonic face coordinates → hex2d lattice units at `res` (column-major mat2). */
export function resMatrix64(res: number): number[] {
  const s = SQRT7 ** res / RES0_U_GNOMONIC;
  const a = res % 2 ? AP7_ROT : 0;
  const ca = Math.cos(a) * s;
  const sa = Math.sin(a) * s;
  // x' = x·cos a + y·sin a ; y' = −x·sin a + y·cos a
  return [ca, -sa, sa, ca];
}

export const FACE_C64 = FACE_CENTER.map(([lat, lng]) => toSphere(lat, lng));

export function nearestFace(p: number[]): number {
  let f = 0;
  let best = -2;
  for (let i = 0; i < 20; i++) {
    const c = FACE_C64[i];
    const d = p[0] * c[0] + p[1] * c[1] + p[2] * c[2];
    if (d > best) {
      best = d;
      f = i;
    }
  }
  return f;
}

/** Gnomonic coordinates of a unit vector on face f, in doubles. */
export function gnomonic(p: number[], f: number): [number, number] {
  const c = FACE_C64[f];
  const i = f * 3;
  const w = p[0] * c[0] + p[1] * c[1] + p[2] * c[2];
  const x = p[0] * FACES.x64[i] + p[1] * FACES.x64[i + 1] + p[2] * FACES.x64[i + 2];
  const y = p[0] * FACES.y64[i] + p[1] * FACES.y64[i + 1] + p[2] * FACES.y64[i + 2];
  return [x / w, y / w];
}

/** Applies a column-major mat2 in doubles. */
export function apply(m: number[], v: [number, number]): [number, number] {
  return [m[0] * v[0] + m[2] * v[1], m[1] * v[0] + m[3] * v[1]];
}

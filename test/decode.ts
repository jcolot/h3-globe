/** decodeCell against h3-js: every cell to res 3, then random and pentagon-area cells to res 15. */
import * as h3 from "h3-js";
import { decodeCell } from "../src/h3Decode";
import { toSphere } from "../src/h3Math";

let checked = 0;
let pentagon = 0;
let overage = 0;
let worst = 0;
const failures: string[] = [];

function check(cell: string) {
  const t = decodeCell(cell);
  const [lat, lng] = h3.cellToLatLng(cell);
  const p = toSphere((lat * Math.PI) / 180, (lng * Math.PI) / 180);
  const err = Math.hypot(p[0] - t.vec3[0], p[1] - t.vec3[1], p[2] - t.vec3[2]);
  checked++;
  if (t.pentagon) pentagon++;
  if (t.overage) overage++;
  worst = Math.max(worst, err);
  // Earth radii: 1e-9 is about 6 mm.
  if (!(err < 1e-9) || t.res !== h3.getResolution(cell) || t.baseCell !== h3.getBaseCellNumber(cell)) failures.push(cell);
}

const res0 = h3.getRes0Cells();
for (let r = 0; r <= 3; r++) for (const c of res0) for (const d of h3.cellToChildren(c, r)) check(d);

// A fixed seed, so a failure can be reproduced.
let seed = 1;
const rand = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
for (let n = 0; n < 50000; n++) {
  const lat = (Math.asin(rand() * 2 - 1) * 180) / Math.PI;
  check(h3.latLngToCell(lat, rand() * 360 - 180, 4 + (n % 12)));
}
for (let r = 4; r <= 15; r++) for (const p of h3.getPentagons(r)) for (const c of h3.gridDisk(p, 8)) check(c);

console.log(`${checked} cells (${pentagon} under a pentagon, ${overage} with overage), worst error ${(worst * 6371008.8 * 1000).toExponential(1)} mm`);
if (!pentagon || !overage || failures.length) {
  console.error(`${failures.length} failed:`, failures.slice(0, 10));
  process.exit(1);
}

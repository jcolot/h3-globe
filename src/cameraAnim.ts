import type * as maplibregl from "maplibre-gl";
import type { DecodeCamera } from "./decodeAnimation";

/**
 * Camera moves for the decode, one jumpTo per frame. MapLibre's easeTo and
 * flyTo only animate the centre's elevation when terrain is on; without it
 * they drop it, and the camera aims at the ground under a face plane
 * hundreds of km up. jumpTo applies it as given.
 */

export interface CameraTarget {
  center: [number, number];
  zoom: number;
  elevation: number;
  pitch: number;
  bearing: number;
  padding: { top: number; bottom: number; left: number; right: number };
}

const R_EARTH = 6371008.8;
const smooth = (x: number) => x * x * (3 - 2 * x);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

function distanceM([lng0, lat0]: [number, number], [lng1, lat1]: [number, number]): number {
  const r = Math.PI / 180;
  const h =
    Math.sin(((lat1 - lat0) * r) / 2) ** 2 +
    Math.cos(lat0 * r) * Math.cos(lat1 * r) * Math.sin(((lng1 - lng0) * r) / 2) ** 2;
  return 2 * R_EARTH * Math.asin(Math.min(1, Math.sqrt(h)));
}

/**
 * Moves the camera to `to` over `duration` ms. With `fly`, a long move first
 * pulls back far enough to keep both ends in view, as flyTo does. Returns a
 * cancel function.
 */
export function animateCamera(map: maplibregl.Map, to: CameraTarget, duration: number, fly: boolean): () => void {
  const c = map.getCenter();
  const p = map.getPadding();
  const from: CameraTarget = {
    center: [c.lng, c.lat],
    zoom: map.getZoom(),
    elevation: map.getCenterElevation(),
    pitch: map.getPitch(),
    bearing: map.getBearing(),
    padding: { top: p.top ?? 0, bottom: p.bottom ?? 0, left: p.left ?? 0, right: p.right ?? 0 },
  };
  // Shortest way round in longitude and bearing.
  let dLng = to.center[0] - from.center[0];
  dLng -= 360 * Math.round(dLng / 360);
  let dBearing = to.bearing - from.bearing;
  dBearing -= 360 * Math.round(dBearing / 360);

  // The zoom at which the whole move spans about a view and a half.
  let dip = 0;
  if (fly) {
    const canvas = map.getCanvas();
    const px = Math.min(canvas.clientWidth, canvas.clientHeight);
    const d = distanceM(from.center, to.center) + Math.abs(to.elevation - from.elevation);
    const lat = (Math.max(Math.abs(from.center[1]), Math.abs(to.center[1])) * Math.PI) / 180;
    const travel = Math.log2((2 * Math.PI * R_EARTH * Math.cos(lat) * px) / (512 * Math.max(d, 1) * 1.5));
    dip = Math.max(0, Math.min(from.zoom, to.zoom) - travel);
  }

  const start = performance.now();
  let raf = 0;
  const frame = (now: number) => {
    const k = Math.min(1, (now - start) / Math.max(1, duration));
    const e = smooth(k);
    map.jumpTo({
      center: [from.center[0] + dLng * e, lerp(from.center[1], to.center[1], e)],
      zoom: lerp(from.zoom, to.zoom, e) - dip * Math.sin(Math.PI * e),
      elevation: lerp(from.elevation, to.elevation, e),
      pitch: lerp(from.pitch, to.pitch, e),
      bearing: from.bearing + dBearing * e,
      padding: {
        top: lerp(from.padding.top, to.padding.top, e),
        bottom: lerp(from.padding.bottom, to.padding.bottom, e),
        left: lerp(from.padding.left, to.padding.left, e),
        right: lerp(from.padding.right, to.padding.right, e),
      },
    });
    if (k < 1) raf = requestAnimationFrame(frame);
  };
  raf = requestAnimationFrame(frame);
  return () => cancelAnimationFrame(raf);
}

/**
 * MapLibre's globe keeps the centre on the sea-level sphere whatever its
 * elevation: the camera always orbits a ground point. To look at a point up
 * on a face plane, place the camera itself, where it would stand to see that
 * point at the asked zoom, pitch and bearing, and aim it through the point
 * at the ground behind. The ground centre and zoom are worked out here, as
 * MapLibre's own answer depends on the projection it is in when asked.
 * Vectors are MapLibre's globe frame on the unit sphere: y up, lng 0 on +z.
 */
export function placeCamera(
  map: maplibregl.Map,
  cam: DecodeCamera,
  padding: CameraTarget["padding"],
): CameraTarget {
  const [x, y, z] = cam.focus;
  const r = Math.hypot(x, y, z);
  const lat = Math.asin(y / r);
  const lng = Math.atan2(x, z);
  const up = [x / r, y / r, z / r];
  const north = [-Math.sin(lat) * Math.sin(lng), Math.cos(lat), -Math.sin(lat) * Math.cos(lng)];
  const east = [Math.cos(lng), 0, -Math.sin(lng)];
  const b = (cam.bearing * Math.PI) / 180;
  const t = (cam.pitch * Math.PI) / 180;
  // From the focus back towards the camera: up, and away from where it looks.
  const back = [0, 1, 2].map(
    (k) => Math.cos(t) * up[k] - Math.sin(t) * (Math.cos(b) * north[k] + Math.sin(b) * east[k]),
  );

  // Camera-to-focus distance in globe radii, from the zoom: how far the
  // camera stands from a ground centre at that zoom.
  // As MapLibre derives it: half the canvas height over tan(half the vertical field of view).
  const fov = (map.getVerticalFieldOfView() * Math.PI) / 180;
  const toCentrePx = map.getCanvas().clientHeight / 2 / Math.tan(fov / 2);
  const radiusPx = (512 * 2 ** cam.zoom) / (2 * Math.PI * Math.cos(lat));
  const d = toCentrePx / radiusPx;
  const eye = [0, 1, 2].map((k) => cam.focus[k] + back[k] * d);

  // Where the line of sight through the focus meets the ground.
  const dir = back.map((v) => -v);
  const B = eye[0] * dir[0] + eye[1] * dir[1] + eye[2] * dir[2];
  const C = eye[0] ** 2 + eye[1] ** 2 + eye[2] ** 2 - 1;
  const disc = B * B - C;
  const hit = disc > 0 ? -B - Math.sqrt(disc) : NaN;
  const ground = hit > 0 ? eye.map((v, k) => v + dir[k] * hit) : up;

  // MapLibre's view of it: the camera's distance, pitch and bearing at that ground point.
  const gLat = Math.asin(ground[1]);
  const gLng = Math.atan2(ground[0], ground[2]);
  const toEye = eye.map((v, k) => v - ground[k]);
  const dist = Math.hypot(toEye[0], toEye[1], toEye[2]);
  const along = (v: number[]) => (toEye[0] * v[0] + toEye[1] * v[1] + toEye[2] * v[2]) / dist;
  const e = along([Math.cos(gLng), 0, -Math.sin(gLng)]);
  const n = along([-Math.sin(gLat) * Math.sin(gLng), Math.cos(gLat), -Math.sin(gLat) * Math.cos(gLng)]);
  const deg = 180 / Math.PI;
  return {
    center: [gLng * deg, gLat * deg],
    zoom: Math.log2(((toCentrePx / dist) * 2 * Math.PI * Math.cos(gLat)) / 512),
    elevation: 0,
    pitch: Math.atan2(Math.hypot(e, n), along(ground)) * deg,
    // Straight down, the bearing is undefined: use the asked one.
    bearing: cam.pitch < 0.5 ? cam.bearing : Math.atan2(-e, -n) * deg,
    padding,
  };
}

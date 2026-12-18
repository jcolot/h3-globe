import * as h3 from "h3-js";
import * as maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
// MapLibre v6 looks for its worker next to its own module, where a bundler
// leaves nothing. Vite bundles the worker and gives back its URL.
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import { animateCamera, placeCamera } from "./cameraAnim";
import { type DecodeStep, buildSteps, cameraFor, sceneAt } from "./decodeAnimation";
import { createDecodeLayer } from "./decodeLayer";
import { decodePanel } from "./decodePanel";
import { h, link, textButton } from "./dom";
import "./globe.css";
import { type DecodeTrace, decodeCell } from "./h3Decode";
import { type GridState, type PickState, createH3GridLayer } from "./h3GridLayer";
import { toSphere } from "./h3Math";

maplibregl.setWorkerUrl(workerUrl);

// The middle grid's cells aim for this many pixels across.
const TARGET_PX = 25;
const MIN_MID = 1;
const MAX_RES = 15;
// Res 15 cells are ~1 m across: 25 px each needs zoom ≈ 22 at the equator,
// more towards the poles. The basemap overzooms.
const MAX_ZOOM = 24;
const R_EARTH = 6371008.8;
// Decode animation: how long each step plays, and the pause before the next.
const STEP_MS: Record<DecodeStep["kind"], number> = {
  icosa: 4000,
  base: 3200,
  digit: 2800,
  overage: 2800,
  gnomonic: 3600,
  done: 2000,
};
const DWELL_MS = 900;
// The decode's planes need a true sphere, further in than plain "globe" keeps
// it (zoom 12). But MapLibre draws the sphere in float32, and past zoom ≈ 18
// its horizon test rounds the whole map away: near the ground, go flat.
const DECODE_PROJECTION: maplibregl.ProjectionSpecification = {
  type: ["interpolate", ["linear"], ["zoom"], 14, "vertical-perspective", 14.001, "mercator"],
};
const NO_PADDING = { top: 0, left: 0, right: 0, bottom: 0 };

// Vertex-to-vertex width of an average cell at each resolution, in metres.
const CELL_M = Array.from({ length: 16 }, (_, r) => 2 * h3.getHexagonEdgeLengthAvg(r, h3.UNITS.m));

/**
 * The resolution, as a real number, whose cells would be TARGET_PX wide on
 * screen: log-interpolated between the integer resolutions either side.
 */
function fractionalResolution(metersPerPixel: number): number {
  const want = TARGET_PX * metersPerPixel;
  if (want >= CELL_M[0]) return 0;
  for (let r = 0; r < MAX_RES; r++) {
    if (want > CELL_M[r + 1]) return r + Math.log(CELL_M[r] / want) / Math.log(CELL_M[r] / CELL_M[r + 1]);
  }
  return MAX_RES;
}

/** Ground metres per screen pixel at the centre of the view, on any projection. */
function metersPerPixel(map: maplibregl.Map): number {
  const c = map.getCanvas();
  const x = c.clientWidth / 2;
  const y = c.clientHeight / 2;
  const a = map.unproject([x - 10, y]);
  const b = map.unproject([x + 10, y]);
  return h3.greatCircleDistance([a.lat, a.lng], [b.lat, b.lng], h3.UNITS.m) / 20;
}

// A grid's weight depends on d = f − res, how far it sits from the ideal
// resolution f: ≈ +1 coarse, ≈ 0 middle, ≈ −1 fine. Zooming in raises d for
// every grid, so each one fades smoothly into the next.
const ramp = (d: number) => Math.min(1, Math.max(0, (d + 1.5) / 2));
const weight = (d: number) => ramp(d) ** 2;
const lineWidth = (d: number) => 0.4 + 1.6 * ramp(d);

/** "0x8407841ffffffff", " 8407841FFFFFFFF\n" and the like, to the form h3-js uses. */
const cleanIndex = (text: string) => text.trim().toLowerCase().replace(/^0x/, "");

const radians = (deg: number) => (deg * Math.PI) / 180;

export interface GlobeOptions {
  /** Cell selected at the start. */
  cell?: string | null;
  /** Play that cell's decode at the start. */
  autoplay?: boolean;
  /** Any MapLibre style; a dark one suits the grid's white lines. */
  style?: string | maplibregl.StyleSpecification;
  /** Grid opacity, 0 to 1. */
  opacity?: number;
}

/** The globe as an Observable input: `value` is the selected cell, and "input" fires when it changes. */
export interface GlobeElement extends HTMLDivElement {
  value: string | null;
  /** Selects a cell and flies to it. */
  goto(cell: string): void;
  /** Plays how a cell's index decodes. */
  play(cell: string): void;
  destroy(): void;
}

export function createGlobe({
  cell: initialCell = null,
  autoplay = false,
  style = "https://tiles.openfreemap.org/styles/dark",
  opacity = 0.5,
}: GlobeOptions = {}): GlobeElement {
  const container = h("div", { className: "h3-globe-map" });
  const resolution = h("div", { className: "h3-globe-res" });
  const gpu = h("div", { className: "h3-globe-gpu" }, "GPU —");
  const opacityOut = h("output", {}, `${Math.round(opacity * 100)}%`);
  const slider = h("input", { type: "range", min: "0", max: "1", step: "0.01" });
  slider.value = String(opacity);
  const input = h("input", {
    className: "h3-globe-index",
    type: "text",
    placeholder: "Click a cell, or paste an index",
    spellcheck: false,
    autocomplete: "off",
    "aria-label": "H3 index",
  });
  const playButton = textButton("Decode", () => value && play(value));
  const copyButton = textButton("Copy", () => void copy());
  const clearButton = textButton("Clear", () => clear());
  const controls = h(
    "div",
    { className: "h3-globe-controls" },
    h("div", { className: "h3-globe-row" }, h("label", {}, h("span", {}, "Cell"), input), playButton, copyButton, clearButton),
    h("label", { className: "h3-globe-row h3-globe-opacity" }, h("span", {}, "Grid opacity"), slider, opacityOut),
  );
  const panel = h("div", { className: "h3-decode", role: "region", "aria-label": "How the index decodes", hidden: true });
  const credits = h(
    "div",
    { className: "h3-globe-credits" },
    link("https://h3geo.org", "H3"),
    " · ",
    link("https://maplibre.org", "MapLibre"),
    " · ",
    link("https://openfreemap.org", "OpenFreeMap"),
    " © ",
    link("https://www.openmaptiles.org/", "OpenMapTiles"),
    " · Data from ",
    link("https://www.openstreetmap.org/copyright", "OpenStreetMap"),
  );
  // In the page's flow, around the map: only its credits and zoom buttons sit on it.
  const frame = h("div", { className: "h3-globe-frame" }, container, credits);
  const readout = h("div", { className: "h3-globe-readout" }, resolution, gpu);
  const root = h("div", { className: "h3-globe" }, controls, frame, readout, panel) as unknown as GlobeElement;
  // The controls' own "input" events must not read as the globe's value changing.
  controls.addEventListener("input", (e) => e.stopPropagation());

  const map = new maplibregl.Map({
    container,
    style,
    center: [4.35, 50.85],
    zoom: 1.6,
    maxPitch: 60,
    maxZoom: MAX_ZOOM,
    attributionControl: false, // credited above
    // A notebook scrolls: plain wheel scrolls the page, ctrl/⌘ + wheel zooms.
    cooperativeGestures: true,
  });
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
  map.addControl(new maplibregl.FullscreenControl({ container: root }), "top-right");

  let value: string | null = null;
  let pick: PickState | null = null;
  let mouse: { x: number; y: number } | null = null;
  let mid = MIN_MID;
  let destroyed = false;

  const showResolution = () => {
    const finer = mid < MAX_RES ? ` - ${mid + 1}` : "";
    resolution.replaceChildren(`Grid resolutions ${mid - 1} - `, h("strong", {}, String(mid)), finer);
  };

  const showSelection = () => {
    input.value = value ?? "";
    input.classList.remove("is-invalid");
    playButton.disabled = copyButton.disabled = clearButton.disabled = !value;
  };

  const setValue = (cell: string | null) => {
    const changed = cell !== value;
    value = cell;
    showSelection();
    if (changed) root.dispatchEvent(new CustomEvent("input", { bubbles: true }));
  };

  /** Highlights a cell and makes it the value. */
  const select = (cell: string) => {
    const [lat, lng] = h3.cellToLatLng(cell);
    pick = { res: h3.getResolution(cell), center: toSphere(radians(lat), radians(lng)) };
    map.triggerRepaint();
    setValue(cell);
  };

  // Recomputed every frame the map draws: two unprojects and some arithmetic.
  const grid = (): GridState => {
    const f = fractionalResolution(metersPerPixel(map));
    const m = Math.min(MAX_RES, Math.max(MIN_MID, Math.round(f)));
    if (m !== mid) {
      mid = m;
      showResolution();
    }
    const res: GridState["res"] = [m - 1, m, m + 1];
    return {
      res,
      opacity: res.map((r) => (r > MAX_RES ? 0 : weight(f - r))) as GridState["opacity"],
      width: res.map((r) => lineWidth(f - r)) as GridState["width"],
      alpha: opacity,
    };
  };

  // --- Decode animation ---

  let layer: ReturnType<typeof createDecodeLayer> | null = null;
  let decode: { trace: DecodeTrace; steps: DecodeStep[] } | null = null;
  let stepIndex = 0;
  let stepDone = false;
  let playing = false;
  let cancelStep = () => {};
  let dwell = 0;

  const showPanel = () => {
    panel.hidden = !decode;
    if (!decode) return panel.replaceChildren();
    panel.replaceChildren(
      ...decodePanel({ ...decode, index: stepIndex, playing }, { onIndex: showStep, onPlaying: setPlaying, onClose: stopDecode }),
    );
  };

  /** One step: move the camera, animate the scene, then go on to the next while playing. */
  const showStep = (index: number) => {
    if (!decode || !layer) return;
    cancelStep();
    const { trace, steps } = decode;
    stepIndex = Math.max(0, Math.min(steps.length - 1, index));
    stepDone = false;
    showPanel();

    const step = steps[stepIndex];
    const last = stepIndex === steps.length - 1;
    const ms = STEP_MS[step.kind];
    const canvas = map.getCanvas();
    const viewPx = Math.max(120, Math.min(canvas.clientWidth, canvas.clientHeight));
    const cam = cameraFor(trace, steps, stepIndex, viewPx);
    const target = placeCamera(map, cam, NO_PADDING);
    const cancelCamera = animateCamera(map, target, Math.min(ms * 0.6, cam.fly ? 2400 : 1200), cam.fly);
    if (last) select(trace.cell);

    const sceneLayer = layer;
    const start = performance.now();
    let raf = 0;
    const frame = (now: number) => {
      const t = Math.min(1, Math.max(0, (now - start) / ms));
      sceneLayer.setScene(sceneAt(trace, steps, stepIndex, t));
      if (t < 1) {
        raf = requestAnimationFrame(frame);
        return;
      }
      stepDone = true;
      if (last) {
        playing = false;
        showPanel();
      } else if (playing) dwell = window.setTimeout(() => showStep(stepIndex + 1), DWELL_MS);
    };
    raf = requestAnimationFrame(frame);
    cancelStep = () => {
      cancelCamera();
      cancelAnimationFrame(raf);
      window.clearTimeout(dwell);
    };
  };

  // Pausing lets the current step finish.
  const setPlaying = (p: boolean) => {
    playing = p;
    window.clearTimeout(dwell);
    if (p && decode && stepDone) {
      // Play from the end starts over.
      showStep(stepIndex === decode.steps.length - 1 ? 0 : stepIndex + 1);
    } else showPanel();
  };

  const stopDecode = () => {
    if (!decode) return;
    cancelStep();
    decode = null;
    playing = false;
    layer?.setScene(null);
    showPanel();
    if (value) select(value);
    map.setProjection({ type: "globe" });
    const c = map.getCenter();
    const level = { elevation: 0, pitch: 0, bearing: map.getBearing(), padding: NO_PADDING };
    cancelStep = animateCamera(map, { center: [c.lng, c.lat], zoom: map.getZoom(), ...level }, 800, false);
    map.setCenterClampedToGround(true);
  };

  // --- Actions, held until the map has loaded ---

  let ready = false;
  let pending = () => {};
  const whenReady = (action: () => void) => {
    if (ready) action();
    else pending = action;
  };

  const requireCell = (cell: string) => {
    const c = cleanIndex(cell);
    if (!h3.isValidCell(c)) throw new Error(`Not an H3 cell: ${cell}`);
    return c;
  };

  const goto = (text: string, instant = false) => {
    const cell = requireCell(text);
    whenReady(() => {
      stopDecode();
      cancelStep();
      select(cell);
      const [lat, lng] = h3.cellToLatLng(cell);
      const mpp = CELL_M[h3.getResolution(cell)] / TARGET_PX;
      const zoom = Math.log2((2 * Math.PI * R_EARTH * Math.cos(radians(lat))) / (512 * mpp));
      const camera = { center: [lng, lat] as [number, number], zoom: Math.min(MAX_ZOOM, Math.max(0, zoom)), pitch: 0, padding: NO_PADDING };
      if (instant) map.jumpTo(camera);
      else map.flyTo({ ...camera, essential: true });
    });
  };

  const play = (text: string) => {
    const cell = requireCell(text);
    whenReady(() => {
      cancelStep();
      map.stop();
      setValue(cell);
      pick = null; // the highlight comes back at the last step
      map.setProjection(DECODE_PROJECTION);
      // Let the centre sit up on a face plane, not snap back to the ground.
      map.setCenterClampedToGround(false);
      const trace = decodeCell(cell);
      decode = { trace, steps: buildSteps(trace) };
      playing = true;
      showStep(0);
      // The panel opens below the map: bring both into view.
      root.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
  };

  const clear = () => {
    stopDecode();
    pick = null;
    map.triggerRepaint();
    setValue(null);
  };

  const copy = async () => {
    if (!value) return;
    await navigator.clipboard.writeText(value);
    copyButton.textContent = "Copied";
    window.setTimeout(() => (copyButton.textContent = "Copy"), 1200);
  };

  // --- Events ---

  slider.addEventListener("input", () => {
    opacity = Number(slider.value);
    opacityOut.textContent = `${Math.round(opacity * 100)}%`;
    map.triggerRepaint();
  });
  const isValidInput = () => h3.isValidCell(cleanIndex(input.value));
  input.addEventListener("input", (e) => {
    input.classList.toggle("is-invalid", input.value.trim() !== "" && !isValidInput());
    if ((e as InputEvent).inputType === "insertFromPaste" && isValidInput()) goto(input.value);
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && isValidInput()) goto(input.value);
    if (e.key === "Escape") showSelection();
  });
  input.addEventListener("blur", showSelection);

  map.on("style.load", () => map.setProjection({ type: "globe" }));
  map.on("load", () => {
    map.setSky({
      "sky-color": "#111111",
      "horizon-color": "#2b2b2b",
      "atmosphere-blend": ["interpolate", ["linear"], ["zoom"], 0, 1, 6, 0.4, 10, 0],
    });
    // Over the basemap's shapes, under the labels that follow them.
    const layers = map.getStyle().layers;
    const lastShape = layers.findLastIndex((l) => l.type !== "symbol");
    map.addLayer(
      createH3GridLayer(map, grid, () => pick, {
        get: () => (mouse ? { ...mouse, res: mid } : null),
        // h3-js indexes the exact point the GPU indexed, so a mismatch is the
        // shader's, not the gap between the drawn pixel and the cursor.
        onResult: (request, hit) => {
          const cpu = mouse && hit ? h3.latLngToCell(hit.lat, hit.lng, request.res) : null;
          const ok = !hit || !cpu || hit.index === cpu;
          gpu.classList.toggle("is-off", !ok);
          gpu.textContent = hit && cpu ? `GPU ${hit.index} ${ok ? "= h3-js" : `≠ h3-js ${cpu}`}` : "GPU —";
        },
      }),
      layers[lastShape + 1]?.id,
    );
    layer = createDecodeLayer(map);
    map.addLayer(layer.layer);

    map.on("mousemove", (e) => {
      mouse = { x: e.point.x, y: e.point.y };
      map.triggerRepaint();
    });
    map.getCanvas().addEventListener("mouseleave", () => {
      mouse = null;
      gpu.classList.remove("is-off");
      gpu.textContent = "GPU —";
    });
    map.on("click", (e) => {
      if (!decode) select(h3.latLngToCell(e.lngLat.lat, e.lngLat.lng, mid));
    });
    ready = true;
    pending();
  });

  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    cancelStep();
    map.remove();
  };

  Object.defineProperty(root, "value", {
    get: () => value,
    set: (cell: string | null) => (cell ? goto(cell) : clear()),
  });
  Object.assign(root, { goto: (cell: string) => goto(cell), play, destroy });

  showResolution();
  showSelection();
  if (initialCell && h3.isValidCell(cleanIndex(initialCell))) {
    if (autoplay) play(initialCell);
    else goto(initialCell, true);
  }
  return root;
}

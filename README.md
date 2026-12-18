# H3 Globe

[H3](https://h3geo.org) grids drawn per pixel on a [MapLibre](https://maplibre.org) globe, and a step-by-step animation of how an H3 index decodes. Packaged as an [Observable notebook](https://observablehq.com/notebook-kit/) that builds to a static site.

Notebook: https://jcolot.github.io/h3-globe/ · Original: https://timefli.es/experiments/h3-globe

## Run it

Needs Node 22.12 or later.

```sh
npm install
npm run dev      # live preview
npm run build    # static site in dist/
npm test         # the decoder against h3-js
```

`index.html` is the notebook. `?cell=<index>` selects a cell, and `&autoplay=1` plays its decode.

## Use the globe elsewhere

`createGlobe()` in `src/globe.ts` returns a plain DOM element, with no framework. Its `value` is the selected cell, and it fires `input` when that changes. It relies on Vite to bundle MapLibre's worker.

```js
import { createGlobe } from "./src/globe.ts";

const globe = createGlobe({ cell: "841fb47ffffffff" });
document.body.append(globe);
globe.addEventListener("input", () => console.log(globe.value));
globe.play("830800fffffffff");
```

`style` takes any MapLibre style. The default is OpenFreeMap's dark one, which needs no key.

## Source

| File | What it does |
| --- | --- |
| `src/h3GridLayer.ts` | MapLibre custom layer that draws the grids in the fragment shader, down to res 15 |
| `src/gpuIndex.ts` | `latLngToCell` in GLSL |
| `src/gpuIndexVerify.ts` | Checks it against h3-js |
| `src/h3Decode.ts` | `cellToLatLng`, kept as a step-by-step trace |
| `src/decodeAnimation.ts`, `src/decodeLayer.ts`, `src/cameraAnim.ts` | The decode's scenes, 3D drawing and camera |
| `src/globe.ts`, `src/decodePanel.ts` | The element and its controls |
| `src/h3Math.ts`, `src/h3Tables.ts` | Face geometry and lookup tables from H3 |

## Licence

BSD 3-Clause, see [LICENSE](LICENSE). Portions are derived from H3, under the Apache License 2.0, see [LICENSE-H3](LICENSE-H3).

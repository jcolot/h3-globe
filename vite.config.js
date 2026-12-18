import { config, observable } from "@observablehq/notebook-kit/vite";
import { defineConfig } from "vite";

const icon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><path d="M16 2 28 9v14l-12 7-12-7V9z" fill="#1e1e1e" stroke="#ececec" stroke-width="3"/></svg>`;
const head = `<link rel="icon" href="data:image/svg+xml,${encodeURIComponent(icon)}">
    <meta name="description" content="H3 grids drawn per pixel on a globe, and how an H3 index decodes, step by step.">`;

// config() sets a relative base, so the build works under any path,
// including https://<user>.github.io/<repo>/.
export default defineConfig({
  ...config(),
  plugins: [observable({ transformTemplate: (html) => html.replace("</head>", `${head}\n  </head>`) })],
});

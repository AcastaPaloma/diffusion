// Renders an .excalidraw scene to SVG using Excalidraw's own exporter in headless Chrome.
// Usage: node export.mjs <scene.excalidraw> <out.svg>
import { readFile, writeFile } from "node:fs/promises";
import { chromium } from "playwright-core";

const EXCALIDRAW_VERSION = "0.18.1";
const [, , scenePath, outPath] = process.argv;
if (!scenePath || !outPath) {
  console.error("usage: node export.mjs <scene.excalidraw> <out.svg>");
  process.exit(1);
}

const scene = JSON.parse(await readFile(scenePath, "utf8"));
const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const page = await browser.newPage();
  page.on("pageerror", (e) => console.error("[page error]", e.message));
  await page.setContent("<!doctype html><html><body></body></html>");
  const svg = await page.evaluate(
    async ({ scene, version }) => {
      window.EXCALIDRAW_ASSET_PATH = `https://esm.sh/@excalidraw/excalidraw@${version}/dist/prod/`;
      const { exportToSvg } = await import(`https://esm.sh/@excalidraw/excalidraw@${version}`);
      const el = await exportToSvg({
        elements: scene.elements.filter((e) => !e.isDeleted),
        appState: {
          ...(scene.appState || {}),
          exportBackground: true,
          exportWithDarkMode: false,
          exportEmbedScene: false,
        },
        files: scene.files || {},
        exportPadding: 32,
      });
      return el.outerHTML;
    },
    { scene, version: EXCALIDRAW_VERSION },
  );
  await writeFile(outPath, svg);
  console.log(`wrote ${outPath} (${(svg.length / 1e6).toFixed(1)} MB)`);
} finally {
  await browser.close();
}

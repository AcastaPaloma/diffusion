// Local check: screenshots docs/board.svg and the docs/index.html viewer.
// Usage: node board/preview.mjs <site dir with index.html, board.svg, board.excalidraw> <screenshot dir>
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { chromium } from "playwright-core";

const [, , root, outDir] = process.argv;
const types = { ".html": "text/html", ".svg": "image/svg+xml", ".excalidraw": "application/json" };
const server = createServer(async (req, res) => {
  try {
    const p = join(root, decodeURIComponent(req.url.split("?")[0]).replace(/\/$/, "/index.html"));
    const body = await readFile(p);
    res.writeHead(200, { "content-type": types[extname(p)] ?? "application/octet-stream" });
    res.end(body);
  } catch { res.writeHead(404); res.end(); }
}).listen(0);
const base = `http://localhost:${server.address().port}/`;

const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));

await page.setContent(`<img src="${base}board.svg" style="width:100%">`);
await page.waitForFunction(() => document.querySelector("img").complete);
await page.screenshot({ path: join(outDir, "svg.png"), fullPage: true });

await page.goto(base);
await page.waitForSelector("canvas", { timeout: 60000 });
await page.waitForTimeout(4000);
await page.screenshot({ path: join(outDir, "viewer.png") });
// drag to pan, to confirm the canvas is navigable
await page.mouse.move(800, 500); await page.mouse.down();
await page.mouse.move(400, 300, { steps: 10 }); await page.mouse.up();
await page.waitForTimeout(800);
await page.screenshot({ path: join(outDir, "viewer-dragged.png") });

console.log("errors:", errors.length ? errors : "none");
await browser.close();
server.close();

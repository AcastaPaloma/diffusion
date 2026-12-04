"""Interactive text-to-sprite demo in the browser.

Run from the project root, then open http://127.0.0.1:8000
    python -m unet.demo
    python -m unet.demo --device cpu        # leave the GPU entirely to training

The checkpoint is reloaded whenever training saves a better one.
"""
import argparse
import base64
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from unet.minilm import DATA_DIR, MiniLMEncoder
from unet.sample import load_unet, sample, to_pil
from vae.frozen import decode, load_frozen_decoder
from vae.training import get_device

ROOT = Path(__file__).resolve().parent.parent
MAX_IMAGES = 16
MAX_STEPS = 200


class Generator:
    def __init__(self, checkpoint_path, device):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device
        self.text = MiniLMEncoder()
        self.decoder = load_frozen_decoder(device)
        self.lock = threading.Lock()
        self.loaded_mtime = None
        self.model, self.epoch = None, None
        self.reload_if_changed()

        empty_tokens, empty_mask = self.text.encode([""])
        self.empty = (torch.from_numpy(empty_tokens).to(device), torch.from_numpy(empty_mask).to(device))

    def reload_if_changed(self):
        mtime = self.checkpoint_path.stat().st_mtime
        if mtime == self.loaded_mtime:
            return
        for attempt in range(3):  # training may be halfway through writing the file
            try:
                model, checkpoint = load_unet(self.checkpoint_path, self.device)
                break
            except Exception:
                if attempt == 2 and self.model is not None:
                    return  # keep the previous model and try again next time
                time.sleep(1.0)
        else:
            raise RuntimeError(f"Could not load {self.checkpoint_path}")
        self.model, self.epoch, self.loaded_mtime = model, checkpoint["epoch"], mtime
        print(f"Loaded {self.checkpoint_path.name} from epoch {self.epoch}", flush=True)

    def generate(self, prompt, guidance, steps, count, seed):
        with self.lock:
            self.reload_if_changed()
            started = time.time()

            tokens, mask = self.text.encode([prompt])
            context = torch.from_numpy(tokens).to(self.device).expand(count, -1, -1)
            mask = torch.from_numpy(mask).to(self.device).expand(count, -1)

            generator = torch.Generator().manual_seed(seed)
            latents = sample(self.model, context, mask, *self.empty,
                             steps=steps, guidance=guidance, generator=generator)
            images = to_pil(decode(self.decoder, latents), 1)  # 32x32; the page enlarges them

            urls = []
            for image in images:
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                urls.append("data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())
            return {
                "images": urls,
                "epoch": self.epoch,
                "seconds": round(time.time() - started, 2),
                "tokens": int(mask[0].sum()),
            }


def load_captions():
    captions = []
    for split in ("train", "val"):
        captions += pd.read_parquet(DATA_DIR / f"{split}_meta.parquet")["text"].dropna().tolist()
    return captions


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sprite generator</title>
<style>
  :root {
    --bg: #101114; --panel: #181a1f; --line: #2a2d35; --fg: #e8e9ec; --muted: #8b8f9a;
    --accent: #f2b33d; --accent-ink: #1a1405;
    color-scheme: dark;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 15px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 1040px; margin: 0 auto; padding: 28px 20px 60px; }
  header { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  h1 { font-size: 22px; margin: 0; letter-spacing: -0.01em; }
  .status { color: var(--muted); font-size: 13px; font-variant-numeric: tabular-nums; }

  form { margin-top: 18px; background: var(--panel); border: 1px solid var(--line);
         border-radius: 10px; padding: 16px; display: grid; gap: 14px; }
  .prompt-row { display: flex; gap: 8px; }
  .prompt-row input { flex: 1; min-width: 0; font: inherit; font-size: 17px; padding: 11px 13px;
                      color: var(--fg); background: var(--bg); border: 1px solid var(--line); border-radius: 8px; }
  .prompt-row input:focus { outline: 2px solid var(--accent); outline-offset: -1px; }
  button { font: inherit; border-radius: 8px; padding: 10px 14px; cursor: pointer;
           border: 1px solid var(--line); background: transparent; color: var(--fg); white-space: nowrap; }
  button:hover { border-color: var(--muted); }
  button.primary { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); font-weight: 600; }
  button.primary:disabled { opacity: .6; cursor: progress; }
  .controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px 20px; }
  label { display: grid; gap: 4px; font-size: 13px; color: var(--muted); }
  label output { color: var(--fg); font-variant-numeric: tabular-nums; }
  label .top { display: flex; justify-content: space-between; }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  .seed-row { display: flex; gap: 6px; }
  .seed-row input { width: 100%; font: inherit; padding: 6px 8px; color: var(--fg);
                    background: var(--bg); border: 1px solid var(--line); border-radius: 6px; }
  .seed-row button { padding: 6px 10px; }
  .hint { font-size: 12px; color: var(--muted); margin: 0; }
  .error { color: #ff8a80; }

  .run { margin-top: 22px; }
  .run-head { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
              color: var(--muted); font-size: 13px; margin-bottom: 8px; }
  .run-head b { color: var(--fg); font-weight: 600; font-size: 15px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(128px, 1fr)); gap: 8px; }
  .grid figure { margin: 0; background: #000; border: 1px solid var(--line); border-radius: 6px;
                 aspect-ratio: 1; display: grid; place-items: center; overflow: hidden; position: relative; }
  .grid img { width: 100%; height: 100%; image-rendering: pixelated; }
  .grid a { position: absolute; inset: auto 4px 4px auto; font-size: 11px; color: var(--muted);
            background: #000a; padding: 1px 5px; border-radius: 4px; text-decoration: none; opacity: 0; }
  .grid figure:hover a { opacity: 1; }
  .placeholder { color: var(--muted); padding: 40px 0; text-align: center; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Sprite generator</h1>
    <span class="status" id="status">Loading…</span>
  </header>

  <form id="form">
    <div class="prompt-row">
      <input id="prompt" autocomplete="off" placeholder="red potion bottle" value="red potion bottle" aria-label="Prompt">
      <button type="button" id="random" title="Use a caption from the dataset">Random caption</button>
      <button type="submit" class="primary" id="go">Generate</button>
    </div>
    <div class="controls">
      <label><span class="top">Guidance <output id="guidanceOut"></output></span>
        <input type="range" id="guidance" min="1" max="10" step="0.5" value="4"></label>
      <label><span class="top">Steps <output id="stepsOut"></output></span>
        <input type="range" id="steps" min="2" max="100" step="1" value="30"></label>
      <label><span class="top">Images <output id="countOut"></output></span>
        <input type="range" id="count" min="1" max="16" step="1" value="8"></label>
      <label><span class="top">Seed</span>
        <span class="seed-row"><input type="number" id="seed" value="0" min="0">
        <button type="button" id="dice" title="New random seed">New</button></span></label>
    </div>
    <p class="hint">Guidance 1 ignores the caption's extra push; 3–5 follows it closely; high values oversaturate.
      The same seed and settings give the same images, so change one thing at a time.
      Leave the prompt empty to see what the model draws with no caption.</p>
  </form>

  <section id="runs"><p class="placeholder">Your sprites will appear here.</p></section>
</main>

<script>
const $ = (id) => document.getElementById(id);
for (const id of ["guidance", "steps", "count"]) {
  const show = () => { $(id + "Out").textContent = $(id).value; };
  $(id).addEventListener("input", show); show();
}
$("dice").onclick = () => { $("seed").value = Math.floor(Math.random() * 1e6); };
$("random").onclick = async () => {
  const response = await fetch("/random-caption");
  $("prompt").value = (await response.json()).caption;
  $("prompt").focus();
};

fetch("/info").then(r => r.json()).then(info => {
  $("status").textContent = `checkpoint epoch ${info.epoch} · ${info.device}`;
});

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = {
    prompt: $("prompt").value.trim(),
    guidance: +$("guidance").value, steps: +$("steps").value,
    count: +$("count").value, seed: +$("seed").value || 0,
  };
  $("go").disabled = true; $("go").textContent = "Generating…";
  try {
    const response = await fetch("/generate", { method: "POST", body: JSON.stringify(body) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || response.statusText);
    $("status").textContent = `checkpoint epoch ${result.epoch} · ${result.seconds}s`;
    addRun(body, result);
  } catch (error) {
    $("status").innerHTML = `<span class="error">${error.message}</span>`;
  } finally {
    $("go").disabled = false; $("go").textContent = "Generate";
  }
});

function addRun(settings, result) {
  document.querySelector(".placeholder")?.remove();
  const run = document.createElement("article");
  run.className = "run";
  const name = settings.prompt || "(no caption)";
  run.innerHTML = `<div class="run-head"><b></b>
    <span>guidance ${settings.guidance} · ${settings.steps} steps · seed ${settings.seed}
    · epoch ${result.epoch} · ${result.seconds}s</span></div><div class="grid"></div>`;
  run.querySelector("b").textContent = name;
  const grid = run.querySelector(".grid");
  result.images.forEach((url, i) => {
    const figure = document.createElement("figure");
    figure.innerHTML = `<img alt=""><a download>save</a>`;
    figure.querySelector("img").src = url;
    figure.querySelector("img").alt = name;
    const link = figure.querySelector("a");
    link.href = url;
    link.download = `${name.replace(/[^a-z0-9]+/gi, "_")}_seed${settings.seed}_${i}.png`;
    grid.appendChild(figure);
  });
  $("runs").prepend(run);
}
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "unet_best.pt"))
    parser.add_argument("--device", help="Defaults to the GPU when available")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    device = get_device(args.device)
    generator = Generator(args.checkpoint, device)
    captions = load_captions()
    rng = np.random.default_rng()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, payload, status=200):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/info":
                self.send_json({"epoch": generator.epoch, "device": str(device)})
            elif self.path == "/random-caption":
                self.send_json({"caption": captions[rng.integers(len(captions))]})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/generate":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
                result = generator.generate(
                    prompt=str(request.get("prompt", ""))[:300],
                    guidance=float(np.clip(request.get("guidance", 4.0), 0.0, 20.0)),
                    steps=int(np.clip(request.get("steps", 30), 1, MAX_STEPS)),
                    count=int(np.clip(request.get("count", 8), 1, MAX_IMAGES)),
                    seed=int(request.get("seed", 0)) % (2**63),
                )
                self.send_json(result)
            except Exception as error:  # show the problem on the page instead of a dead request
                self.send_json({"error": f"{type(error).__name__}: {error}"}, status=500)

        def log_message(self, format, *values):
            pass

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Sprite demo at http://{args.host}:{args.port}  (device {device}, Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

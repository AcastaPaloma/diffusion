import argparse
import io
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import torch
from PIL import Image

from encoder import Encoder
from decoder import Decoder
from loader import PixelDataLoader


ROOT = Path(__file__).resolve().parent


def tensor_to_png(image):
    array = (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    output = io.BytesIO()
    Image.fromarray(array, "RGB").save(output, format="PNG")
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "vae_best.pt"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--count", type=int, default=192)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    enc = Encoder().to(device)
    dec = Decoder().to(device)
    enc.load_state_dict(checkpoint["encoder"])
    dec.load_state_dict(checkpoint["decoder"])
    enc.eval()
    dec.eval()
    loader = PixelDataLoader(split=args.split)

    indices = list(range(len(loader)))
    random.Random(42).shuffle(indices)
    indices = indices[:min(args.count, len(indices))]

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, content, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                html = PAGE.replace("__COUNT__", str(len(indices)))
                self.send_bytes(html.encode(), "text/html; charset=utf-8")
                return
            if parsed.path == "/indices":
                self.send_bytes(json.dumps(indices).encode(), "application/json")
                return
            if parsed.path in ("/image", "/reconstruct"):
                index = int(parse_qs(parsed.query).get("index", ["0"])[0])
                index = indices[index] if 0 <= index < len(indices) else indices[0]
                image = loader.load_tensor(index).to(device)
                if parsed.path == "/image":
                    content = tensor_to_png(image)
                else:
                    with torch.inference_mode():
                        z, mean, _ = enc(image.unsqueeze(0))
                        recon = dec(mean)
                    content = tensor_to_png(recon.squeeze(0))
                self.send_bytes(content, "image/png")
                return
            self.send_bytes(b"Not found", "text/plain")

        def log_message(self, format, *values):
            print(f"{self.address_string()} - {format % values}")

    print(f"Serving reconstructions at http://{args.host}:{args.port}")
    print(f"Checkpoint: {args.checkpoint}")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


PAGE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VAE Reconstruction Viewer</title>
<style>
:root { color-scheme: dark; --bg:#101113; --panel:#181a1d; --line:#30343a; --text:#f4f5f7; --muted:#9da3ad; --accent:#79a6ff; }
* { box-sizing:border-box; }
body { margin:0; min-height:100vh; background:var(--bg); color:var(--text); font:14px/1.4 Inter,system-ui,sans-serif; }
.app { display:grid; grid-template-columns:220px minmax(0,1fr); height:100vh; }
.side { border-right:1px solid var(--line); padding:16px 10px; overflow:auto; background:var(--panel); }
.side h1 { margin:0 8px 12px; font-size:15px; }
.grid { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; }
.thumb { width:100%; aspect-ratio:1; border:1px solid var(--line); border-radius:6px; cursor:pointer; image-rendering:pixelated; background:#fff1; }
.thumb:hover { border-color:var(--accent); }
.thumb.active { border:2px solid var(--accent); }
main { min-width:0; display:grid; place-items:center; padding:32px; }
.stage { width:min(82vh,820px); }
.top { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:14px; }
.top h2 { margin:0; font-size:18px; }
.top span { color:var(--muted); }
.pairs { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
.pair { margin:0; }
.pair span { display:block; margin-bottom:8px; color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.12em; }
.frame { aspect-ratio:1; display:grid; place-items:center; border:1px solid var(--line); border-radius:10px; background-image:linear-gradient(45deg,#262a30 25%,transparent 25%,transparent 75%,#262a30 75%),linear-gradient(45deg,#262a30 25%,transparent 25%,transparent 75%,#262a30 75%); background-size:20px 20px; background-position:0 0,10px 10px; }
.frame img { width:100%; height:100%; object-fit:contain; image-rendering:pixelated; }
@media (max-width:700px) { .app { grid-template-columns:112px minmax(0,1fr); } .side { padding:10px 6px; } .grid { grid-template-columns:repeat(2,1fr); } main { padding:16px; } .pairs { gap:8px; } }
</style>
</head>
<body>
<div class="app">
  <aside class="side"><h1>Images (__COUNT__)</h1><div id="grid" class="grid"></div></aside>
  <main>
    <div class="stage">
      <div class="top"><h2>Reconstruction</h2><span id="label">Select an image</span></div>
      <div class="pairs">
        <figure class="pair"><span>Original</span><div class="frame"><img id="original" alt="Original image"></div></figure>
        <figure class="pair"><span>Reconstruction</span><div class="frame"><img id="reconstruction" alt="Model reconstruction"></div></figure>
      </div>
    </div>
  </main>
</div>
<script>
const grid = document.getElementById("grid");
const original = document.getElementById("original");
const reconstruction = document.getElementById("reconstruction");
const label = document.getElementById("label");
async function selectImage(position) {
  document.querySelectorAll(".thumb").forEach((el, i) => el.classList.toggle("active", i === position));
  original.src = `/image?index=${position}`;
  reconstruction.src = `/reconstruct?index=${position}`;
  label.textContent = `Sample ${position + 1}`;
}
fetch("/indices").then(r => r.json()).then(indices => {
  indices.forEach((datasetIndex, position) => {
    const img = document.createElement("img");
    img.className = "thumb";
    img.src = `/image?index=${position}`;
    img.alt = `Dataset image ${datasetIndex}`;
    img.addEventListener("click", () => selectImage(position));
    grid.appendChild(img);
  });
  if (indices.length) selectImage(0);
});
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()

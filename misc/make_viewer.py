"""Build a static viewer.html showing N random sprites with captions underneath.

Usage (from anywhere):
  uv run --python 3.12 --with pyarrow python -I make_viewer.py [--split train] [--seed 0] [--count 20]

Splits: train, val, val_binding, val_unseen, val_patterns, val_r6
Re-run with another --seed to reshuffle.
"""
import argparse
import base64
import glob
import html
import io
import os
import random
import struct
import zlib

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(HERE, "data", "pixelart-172k", "data"))
ap.add_argument("--split", default="train")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--count", type=int, default=20)
ap.add_argument("--out", default=os.path.join(HERE, "viewer.html"))
a = ap.parse_args()

COLS = ["image", "caption", "caption_alt", "category", "backend", "flags", "native_width", "native_height"]
random.seed(a.seed)
shards = sorted(glob.glob(os.path.join(a.data, f"{a.split}-0*.parquet")))
assert shards, f"no shards for split {a.split!r} in {a.data}"
shard = random.choice(shards)
pf = pq.ParquetFile(shard)
group = random.randrange(pf.num_row_groups)
have = [c for c in COLS if c in pf.schema_arrow.names]
rows = pf.read_row_group(group, columns=have).to_pylist()
rows = random.sample(rows, min(a.count, len(rows)))


def decode_png_rgba(png: bytes):
    """Tiny PNG decoder for 8-bit RGBA, non-interlaced (what this dataset uses). Returns list of (r,g,b,a)."""
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(png):
        n, typ = struct.unpack(">I4s", png[pos:pos + 8])
        chunk = png[pos + 8:pos + 8 + n]
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", chunk)
            if (bd, ct, il) != (8, 6, 0):
                return None
        elif typ == b"IDAT":
            idat += chunk
        pos += 12 + n
    raw, bpp, stride = zlib.decompress(idat), 4, w * 4
    out, prev = [], bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            l = line[i - bpp] if i >= bpp else 0
            u, ul = prev[i], (prev[i - bpp] if i >= bpp else 0)
            if f == 1: line[i] = (line[i] + l) & 255
            elif f == 2: line[i] = (line[i] + u) & 255
            elif f == 3: line[i] = (line[i] + ((l + u) >> 1)) & 255
            elif f == 4:
                p = l + u - ul
                pa, pb, pc = abs(p - l), abs(p - u), abs(p - ul)
                pr = l if (pa <= pb and pa <= pc) else (u if pb <= pc else ul)
                line[i] = (line[i] + pr) & 255
        out.append(line); prev = line
    return [tuple(r[x * 4:x * 4 + 4]) for r in out for x in range(w)]


def stray_magenta(png: bytes) -> int:
    """Count opaque dark-magenta-ish pixels left over from background keying."""
    px = decode_png_rgba(png)
    if px is None:
        return -1
    return sum(1 for r, g, b, al in px if al > 0 and r > 100 and b > 100 and g < 60 and abs(r - b) < 70)


cards, n_stray = [], 0
for r in rows:
    png = r["image"]["bytes"]
    b64 = base64.b64encode(png).decode()
    sm = stray_magenta(png)
    n_stray += sm > 0
    badges = []
    if sm > 0: badges.append(f'<span class="b warn">{sm} magenta-ish px</span>')
    if r.get("flags"): badges.append(f'<span class="b">{html.escape(str(r["flags"]))}</span>')
    alt = f'<span class="alt">{html.escape(r["caption_alt"])}</span>' if r.get("caption_alt") else ""
    meta = " · ".join(x for x in [html.escape(str(r.get("category", ""))), html.escape(str(r.get("backend", "")))] if x)
    cards.append(
        f'<figure><div class="frame"><img src="data:image/png;base64,{b64}" alt="{html.escape(r["caption"])}"></div>'
        f'<figcaption><span class="cap">{html.escape(r["caption"])}</span>{alt}'
        f'<span class="meta">{meta}</span>{"".join(badges)}</figcaption></figure>'
    )

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pixelart 172k Samples</title>
<style>
:root {{
  --bg:#f6f5f2; --card:#ffffff; --ink:#1d1d1f; --muted:#6b6b72; --line:#e2e0da;
  --check-a:#e9e7e1; --check-b:#f6f5f2; --warn-bg:#fdecec; --warn-ink:#a3262a;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --bg:#16161a; --card:#1f1f25; --ink:#f0f0f2; --muted:#9a9aa3; --line:#2f2f38;
    --check-a:#2a2a31; --check-b:#222228; --warn-bg:#3a1d20; --warn-ink:#ff8a8f;
  }}
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font:15px/1.4 -apple-system, system-ui, "Segoe UI", sans-serif; }}
main {{ max-width:1100px; margin:0 auto; padding:28px 16px 48px; }}
h1 {{ font-size:20px; margin:0 0 4px; }}
p.sub {{ margin:0 0 22px; color:var(--muted); font-size:13px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(170px, 1fr)); gap:14px; }}
figure {{ margin:0; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:10px; }}
.frame {{ aspect-ratio:1; border-radius:8px; display:grid; place-items:center;
  background-image:
    linear-gradient(45deg, var(--check-a) 25%, transparent 25%, transparent 75%, var(--check-a) 75%),
    linear-gradient(45deg, var(--check-a) 25%, transparent 25%, transparent 75%, var(--check-a) 75%);
  background-color:var(--check-b); background-size:16px 16px; background-position:0 0, 8px 8px; }}
.frame img {{ width:100%; height:100%; image-rendering:pixelated; image-rendering:crisp-edges; }}
figcaption {{ margin-top:9px; display:flex; flex-direction:column; gap:3px; align-items:flex-start; }}
.cap {{ font-weight:600; font-size:14px; overflow-wrap:anywhere; }}
.alt {{ color:var(--muted); font-size:12.5px; font-style:italic; overflow-wrap:anywhere; }}
.meta {{ color:var(--muted); font-size:11.5px; overflow-wrap:anywhere; }}
.b {{ font-size:11px; padding:1px 7px; border-radius:99px; border:1px solid var(--line); color:var(--muted); }}
.b.warn {{ background:var(--warn-bg); color:var(--warn-ink); border-color:transparent; }}
</style></head>
<body><main>
<h1>pixelart-172k — {len(rows)} random samples ({html.escape(a.split)})</h1>
<p class="sub">32×32 RGBA shown at ~5× with nearest-neighbor. Checkerboard = transparency. Bold = training caption; italic = alternative caption.
{n_stray} of {len(rows)} contain magenta-ish pixels (may be legitimate colour, not a defect). Source: {html.escape(os.path.basename(shard))}, seed {a.seed}.</p>
<div class="grid">
{"".join(cards)}
</div>
</main></body></html>
"""
with open(a.out, "w") as f:
    f.write(page)
print(f"wrote {a.out}: {len(rows)} sprites from {os.path.basename(shard)} (row group {group}); stray-magenta: {n_stray}")

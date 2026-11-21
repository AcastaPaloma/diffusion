"""Pack pixelart-172k into training-ready arrays + caption embeddings.

Outputs in data/packed/:
  {split}_images.npy   (N,32,32,4) uint8 RGBA, alpha is 0 or 255
  {split}_meta.parquet  per-row: caption_id, caption_alt_id (-1 if none), text, category, hint,
                        backend, flags, native_width/height, purity, n_colors, n_magenta
  texts.json           unique caption strings (index = caption id)
  text_emb.npy         (U,384) float16, L2-normalised MiniLM embeddings aligned with texts.json
  pack_info.json       counts + provenance

Run:
  uv run --python 3.12 --with pyarrow --with pillow --with numpy --with onnxruntime --with tokenizers \
      python -I pack_dataset.py
Pixels are NOT altered; stray-magenta rows are only counted (n_magenta) so training can filter or fix them.
"""
import glob
import io
import json
import os
import time

import numpy as np
import onnxruntime as ort
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data", "pixelart-172k", "data")
OUT = os.path.join(HERE, "data", "packed")
MODEL = os.path.join(HERE, "models", "minilm")
SPLITS = ["train", "val", "val_binding", "val_unseen", "val_patterns", "val_r6"]
META_COLS = ["caption", "caption_alt", "text", "category", "hint", "backend", "flags",
             "native_width", "native_height", "purity", "n_colors"]
os.makedirs(OUT, exist_ok=True)

# Every caption is PREFIX + subject (alt captions: PREFIX + hint + subject). The prefix is constant, so it
# only dilutes the pooled embedding; we embed the remainder. Client code must strip it from user input too.
PREFIX = "pixel art icon of a "


def strip(s):
    return s[len(PREFIX):] if s.startswith(PREFIX) else s


def read_split(split):
    files = sorted(glob.glob(os.path.join(SRC, f"{split}-0*.parquet")))
    assert files, f"no files for split {split}"
    tables = [pq.read_table(f) for f in files]
    return pa.concat_tables(tables)


def decode_images(col):
    n = len(col)
    arr = np.empty((n, 32, 32, 4), np.uint8)
    for i, cell in enumerate(col.to_pylist()):
        im = Image.open(io.BytesIO(cell["bytes"])).convert("RGBA")
        assert im.size == (32, 32), (i, im.size)
        arr[i] = np.asarray(im)
    return arr


def count_magenta(arr):
    r, g, b, a = (arr[..., k].astype(np.int16) for k in range(4))
    m = (a > 0) & (r > 100) & (b > 100) & (g < 60) & (np.abs(r - b) < 70)
    return m.sum(axis=(1, 2)).astype(np.int16)


class Encoder:
    def __init__(self):
        self.tok = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
        self.tok.enable_truncation(max_length=64)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        so = ort.SessionOptions()
        self.sess = ort.InferenceSession(os.path.join(MODEL, "model_quantized.onnx"), so,
                                         providers=["CPUExecutionProvider"])
        self.names = [i.name for i in self.sess.get_inputs()]

    def encode(self, texts, bs=256):
        order = np.argsort([len(t) for t in texts], kind="stable")      # batch similar lengths together
        out = np.empty((len(texts), 384), np.float32)
        for s in range(0, len(texts), bs):
            idx = order[s:s + bs]
            enc = self.tok.encode_batch([texts[j] for j in idx])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.names:
                feed["token_type_ids"] = np.zeros_like(ids)
            hs = self.sess.run(None, feed)[0]                            # (B,T,384)
            m = mask[..., None].astype(np.float32)
            pooled = (hs * m).sum(1) / np.clip(m.sum(1), 1e-9, None)     # mean pooling
            pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
            out[idx] = pooled
        return out


def main():
    t0 = time.time()
    tables, images = {}, {}
    for sp in SPLITS:
        tb = read_split(sp)
        images[sp] = decode_images(tb["image"])
        tables[sp] = tb
        print(f"[{time.time()-t0:5.0f}s] decoded {sp}: {images[sp].shape}", flush=True)

    # unique text table: every caption and caption_alt across all splits
    texts = set()
    for tb in tables.values():
        texts.update(strip(t) for t in tb["caption"].to_pylist())
        texts.update(strip(t) for t in tb["caption_alt"].to_pylist() if t)
    texts = sorted(texts)
    tid = {t: i for i, t in enumerate(texts)}
    print(f"[{time.time()-t0:5.0f}s] {len(texts)} unique texts to embed", flush=True)

    enc = Encoder()
    emb = enc.encode(texts).astype(np.float16)
    np.save(os.path.join(OUT, "text_emb.npy"), emb)
    with open(os.path.join(OUT, "texts.json"), "w") as f:
        json.dump(texts, f)
    print(f"[{time.time()-t0:5.0f}s] embeddings {emb.shape} {emb.dtype}", flush=True)

    info = {"source": "azyg0s/pixelart-172k (MIT)", "encoder": "Xenova/all-MiniLM-L6-v2 int8 ONNX (Apache-2.0)",
            "emb_dim": 384, "n_texts": len(texts), "prefix_stripped": PREFIX, "splits": {}}
    for sp in SPLITS:
        tb, arr = tables[sp], images[sp]
        nm = count_magenta(arr)
        cols = {}
        for c in META_COLS:
            if c in tb.column_names and c not in ("caption", "caption_alt"):
                v = tb[c].to_pylist()
                if c == "flags":
                    v = [",".join(x) if isinstance(x, list) else (x or "") for x in v]
                cols[c] = v
        cols["caption_id"] = np.array([tid[strip(t)] for t in tb["caption"].to_pylist()], np.int32)
        cols["caption_alt_id"] = np.array([tid[strip(t)] if t else -1 for t in tb["caption_alt"].to_pylist()], np.int32)
        cols["n_magenta"] = nm
        pq.write_table(pa.table(cols), os.path.join(OUT, f"{sp}_meta.parquet"))
        np.save(os.path.join(OUT, f"{sp}_images.npy"), arr)
        info["splits"][sp] = {"n": int(len(arr)), "with_stray_magenta": int((nm > 0).sum()),
                              "with_alt_caption": int((cols["caption_alt_id"] >= 0).sum())}
        print(f"[{time.time()-t0:5.0f}s] wrote {sp}: {info['splits'][sp]}", flush=True)
    with open(os.path.join(OUT, "pack_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()

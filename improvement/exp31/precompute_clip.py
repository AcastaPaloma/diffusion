"""Experiment 3.1, Step 1: precompute frozen CLIP per-token features for every caption.

Uses openai/clip-vit-base-patch32 (the exact visual-language text encoder already
introduced in unet/text_conditioner.py), keeping every real token vector up to
MAX_TOKENS = 20 (the longest caption in texts.json is 18 CLIP BPE tokens, including
<|startoftext|> and <|endoftext|>).

Why max_length=20 is mathematically identical to 77 for all real tokens:
  CLIP's text transformer uses strict causal self-attention, so trailing padding tokens
  never influence earlier tokens, and positions 0..19 use the exact same positional
  embeddings as in a 77-token sequence. Padding to 20 matches MiniLM's sequence length
  for a fair speed/attention ablation and keeps the cache compact (~3.5 GB in fp16).

Writes to improvement/exp31/cache/ (leaving data/packed/ untouched):
    clip_tokens.npy     (168935, 20, 512) float16   per-token last_hidden_state
    clip_mask.npy       (168935, 20)      bool      True for real tokens + EOS, False for pad
    clip_pooled.npy     (168935, 512)     float16   pooled EOS text vector (useful for Exp 3.2)

Run from the project root (takes ~1-2 min on MPS):
    python -m improvement.exp31.precompute_clip
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPTextModel, CLIPTokenizer

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from unet.minilm import DATA_DIR
from vae.training import get_device

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache"
MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_DIM = 512
CLIP_MAX_TOKENS = 20

TOKENS_PATH = CACHE_DIR / "clip_tokens.npy"
MASK_PATH = CACHE_DIR / "clip_mask.npy"
POOLED_PATH = CACHE_DIR / "clip_pooled.npy"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device")
    args = parser.parse_args()

    device = get_device(args.device)
    texts = json.loads((DATA_DIR / "texts.json").read_text())
    texts = texts + [""]  # last row is the empty caption for classifier-free guidance
    n = len(texts)

    tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)
    encoder = CLIPTextModel.from_pretrained(MODEL_NAME).to(device).eval()
    encoder.requires_grad_(False)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokens = np.empty((n, CLIP_MAX_TOKENS, CLIP_DIM), dtype=np.float16)
    mask = np.empty((n, CLIP_MAX_TOKENS), dtype=bool)
    pooled = np.empty((n, CLIP_DIM), dtype=np.float16)

    started = time.time()
    print(f"Encoding {n:,} captions with {MODEL_NAME} (max_tokens={CLIP_MAX_TOKENS}) on {device}...",
          flush=True)

    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        enc = tokenizer(
            texts[start:end],
            padding="max_length",
            truncation=True,
            max_length=CLIP_MAX_TOKENS,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        out = encoder(input_ids=input_ids, attention_mask=attn_mask)
        tokens[start:end] = out.last_hidden_state.cpu().numpy().astype(np.float16)
        mask[start:end] = attn_mask.cpu().numpy().astype(bool)
        pooled[start:end] = out.pooler_output.cpu().numpy().astype(np.float16)

        if (start // args.batch_size) % 40 == 0 or end == n:
            print(f"  {end:6d}/{n} ({time.time() - started:.1f}s)", flush=True)

    np.save(TOKENS_PATH, tokens)
    np.save(MASK_PATH, mask)
    np.save(POOLED_PATH, pooled)

    print(f"Done in {time.time() - started:.1f}s -> {CACHE_DIR}")
    print(f"  clip_tokens {tokens.shape} ({tokens.nbytes / 1e9:.2f} GB)")
    print(f"  clip_mask   {mask.shape}; real tokens/caption: mean {mask.sum(1).mean():.2f}, "
          f"max {mask.sum(1).max()}; empty caption has {mask[-1].sum()} tokens")


if __name__ == "__main__":
    main()

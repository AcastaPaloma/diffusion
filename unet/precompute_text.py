"""Embed every caption once with the int8 MiniLM, keeping all token vectors.

onnxruntime isn't installed in the conda env, so run it through uv (the env stays untouched).
From the project root:
    uv run --with numpy --with tokenizers --with onnxruntime python -m unet.precompute_text
"""
import json

import numpy as np

from unet.minilm import DATA_DIR, MASK_PATH, MAX_TOKENS, TEXT_DIM, TOKENS_PATH, MiniLMEncoder


def main(batch_size=512):
    texts = json.loads((DATA_DIR / "texts.json").read_text())
    texts = texts + [""]  # the last row is the empty caption, used for classifier-free guidance

    encoder = MiniLMEncoder()
    tokens = np.empty((len(texts), MAX_TOKENS, TEXT_DIM), dtype=np.float16)
    mask = np.empty((len(texts), MAX_TOKENS), dtype=bool)
    for start in range(0, len(texts), batch_size):
        batch_tokens, batch_mask = encoder.encode(texts[start : start + batch_size])
        tokens[start : start + batch_size] = batch_tokens
        mask[start : start + batch_size] = batch_mask
        if (start // batch_size) % 40 == 0:
            print(f"{start}/{len(texts)}", flush=True)

    np.save(TOKENS_PATH, tokens)
    np.save(MASK_PATH, mask)
    print(f"tokens {tokens.shape} -> {TOKENS_PATH} ({tokens.nbytes / 1e9:.2f} GB)")
    print(f"mask   {mask.shape} -> {MASK_PATH}; real tokens per text: mean {mask.sum(1).mean():.1f}, "
          f"max {mask.sum(1).max()}; empty caption has {mask[-1].sum()}")

    # Check against the pooled embeddings that were packed earlier with the same model
    pooled = np.load(DATA_DIR / "text_emb.npy", mmap_mode="r")
    sample = np.random.default_rng(0).choice(len(texts) - 1, 2000, replace=False)
    mine = (tokens[sample].astype(np.float32) * mask[sample][..., None]).sum(1) / mask[sample].sum(1, keepdims=True)
    mine /= np.linalg.norm(mine, axis=1, keepdims=True)
    theirs = np.asarray(pooled[np.sort(sample)], dtype=np.float32)
    cosine = (mine[np.argsort(sample)] * theirs).sum(1)
    print(f"cosine to the packed pooled embeddings: min {cosine.min():.4f}, mean {cosine.mean():.4f}")


if __name__ == "__main__":
    main()

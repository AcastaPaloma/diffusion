"""Frozen-VAE latents paired with cached MiniLM caption features, for U-Net training."""
import numpy as np
import pandas as pd
import torch

from unet.minilm import DATA_DIR, MASK_PATH, TOKENS_PATH


def latents_path(split):
    return DATA_DIR / f"{split}_latents.npy"


class TextCache:
    """MiniLM token vectors for every caption, kept on the device (about 2.6 GB in fp16)."""

    def __init__(self, device="cpu"):
        for path in (TOKENS_PATH, MASK_PATH):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; run: python -m unet.precompute_text")
        self.tokens = torch.from_numpy(np.load(TOKENS_PATH)).to(device)  # (N + 1, 20, 384) fp16
        self.mask = torch.from_numpy(np.load(MASK_PATH)).to(device)      # (N + 1, 20) bool
        self.empty_id = len(self.tokens) - 1  # the empty caption, for classifier-free guidance

    def get(self, text_ids):
        """Caption ids (B,) -> tokens (B, 20, 384) float32, mask (B, 20) bool."""
        text_ids = torch.as_tensor(text_ids, device=self.tokens.device)
        return self.tokens[text_ids].float(), self.mask[text_ids]


class LatentCaptionData:
    """Latents (N, 4, 8, 8) held on the device, with the id of one caption per latent."""

    def __init__(self, split, device="cpu"):
        path = latents_path(split)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run: python -m unet.precompute_latents")

        self.latents = torch.from_numpy(np.load(path)).to(device)
        meta = pd.read_parquet(DATA_DIR / f"{split}_meta.parquet")
        self.text_ids = meta["caption_id"].to_numpy()
        if len(self.text_ids) != len(self.latents):
            raise ValueError(f"{split}: {len(self.latents)} latents but {len(self.text_ids)} captions")

    def __len__(self):
        return len(self.latents)

    def iter_batches(self, batch_size, shuffle=True, drop_last=False, seed=None):
        """Yields (latents (B, 4, 8, 8), caption ids: numpy array of B ints)."""
        indices = np.arange(len(self))
        if shuffle:
            np.random.default_rng(seed).shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            if drop_last and len(batch) < batch_size:
                break
            index_tensor = torch.as_tensor(batch, device=self.latents.device)
            yield self.latents[index_tensor], self.text_ids[batch]

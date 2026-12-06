"""Experiment 2.3: augmented training dataset (flips + VAE posterior sampling + alt captions)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from improvement.exp23.precompute_augmented import CACHE_DIR
from unet.data import latents_path
from unet.minilm import DATA_DIR


class AugmentedLatentCaptionData:
    """Training latents with three free diversity upgrades:
      1. Image-space horizontal flip (50% chance, skipped for left/right captions)
      2. VAE posterior sampling: z = mean + std * eps (matches VAE uncertainty)
      3. Alt captions: 50% chance of using caption_alt_id when available (~40k rows)
    """

    def __init__(self, device="cpu", cache_dir=CACHE_DIR):
        cache_dir = Path(cache_dir)
        req = (
            cache_dir / "train_latents_std.npy",
            cache_dir / "train_latents_flip_mean.npy",
            cache_dir / "train_latents_flip_std.npy",
        )
        for path in req:
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing; run: python -m improvement.exp23.precompute_augmented"
                )

        self.device = device
        self.orig_mean = torch.from_numpy(np.load(latents_path("train"))).to(device)            # fp32
        self.orig_std = torch.from_numpy(np.load(req[0])).to(device)                            # fp16
        self.flip_mean = torch.from_numpy(np.load(req[1])).to(device)                           # fp16
        self.flip_std = torch.from_numpy(np.load(req[2])).to(device)                            # fp16

        meta = pd.read_parquet(DATA_DIR / "train_meta.parquet")
        self.text_ids = meta["caption_id"].to_numpy()
        self.alt_ids = meta["caption_alt_id"].to_numpy()
        has_lr = meta["text"].fillna("").str.lower().str.contains(r"\b(?:left|right)\b", regex=True).to_numpy()
        self.can_flip = ~has_lr

        if len(self.text_ids) != len(self.orig_mean):
            raise ValueError(f"train: {len(self.orig_mean)} latents vs {len(self.text_ids)} captions")

    def __len__(self):
        return len(self.orig_mean)

    def iter_batches(self, batch_size, shuffle=True, drop_last=True, seed=None,
                     flip_prob=0.5, alt_caption_prob=0.5, sample_posterior=True):
        rng = np.random.default_rng(seed)
        indices = np.arange(len(self))
        if shuffle:
            rng.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            if drop_last and len(batch) < batch_size:
                break

            idx = torch.as_tensor(batch, device=self.device)
            do_flip = (rng.random(len(batch)) < flip_prob) & self.can_flip[batch]
            flip_mask = torch.as_tensor(do_flip, device=self.device).view(-1, 1, 1, 1)

            mean = torch.where(flip_mask, self.flip_mean[idx].float(), self.orig_mean[idx])
            if sample_posterior:
                std = torch.where(flip_mask, self.flip_std[idx].float(), self.orig_std[idx].float())
                latents = mean + std * torch.randn_like(mean)
            else:
                latents = mean

            use_alt = (self.alt_ids[batch] >= 0) & (rng.random(len(batch)) < alt_caption_prob)
            cids = np.where(use_alt, self.alt_ids[batch], self.text_ids[batch])
            yield latents, cids

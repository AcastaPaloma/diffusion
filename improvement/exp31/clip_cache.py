"""Experiment 3.1: cached CLIP token lookup mirroring unet/data.py's TextCache."""
from pathlib import Path

import numpy as np
import torch

from improvement.exp31.precompute_clip import MASK_PATH, POOLED_PATH, TOKENS_PATH


class CLIPTextCache:
    """Per-token CLIP vectors kept in CPU RAM (~3.5 GB fp16) and sliced to device per batch.

    Keeping the full fp16 table on CPU avoids duplicating 3.5 GB inside MPS buffers
    (especially handy when evaluating MiniLM + CLIP models side-by-side) while moving
    a 256-caption batch (~5 MB) takes <0.3 ms on Apple Silicon unified memory.
    """

    def __init__(self, device="cpu", tokens_path=TOKENS_PATH, mask_path=MASK_PATH,
                 pooled_path=POOLED_PATH, load_pooled=False):
        for path in (tokens_path, mask_path):
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"{path} is missing; run: python -m improvement.exp31.precompute_clip"
                )
        self.device = torch.device(device)
        self.tokens = torch.from_numpy(np.load(tokens_path))  # (N + 1, 20, 512) fp16 on CPU
        self.mask = torch.from_numpy(np.load(mask_path))      # (N + 1, 20) bool on CPU
        self.pooled = torch.from_numpy(np.load(pooled_path)) if (load_pooled and Path(pooled_path).exists()) else None
        self.empty_id = len(self.tokens) - 1

    def get(self, text_ids):
        """Caption ids (B,) -> tokens (B, 20, 512) float32 on device, mask (B, 20) bool on device."""
        idx = torch.as_tensor(np.asarray(text_ids, dtype=np.int64))
        return (
            self.tokens[idx].to(self.device, dtype=torch.float32),
            self.mask[idx].to(self.device),
        )

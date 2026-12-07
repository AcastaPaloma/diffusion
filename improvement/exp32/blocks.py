"""Experiment 3.2: upgraded U-Net building blocks.

Three surgical fixes to the architectural blind spots in unet/utilities.py:
  1. 2D sinusoidal positional embeddings added to spatial tokens inside SpatialTransformer
     (gives self- and cross-attention explicit (y, x) grid coordinates for symmetry,
     1px outlines, and repeating geometric patterns like stripes/dots/checkers).
  2. AdaGN (scale-and-shift) conditioning inside ResidualBlock applied AFTER GroupNorm
     (lets time + pooled text dynamically gate channel gain across noise levels, instead
     of shift-only addition before norm2).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from unet.utilities import Attention


def build_2d_sincos_pos_embed(height, width, dim, device=None, dtype=torch.float32):
    """Fixed 2D sinusoidal positional embedding of shape (1, height * width, dim).

    First dim//2 channels encode y (row) position; second dim//2 encode x (col) position.
    """
    if dim % 4 != 0:
        raise ValueError(f"dim must be divisible by 4 for 2D sin/cos pos embed (got {dim})")
    quarter = dim // 4
    omega = torch.exp(
        -math.log(10_000.0) * torch.arange(quarter, device=device, dtype=torch.float32) / quarter
    )  # (quarter,)

    grid_y = torch.arange(height, device=device, dtype=torch.float32)
    grid_x = torch.arange(width, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")  # (H, W)

    angles_y = yy.reshape(-1, 1) * omega.unsqueeze(0)       # (H*W, quarter)
    angles_x = xx.reshape(-1, 1) * omega.unsqueeze(0)       # (H*W, quarter)

    pos = torch.cat([
        torch.sin(angles_y), torch.cos(angles_y),
        torch.sin(angles_x), torch.cos(angles_x),
    ], dim=1)  # (H*W, dim)
    return pos.unsqueeze(0).to(dtype=dtype)


class AdaGNResidualBlock(nn.Module):
    """Residual block with scale-and-shift (AdaGN) conditioning after norm2."""

    def __init__(self, in_channels, out_channels, cond_dim=512):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # Predicts per-channel (scale, shift) from cond_emb = t_emb + pooled_text_emb
        self.cond_proj = nn.Linear(cond_dim, out_channels * 2)

        self.norm2 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # Zero-init conv2 so the block starts out returning only its skip connection
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x, cond_emb):
        """x: (B, in_channels, H, W), cond_emb: (B, cond_dim) -> (B, out_channels, H, W)."""
        h = self.conv1(F.silu(self.norm1(x)))

        scale, shift = self.cond_proj(F.silu(cond_emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]

        h = self.conv2(F.silu(h))
        return self.skip(x) + h


class PosSpatialTransformer(nn.Module):
    """SpatialTransformer with explicit 2D sinusoidal positional embeddings."""

    def __init__(self, channels, context_dim=512, head_dim=32):
        super().__init__()
        self.channels = channels
        self.norm_in = nn.GroupNorm(32, channels)
        self.proj_in = nn.Conv2d(channels, channels, kernel_size=1)

        self.norm1 = nn.LayerNorm(channels)
        self.self_attention = Attention(channels, head_dim=head_dim)

        self.norm2 = nn.LayerNorm(channels)
        self.cross_attention = Attention(channels, context_dim=context_dim, head_dim=head_dim)

        self.norm3 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

        self._pos_cache = {}

    def _get_pos(self, height, width, device, dtype):
        key = (height, width, device, dtype)
        pos = self._pos_cache.get(key)
        if pos is None:
            pos = build_2d_sincos_pos_embed(height, width, self.channels, device=device, dtype=dtype)
            self._pos_cache[key] = pos
        return pos

    def forward(self, x, context, context_mask=None):
        """x: (B, C, H, W), context: (B, 20, context_dim), context_mask: (B, 20) bool."""
        height, width = x.shape[2:]

        h = self.proj_in(self.norm_in(x))
        tokens = rearrange(h, "b c h w -> b (h w) c")
        tokens = tokens + self._get_pos(height, width, tokens.device, tokens.dtype)

        tokens = tokens + self.self_attention(self.norm1(tokens))
        tokens = tokens + self.cross_attention(self.norm2(tokens), context, context_mask)
        tokens = tokens + self.mlp(self.norm3(tokens))

        h = rearrange(tokens, "b (h w) c -> b c h w", h=height, w=width)
        return x + self.proj_out(h)

"""Experiment 3.3: ScaledConditionedUnet — deeper & wider U-Net (~40M params).

Benchmarked on MPS bf16 against DiT (64 tokens) and several U-Net widths:
  - DiT (384d x 10, 33.5M):         ~738 s/ep (~6.1h / 30ep) — 20 full-res 64x64 attn layers
  - Unet (160, 320) x2 (31.2M):     ~354 s/ep (~2.9h / 30ep)
  - Unet (128, 384) x2 (40.0M):     ~354 s/ep (~2.9h / 30ep)  <-- best capacity/speed sweet spot!

Keeping 8x8 at 128ch stays fast while expanding 4x4 to 384ch with 2 AdaGNResidualBlocks
and 2 PosSpatialTransformers per level (plus 1/sqrt(2) skip scaling for variance stability)
nearly triples capacity vs. Exp 3.2 (13.8M -> 40.0M, close to the 50M reference model)
at the exact same speed as a 31M (160, 320) U-Net.
"""
import math

import torch
import torch.nn as nn
from einops import pack

from improvement.exp31.precompute_clip import CLIP_DIM
from improvement.exp32.blocks import AdaGNResidualBlock, PosSpatialTransformer
from unet.timestep_embedder import SinusoidalEmbedding

INV_SQRT2 = 1.0 / math.sqrt(2.0)


class ScaledConditionedUnet(nn.Module):
    def __init__(self, c1=128, c2=384, res_per_level=2,
                 context_dim=CLIP_DIM, pooled_dim=CLIP_DIM, cond_dim=512,
                 skip_scale=INV_SQRT2):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.res_per_level = res_per_level
        self.context_dim = context_dim
        self.pooled_dim = pooled_dim
        self.cond_dim = cond_dim
        self.skip_scale = skip_scale

        self.time_embed = SinusoidalEmbedding(embed_dim=cond_dim)
        self.pooled_text_proj = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        nn.init.zeros_(self.pooled_text_proj[3].weight)
        nn.init.zeros_(self.pooled_text_proj[3].bias)

        self.conv1 = nn.Conv2d(4, c1, kernel_size=3, stride=1, padding=1)

        ### Down-Block 1 (8x8) ###
        self.down1_res = nn.ModuleList([
            AdaGNResidualBlock(c1, c1, cond_dim=cond_dim) for _ in range(res_per_level)
        ])
        self.down1_attn = PosSpatialTransformer(c1, context_dim=context_dim)

        ### Downsample (8x8 -> 4x4) ###
        self.downsample1 = nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1)

        ### Down-Block 2 (4x4) ###
        self.down2_res = nn.ModuleList([
            AdaGNResidualBlock(c1 if i == 0 else c2, c2, cond_dim=cond_dim)
            for i in range(res_per_level)
        ])
        self.down2_attn = nn.ModuleList([
            PosSpatialTransformer(c2, context_dim=context_dim) for _ in range(res_per_level)
        ])

        ### Middle-Block (4x4) ###
        self.middle_res1 = AdaGNResidualBlock(c2, c2, cond_dim=cond_dim)
        self.middle_attn = PosSpatialTransformer(c2, context_dim=context_dim)
        self.middle_res2 = AdaGNResidualBlock(c2, c2, cond_dim=cond_dim)

        ### Up-Block 2 (4x4) — per-block skip connections ###
        self.up2_res = nn.ModuleList([
            AdaGNResidualBlock(c2 * 2, c2, cond_dim=cond_dim) for _ in range(res_per_level)
        ])
        self.up2_attn = nn.ModuleList([
            PosSpatialTransformer(c2, context_dim=context_dim) for _ in range(res_per_level)
        ])

        ### Upsample (4x4 -> 8x8) ###
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.upsample_conv = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)

        ### Up-Block 1 (8x8) — per-block skip connections ###
        self.up1_res = nn.ModuleList([
            AdaGNResidualBlock((c2 if i == 0 else c1) + c1, c1, cond_dim=cond_dim)
            for i in range(res_per_level)
        ])
        self.up1_attn = PosSpatialTransformer(c1, context_dim=context_dim)

        ### Output ###
        self.output = nn.Sequential(
            nn.GroupNorm(32, c1),
            nn.SiLU(),
            nn.Conv2d(c1, 4, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.output[2].weight)
        nn.init.zeros_(self.output[2].bias)

    def forward(self, latent_tensor, t, text_tensor, text_mask=None, pooled_text=None):
        cond_emb = self.time_embed(t)
        if pooled_text is not None:
            cond_emb = cond_emb + self.pooled_text_proj(pooled_text)

        h = self.conv1(latent_tensor)

        # Down 1 (8x8)
        skips1 = []
        for res in self.down1_res:
            h = res(h, cond_emb)
            skips1.append(h)
        h = self.down1_attn(h, text_tensor, text_mask)
        skips1[-1] = h

        # Downsample -> Down 2 (4x4)
        h = self.downsample1(h)
        skips2 = []
        for res, attn in zip(self.down2_res, self.down2_attn):
            h = attn(res(h, cond_emb), text_tensor, text_mask)
            skips2.append(h)

        # Middle (4x4)
        h = self.middle_res1(h, cond_emb)
        h = self.middle_attn(h, text_tensor, text_mask)
        h = self.middle_res2(h, cond_emb)

        # Up 2 (4x4)
        for res, attn in zip(self.up2_res, self.up2_attn):
            h, _ = pack([h, skips2.pop() * self.skip_scale], "b * h w")
            h = attn(res(h, cond_emb), text_tensor, text_mask)

        # Upsample -> Up 1 (8x8)
        h = self.upsample_conv(self.upsample1(h))
        for res in self.up1_res:
            h, _ = pack([h, skips1.pop() * self.skip_scale], "b * h w")
            h = res(h, cond_emb)
        h = self.up1_attn(h, text_tensor, text_mask)

        return self.output(h)


def load_exp33_unet(path, device="cpu", use_ema=True):
    """Load a ScaledConditionedUnet checkpoint (EMA weights by default)."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = checkpoint.get("config", {})
    model = ScaledConditionedUnet(
        c1=int(cfg.get("c1", 128)),
        c2=int(cfg.get("c2", 384)),
        res_per_level=int(cfg.get("res_per_level", 2)),
        context_dim=int(cfg.get("context_dim", CLIP_DIM)),
        pooled_dim=int(cfg.get("pooled_dim", CLIP_DIM)),
    ).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["ema"]["model"] if use_ema else checkpoint["model"])
    return model, checkpoint

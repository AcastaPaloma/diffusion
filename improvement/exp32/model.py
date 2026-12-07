"""Experiment 3.2: ConditionedUnet (2D pos embed + AdaGN + pooled CLIP text in cond_emb).

Same macro topology and channel counts (128 -> 256 -> 256 -> 128) as Exp 3.1's
CLIPDenoisingUnet, with three upgrades:
  1. AdaGNResidualBlock (scale-and-shift after GroupNorm) in all 6 residual blocks
  2. PosSpatialTransformer (2D sinusoidal positional embeddings) in all 5 attention blocks
  3. Pooled CLIP text vector (512d) projected via a 2-layer MLP and added to t_emb, so
     every convolutional residual block also knows the global concept/color/style.
"""
import numpy as np
import torch
import torch.nn as nn
from einops import pack

from improvement.exp12.cfg_samplers import apply_cfg
from improvement.exp31.clip_cache import CLIPTextCache
from improvement.exp31.precompute_clip import CLIP_DIM, MASK_PATH, POOLED_PATH, TOKENS_PATH
from improvement.exp32.blocks import AdaGNResidualBlock, PosSpatialTransformer
from unet.flow_matching import T_MAX
from unet.timestep_embedder import SinusoidalEmbedding


class ConditionedUnet(nn.Module):
    def __init__(self, context_dim=CLIP_DIM, pooled_dim=CLIP_DIM, cond_dim=512):
        super().__init__()
        self.context_dim = context_dim
        self.pooled_dim = pooled_dim
        self.cond_dim = cond_dim

        self.time_embed = SinusoidalEmbedding(embed_dim=cond_dim)  # (B,) -> (B, 512)
        self.pooled_text_proj = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        # Zero-init exit so step 0 starts purely with t_emb and smoothly brings in pooled text
        nn.init.zeros_(self.pooled_text_proj[3].weight)
        nn.init.zeros_(self.pooled_text_proj[3].bias)

        self.conv1 = nn.Conv2d(in_channels=4, out_channels=128, kernel_size=3, stride=1, padding=1)

        ### Down-Block 1 (8x8) ###
        self.down1_res = AdaGNResidualBlock(128, 128, cond_dim=cond_dim)
        self.down1_attn = PosSpatialTransformer(128, context_dim=context_dim)

        ### Downsample (8x8 -> 4x4) ###
        self.downsample1 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2, padding=1)

        ### Down-Block 2 (4x4) ###
        self.down2_res = AdaGNResidualBlock(128, 256, cond_dim=cond_dim)
        self.down2_attn = PosSpatialTransformer(256, context_dim=context_dim)

        ### Middle-Block (4x4) ###
        self.middle_res1 = AdaGNResidualBlock(256, 256, cond_dim=cond_dim)
        self.middle_attn = PosSpatialTransformer(256, context_dim=context_dim)
        self.middle_res2 = AdaGNResidualBlock(256, 256, cond_dim=cond_dim)

        ### Up-Block 2 (4x4) ###
        self.up2_res = AdaGNResidualBlock(512, 256, cond_dim=cond_dim)
        self.up2_attn = PosSpatialTransformer(256, context_dim=context_dim)

        ### Upsample (4x4 -> 8x8) ###
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.upsample_conv = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)

        ### Up-Block 1 (8x8) ###
        self.up1_res = AdaGNResidualBlock(384, 128, cond_dim=cond_dim)
        self.up1_attn = PosSpatialTransformer(128, context_dim=context_dim)

        ### Output ###
        self.output = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=4, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.output[2].weight)
        nn.init.zeros_(self.output[2].bias)

    def forward(self, latent_tensor, t, text_tensor, text_mask=None, pooled_text=None):
        """latent_tensor: (B, 4, 8, 8), t: (B,) in [0, 1000],
        text_tensor: (B, 20, 512), text_mask: (B, 20) bool, pooled_text: (B, 512).
        """
        cond_emb = self.time_embed(t)
        if pooled_text is not None:
            cond_emb = cond_emb + self.pooled_text_proj(pooled_text)

        x_0 = self.conv1(latent_tensor)

        x_1 = self.down1_res(x_0, cond_emb)
        skip1 = self.down1_attn(x_1, text_tensor, text_mask)

        ds_1 = self.downsample1(skip1)

        x_2 = self.down2_res(ds_1, cond_emb)
        skip2 = self.down2_attn(x_2, text_tensor, text_mask)

        x_3 = self.middle_res1(skip2, cond_emb)
        x_3 = self.middle_attn(x_3, text_tensor, text_mask)
        x_3 = self.middle_res2(x_3, cond_emb)

        x_4, _ = pack([x_3, skip2], "b * h w")
        x_4 = self.up2_res(x_4, cond_emb)
        x_4 = self.up2_attn(x_4, text_tensor, text_mask)

        us_1 = self.upsample1(x_4)
        x_5 = self.upsample_conv(us_1)

        x_6, _ = pack([x_5, skip1], "b * h w")
        x_6 = self.up1_res(x_6, cond_emb)
        x_6 = self.up1_attn(x_6, text_tensor, text_mask)

        return self.output(x_6)


class CLIPPooledTextCache(CLIPTextCache):
    """CLIPTextCache that also serves cached CLIP pooled vectors (B, 512)."""

    def __init__(self, device="cpu", tokens_path=TOKENS_PATH, mask_path=MASK_PATH,
                 pooled_path=POOLED_PATH):
        super().__init__(device=device, tokens_path=tokens_path, mask_path=mask_path,
                         pooled_path=pooled_path, load_pooled=True)
        if self.pooled is None:
            raise FileNotFoundError(
                f"{pooled_path} is missing; run: python -m improvement.exp31.precompute_clip"
            )

    def get_with_pooled(self, text_ids):
        """Caption ids (B,) -> tokens (B, 20, 512), mask (B, 20), pooled (B, 512) on device."""
        idx = torch.as_tensor(np.asarray(text_ids, dtype=np.int64))
        return (
            self.tokens[idx].to(self.device, dtype=torch.float32),
            self.mask[idx].to(self.device),
            self.pooled[idx].to(self.device, dtype=torch.float32),
        )


def load_exp32_unet(path, device="cpu", use_ema=True):
    """Load a ConditionedUnet checkpoint (EMA weights by default)."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = checkpoint.get("config", {})
    model = ConditionedUnet(
        context_dim=int(cfg.get("context_dim", CLIP_DIM)),
        pooled_dim=int(cfg.get("pooled_dim", CLIP_DIM)),
    ).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["ema"]["model"] if use_ema else checkpoint["model"])
    return model, checkpoint


@torch.no_grad()
def sample_exp32_midpoint(model, x0, context, mask, pooled,
                          empty_context, empty_mask, empty_pooled,
                          nfe=40, guidance=3.0, interval=(0.0, 1.0),
                          rescale_phi=0.0, batch_size=64):
    """2nd-order Midpoint ODE sampler with Guidance Interval + CFG Rescaling + pooled text."""
    if nfe % 2 != 0:
        raise ValueError(f"Midpoint uses 2 NFEs/step, so nfe must be even (got {nfe})")
    steps = nfe // 2
    device = context.device
    times = torch.linspace(0.0, 1.0, steps + 1)
    s_low, s_high = interval
    chunks = []

    def velocity_at(x, s_val, ctx, msk, pld, both_ctx, both_msk, both_pld):
        batch = x.shape[0]
        use_cfg = (guidance != 1.0) and (s_low <= s_val <= s_high)
        if not use_cfg:
            t = torch.full((batch,), float(s_val) * T_MAX, device=x.device)
            return model(x, t, ctx, msk, pld)
        t = torch.full((2 * batch,), float(s_val) * T_MAX, device=x.device)
        v_cap, v_emp = model(torch.cat([x, x]), t, both_ctx, both_msk, both_pld).chunk(2)
        return apply_cfg(v_cap, v_emp, guidance=guidance, rescale_phi=rescale_phi)

    for start in range(0, len(x0), batch_size):
        end = min(start + batch_size, len(x0))
        x = x0[start:end].to(device).clone()
        ctx = context[start:end]
        msk = mask[start:end]
        pld = pooled[start:end]
        batch = x.shape[0]

        both_ctx = torch.cat([ctx, empty_context.expand(batch, -1, -1)])
        both_msk = torch.cat([msk, empty_mask.expand(batch, -1)])
        both_pld = torch.cat([pld, empty_pooled.expand(batch, -1)])

        for s_t, s_next_t in zip(times[:-1], times[1:]):
            s = float(s_t)
            dt = float(s_next_t) - s
            v1 = velocity_at(x, s, ctx, msk, pld, both_ctx, both_msk, both_pld)
            x_mid = x + 0.5 * dt * v1
            v_mid = velocity_at(x_mid, s + 0.5 * dt, ctx, msk, pld, both_ctx, both_msk, both_pld)
            x = x + dt * v_mid

        chunks.append(x.cpu())

    return torch.cat(chunks).numpy().astype(np.float32)

"""Experiment 3.1: DenoisingUnet parameterized by context_dim (default 512 for CLIP).

Identical in every layer, channel count, and skip connection to unet/unet.py; the ONLY
difference is passing context_dim into each of the 5 SpatialTransformer blocks so
cross-attention's to_k / to_v accept 512-d CLIP token vectors instead of 384-d MiniLM
vectors (~1% more parameters: 12.46M vs 12.33M).
"""
import torch
import torch.nn as nn
from einops import pack

from unet.timestep_embedder import SinusoidalEmbedding
from unet.utilities import ResidualBlock, SpatialTransformer


class CLIPDenoisingUnet(nn.Module):
    def __init__(self, context_dim=512):
        super().__init__()
        self.context_dim = context_dim
        self.time_embed = SinusoidalEmbedding()  # (B,) -> (B, 512)

        self.conv1 = nn.Conv2d(in_channels=4, out_channels=128, kernel_size=3, stride=1, padding=1)

        ### Down-Block 1 ###
        self.down1_res = ResidualBlock(128, 128)
        self.down1_attn = SpatialTransformer(128, context_dim=context_dim)

        ### Downsample ###
        self.downsample1 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2, padding=1)

        ### Down-Block 2 ###
        self.down2_res = ResidualBlock(128, 256)
        self.down2_attn = SpatialTransformer(256, context_dim=context_dim)

        ### Middle-Block ###
        self.middle_res1 = ResidualBlock(256, 256)
        self.middle_attn = SpatialTransformer(256, context_dim=context_dim)
        self.middle_res2 = ResidualBlock(256, 256)

        ### Up-Block 2 ###
        self.up2_res = ResidualBlock(512, 256)
        self.up2_attn = SpatialTransformer(256, context_dim=context_dim)

        ### Upsample ###
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.upsample_conv = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)

        ### Up-Block 1 ###
        self.up1_res = ResidualBlock(384, 128)
        self.up1_attn = SpatialTransformer(128, context_dim=context_dim)

        ### Output ###
        self.output = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=4, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.output[2].weight)
        nn.init.zeros_(self.output[2].bias)

    def forward(self, latent_tensor, t, text_tensor, text_mask=None):
        """latent_tensor: (B, 4, 8, 8), t: (B,) in [0, 1000], text_tensor: (B, 20, context_dim)."""
        t_emb = self.time_embed(t)

        x_0 = self.conv1(latent_tensor)

        x_1 = self.down1_res(x_0, t_emb)
        skip1 = self.down1_attn(x_1, text_tensor, text_mask)

        ds_1 = self.downsample1(skip1)

        x_2 = self.down2_res(ds_1, t_emb)
        skip2 = self.down2_attn(x_2, text_tensor, text_mask)

        x_3 = self.middle_res1(skip2, t_emb)
        x_3 = self.middle_attn(x_3, text_tensor, text_mask)
        x_3 = self.middle_res2(x_3, t_emb)

        x_4, _ = pack([x_3, skip2], "b * h w")
        x_4 = self.up2_res(x_4, t_emb)
        x_4 = self.up2_attn(x_4, text_tensor, text_mask)

        us_1 = self.upsample1(x_4)
        x_5 = self.upsample_conv(us_1)

        x_6, _ = pack([x_5, skip1], "b * h w")
        x_6 = self.up1_res(x_6, t_emb)
        x_6 = self.up1_attn(x_6, text_tensor, text_mask)

        return self.output(x_6)


def load_clip_unet(path, device="cpu", use_ema=True):
    """Load a CLIPDenoisingUnet checkpoint (EMA weights by default)."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    context_dim = int(checkpoint.get("config", {}).get("context_dim", 512))
    model = CLIPDenoisingUnet(context_dim=context_dim).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["ema"]["model"] if use_ema else checkpoint["model"])
    return model, checkpoint

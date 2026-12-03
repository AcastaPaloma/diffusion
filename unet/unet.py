import sys
from pathlib import Path

import torch
import torch.nn as nn

from einops import pack

# When run by path, Python searches unet/ first, where unet.py hides the unet/ folder
# and vae/ can't be found. Search the project root instead.
if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from unet.timestep_embedder import SinusoidalEmbedding
from unet.utilities import ResidualBlock, SpatialTransformer


class DenoisingUnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_embed = SinusoidalEmbedding()  # (B,) -> (B, 512)

        self.conv1 = nn.Conv2d(in_channels=4, out_channels=128, kernel_size=3, stride=1, padding=1)

        ### Down-Block 1 ###
        self.down1_res = ResidualBlock(128, 128)
        self.down1_attn = SpatialTransformer(128)

        ### Downsample ###
        self.downsample1 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2, padding=1)

        ### Down-Block 2 ###
        self.down2_res = ResidualBlock(128, 256)
        self.down2_attn = SpatialTransformer(256)

        ### Middle-Block ###
        self.middle_res1 = ResidualBlock(256, 256)
        self.middle_attn = SpatialTransformer(256)
        self.middle_res2 = ResidualBlock(256, 256)

        ### Up-Block 2 ###
        self.up2_res = ResidualBlock(512, 256)
        self.up2_attn = SpatialTransformer(256)

        ### Upsample ###
        self.upsample1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.upsample_conv = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)

        ### Up-Block 1 ###
        self.up1_res = ResidualBlock(384, 128)
        self.up1_attn = SpatialTransformer(128)

        ### Output ###
        self.output = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=4, kernel_size=3, padding=1)
        )
        # Zero initialization: the model starts out predicting zero
        nn.init.zeros_(self.output[2].weight)
        nn.init.zeros_(self.output[2].bias)

    def forward(self, latent_tensor, t, text_tensor, text_mask=None):
        """latent_tensor: (B, 4, 8, 8), t: (B,) in [0, 1000], text_tensor: (B, 20, 384),
        text_mask: (B, 20) bool, True for real tokens -> (B, 4, 8, 8)."""
        t_emb = self.time_embed(t)                                  # (B, 512)

        x_0 = self.conv1(latent_tensor)

        ### Down-Block 1 ###
        x_1 = self.down1_res(x_0, t_emb)
        skip1 = self.down1_attn(x_1, text_tensor, text_mask)

        ### Downsample ###
        ds_1 = self.downsample1(skip1)

        ### Down-Block 2 ###
        x_2 = self.down2_res(ds_1, t_emb)
        skip2 = self.down2_attn(x_2, text_tensor, text_mask)

        ### Middle-Block ###
        x_3 = self.middle_res1(skip2, t_emb)
        x_3 = self.middle_attn(x_3, text_tensor, text_mask)
        x_3 = self.middle_res2(x_3, t_emb)

        ### Up-Block 2 ###
        x_4, _ = pack([x_3, skip2], 'b * h w')
        x_4 = self.up2_res(x_4, t_emb)
        x_4 = self.up2_attn(x_4, text_tensor, text_mask)

        ### Upsample (interpolate) ###
        us_1 = self.upsample1(x_4)
        x_5 = self.upsample_conv(us_1)

        ### Up-Block 1 ###
        x_6, _ = pack([x_5, skip1], 'b * h w')
        x_6 = self.up1_res(x_6, t_emb)
        x_6 = self.up1_attn(x_6, text_tensor, text_mask)

        output = self.output(x_6)
        return output


if __name__ == "__main__":
    from vae.loader import PixelDataLoader
    from vae.frozen import load_frozen_encoder, encode

    device = "mps"
    encoder = load_frozen_encoder(device)
    loader = PixelDataLoader(split="train", device=device)

    # for images in loader.iter_batches(batch_size=256):
    #     latents = encode(encoder, images)  # (B, 4, 8, 8)
    #     break

    test_image_latent = torch.randn(2, 4, 8, 8)
    test_t = torch.rand(2) * 1000
    test_text_latent = torch.randn(2, 20, 384)
    test_text_mask = torch.ones(2, 20, dtype=torch.bool)

    DU = DenoisingUnet()
    with torch.no_grad():
        res = DU(test_image_latent, test_t, test_text_latent, test_text_mask)
    assert res.shape == test_image_latent.shape, res.shape
    print(res.shape)

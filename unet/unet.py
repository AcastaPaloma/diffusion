import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import pack

# When run by path, Python searches unet/ first, where unet.py hides the unet/ folder
# and vae/ can't be found. Search the project root instead.
if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from unet.timestep_embedder import SinusoidalEmbedding
from unet.text_conditioner import TextConditioner
from vae.loader import PixelDataLoader
from vae.frozen import load_frozen_encoder, encode
from unet.utilities import ResidualBlock, SpatialTransformer

device = "mps"
encoder = load_frozen_encoder(device)
loader = PixelDataLoader(split="train", device=device)

# for images in loader.iter_batches(batch_size=256):
#     latents = encode(encoder, images)  # (B, 4, 8, 8)
#     break

class DenoisingUnet(nn.Module):
    def __init__(self):
        super().__init__()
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
        self.conv2 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)

        ### Up-Block 1 ###
        self.up1_res = ResidualBlock(384, 128)
        self.up1_attn = SpatialTransformer(128)

        ### Output ###
        self.output = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=4, kernel_size=3, padding=1)
        )

    def forward(self, latent_tensor, time_tensor, text_tensor):
        # image
        # time embedding
        # text embedding

        x_0 = self.conv1(latent_tensor)

        ### Down-Block 1 ###
        x_1 = self.down1_res(x_0, time_tensor)
        skip1 = self.down1_attn(x_1, text_tensor)

        ### Downsample ###
        ds_1 = self.downsample1(skip1)

        ### Down-Block 2 ###
        x_2 = self.down2_res(ds_1, time_tensor)
        skip2 = self.down2_attn(x_2, text_tensor)

        ### Middle-Block ###
        x_3 = self.middle_res1(skip2, time_tensor)
        x_3 = self.middle_attn(x_3, text_tensor)
        x_3 = self.middle_res2(x_3, time_tensor)

        ### Up-Block 2 ###
        x_4, _ = pack([x_3, skip2], 'b * h w')
        x_4 = self.up2_res(x_4, time_tensor)
        x_4 = self.up2_attn(x_4, text_tensor)

        ### Upsample (interpolate) ###
        us_1 = self.upsample1(x_4)
        x_5 = self.conv2(us_1)

        ### Up-Block 1 ###
        x_6, _ = pack([x_5, skip1], 'b * h w')
        x_6 = self.up1_res(x_6, time_tensor)
        x_6 = self.up1_attn(x_6, text_tensor)

        output = self.output(x_6)
        return output

test_image_latent = torch.zeros((2, 4, 8, 8))
test_time_embedding = torch.zeros(2, 512)
test_text_latent = torch.zeros(2, 77, 512)

DU = DenoisingUnet()
res = DU.forward(test_image_latent, test_time_embedding, test_text_latent)
print(res.shape)

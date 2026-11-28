import sys
from pathlib import Path

import torch
import torch.nn as nn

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

    def forward(self, latent_tensor, time_tensor, text_tensor):
        # image
        # time embedding
        # text embedding

        x_0 = self.conv1(latent_tensor)

        ### Down-Block 1 ###
        x_1 = self.down1_res(x_0, time_tensor)
        skip1 = self.down1_attn(x_1, text_tensor)

        return skip1

test_image_latent = torch.zeros((2, 4, 8, 8))
test_time_embedding = torch.zeros(2, 512)
test_text_latent = torch.zeros(2, 77, 512)

DU = DenoisingUnet()
res = DU.forward(test_image_latent, test_time_embedding, test_text_latent)
print(res.shape)

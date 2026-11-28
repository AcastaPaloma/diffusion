import sys
from pathlib import Path
from einops import rearrange 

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
        self.block1_p1 = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        )

        # Helper for time embedding
        self.corr_time_embedding = nn.Sequential(
            nn.SiLU(),
            nn.Linear(512, 128),
        )

        self.block1_p2 = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
        )
        # Zero initialization? 
        nn.init.zeros_(self.block1_p2[2].weight)
        nn.init.zeros_(self.block1_p2[2].bias)

        ### ### ### ###

        ### Spatial Transformer ###
        self.prep_trans = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=1, stride=1),
        )
        
    def forward(self, latent_tensor, time_tensor, text_tensor):
        # image
        # time embedding
        # text embedding

        x_0 = self.conv1(latent_tensor)
        x_1 = self.block1_p1(x_0)

        match_time_emb = self.corr_time_embedding(time_tensor)
        x_2 = x_1 + match_time_emb[:, :, None, None]

        x_3 = x_0 + self.block1_p2(x_2)

        ### Spatial Transformer ###
        # Prep
        x_in = x_3
        x_in = self.prep_trans(x_in)
        x_in = rearrange(x_in, "b c h w -> b (h w) c")

        return x_in

test_image_latent = torch.zeros((2, 4, 8, 8))
test_time_embedding = torch.zeros(2, 512)
test_text_latent = torch.zeros(2, 77, 512)

DU = DenoisingUnet()
res = DU.forward(test_image_latent, test_time_embedding, test_text_latent)
print(res.shape)

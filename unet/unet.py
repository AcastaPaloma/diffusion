import torch
import torch.nn as nn

from timestep_embedder import SinusoidalEmbedding
from text_conditioner import TextConditioner
from ../

class DenoisingUnet(nn.Module):
    def __init__(self):
        self.conv1 = nn.Conv2d(in_channels=4, out_channels=128, kernel_size=3, stride=1, padding=1)

        # Down-Block 1


    def forward(self, latent_tensor, time_tensor, text_tensor):
        # image
        # time embedding
        # text embedding

        x_0 = self.conv1(self.latent_tensor)
        return x_0


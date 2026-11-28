import math

import torch
from torch import nn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim=128, embed_dim=512, max_period=10_000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("dim must be even")
        self.half = dim // 2  # each frequency gives one cos and one sin
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, t):
        """t: shape (B,), values in [0, 1000] inclusive -> (B, embed_dim)."""
        # Step 1: frequencies
        i = torch.arange(self.half, dtype=torch.float32, device=t.device)  # (half,)  0, 1, 2, ...
        fraction = i / self.half                           # (half,)  from 0 up to almost 1
        log_freqs = -math.log(self.max_period) * fraction  # (half,)  from 0 down to almost -9.21
        freqs = torch.exp(log_freqs)                       # (half,)  from 1 down to almost 0.0001

        # Step 2: convert time to float (integer timesteps also work)
        s = t.float()                                      # (B,)     from 0 to 1000

        # Step 3: every time multiplied by every frequency
        s_column = s.unsqueeze(1)                          # (B, 1)
        freqs_row = freqs.unsqueeze(0)                     # (1, half)
        angles = s_column * freqs_row                      # (B, half)

        # Step 4: points on circles
        cosines = torch.cos(angles)                        # (B, half)
        sines = torch.sin(angles)                          # (B, half)
        pos_embeds_raw = torch.cat([cosines, sines], dim=1)          # (B, dim)

        # Step 5: let the model learn how to use these features
        pos_embeds = self.mlp(pos_embeds_raw)                        # (B, embed_dim)
        return pos_embeds

if __name__ == "__main__":
    SE = SinusoidalEmbedding()
    t = torch.Tensor([900])
    print(SE.forward(t).shape)  # torch.Size([1, 512])

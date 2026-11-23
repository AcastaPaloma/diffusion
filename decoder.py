import torch
import torch.nn as nn
from einops import rearrange, parse_shape

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial_conv = nn.Conv2d(in_channels=4, out_channels=256, kernel_size=3, stride=1, padding=1)

        ### MIDDLE BLOCK ###
        self.blockm_r1 = nn.Sequential(
            nn.GroupNorm(32, 256),
            nn.SiLU(),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),
        )

        self.norm_attn = nn.GroupNorm(32, 256)
        self.attention_s = nn.MultiheadAttention(embed_dim=256, num_heads=8, batch_first=True)
        
        self.blockm_r2 = nn.Sequential(
            nn.GroupNorm(32, 256),
            nn.SiLU(),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),
        )
        ### ### ### ###

        self.upsample1 = nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=3, stride=2, padding=1, output_padding=1)

        ### BLOCK 1 ###
        self.block1_r1 = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
        )

        self.block1_r2 = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
        )
        ### ### ### ###

        self.upsample2 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=3, stride=2, padding=1, output_padding=1)

        ### BLOCK 2 ###
        self.block2_r1 = nn.Sequential(
            nn.GroupNorm(32, 64),
            nn.SiLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
        )

        self.block2_r2 = nn.Sequential(
            nn.GroupNorm(32, 64),
            nn.SiLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
        )
        ### ### ### ###

        ### FINAL BLOCK ###
        self.output_layer = nn.Sequential(
            nn.GroupNorm(32, 64),
            nn.SiLU(),
            nn.Conv2d(in_channels=64, out_channels=3, kernel_size=3, stride=1, padding=1)
        )

        ### ### ### ###

    def forward(self, z):
        ## z: [B, 4, 8, 8]
        x = self.initial_conv(z)
        x_1 = self.blockm_r1(x) + x
        x_2 = self.blockm_r2(x_1) + x_1

        tokens = rearrange(self.norm_attn(x_2), "b c h w -> b (h w) c")
        attn_out, _ = self.attention_s(tokens, tokens, tokens, need_weights=False)
        x_3 = x_2 + rearrange(attn_out, "b (h w) c -> b c h w", **parse_shape(x_2, "_ _ h w"))

        x_4 = self.upsample1(x_3)

        x_5 = self.block1_r1(x_4) + x_4
        x_6 = self.block1_r2(x_5) + x_5

        x_7 = self.upsample2(x_6)

        x_8 = self.block2_r1(x_7) + x_7
        x_9 = self.block2_r2(x_8) + x_8

        x_10 = self.output_layer(x_9)
        return x_10
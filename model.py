import torch 
import torch.nn as nn
from einops import rearrange, parse_shape
from loader import PixelDataLoader

PDL = PixelDataLoader()
image_tensor = torch.Tensor(PDL.load_tensor(89)).unsqueeze(0)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.initial_conv = nn.Conv2d(in_channels=4, out_channels=64, kernel_size=3, stride=1, padding=1)
        
        ### BLOCK 1 ###
        self.block1_r1 = nn.Sequential(
            nn.GroupNorm(32, 64),
            nn.SiLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
        )
        self.block1_r2 = nn.Sequential(
            nn.GroupNorm(32, 64),
            nn.SiLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
        )

        self.downsample1 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1)

        ### BLOCK 2 ###
        self.block2_r1 = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
        )
        self.block2_r2 = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
        )

        self.downsample2 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1)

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

        ### LATENT PROJECTION ###
        self.latent_proj = nn.Sequential(
            nn.GroupNorm(32, 256),
            nn.SiLU(),
            nn.Conv2d(in_channels=256, out_channels=8, kernel_size=3, stride=1, padding=1),
        )


    def forward(self, raw_image):
        x = self.initial_conv(raw_image)

        x_0 = self.block1_r1(x) + x 
        x_1 = self.block1_r2(x_0) + x_0

        x_d1 = self.downsample1(x_1)

        x_2 = self.block2_r1(x_d1) + x_d1
        x_3 = self.block2_r2(x_2) + x_2      

        x_4 = self.downsample2(x_3)

        x_5 = self.blockm_r1(x_4) + x_4

        tokens = rearrange(self.norm_attn(x_5), "b c h w -> b (h w) c")
        attn_out, _ = self.attention_s(tokens, tokens, tokens, need_weights=False)
        x_6 = x_5 + rearrange(attn_out, "b (h w) c -> b c h w", **parse_shape(x_5, "_ _ h w"))

        x_7 = self.blockm_r2(x_6) + x_6 

        x_8 = self.latent_proj(x_7)

        # Reparameterization 
        mean, logvar = rearrange(x_8, 'b (two c) h w -> two b c h w', two=2)
        logvar = torch.clamp(logvar, -30.0, 20.0)
        std = torch.exp(0.5 * logvar)

        z = torch.normal(mean, std)

        return z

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
            nn.Conv2d(in_channels=64, out_channels=4, kernel_size=3, stride=1, padding=1)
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

Enc = Encoder()
Dec = Decoder()

# print("IMAGE SHAPE: ", image_tensor.shape)

# z = Enc(image_tensor)
# recon = Dec(z)

# print("RECONSTRUCTION SHAPE: ", recon.shape)

print(len(PDL))

import torch 
import torch.nn as nn

from loader import PixelDataLoader

PDL = PixelDataLoader()

## Displays one image 
# PDL.display_raw(89)
image_tensor = torch.Tensor(PDL.load_tensor(89)).unsqueeze(0)
print("IMAGE SHAPE: ", image_tensor.shape)

### Image shape: (C, H, W)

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
        ### ### ### ###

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
        
    def forward(self, raw_image):
        x = self.initial_conv(raw_image)

        x_0 = self.block1_r1(x) + x 
        x_1 = self.block1_r2(x_0) + x_0

        x_d1 = self.downsample1(x_1)

        x_2 = self.block2_r1(x_d1) + x_d1
        x_3 = self.block2_r2(x_2) + x_2      

        x_4 = self.downsample2(x_3)

        return x_4

Enc = Encoder()
res = Enc.forward(image_tensor)
print(res.shape)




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
        
        # NOTE: Residual is added in the forward pass
        self.block1 = nn.Sequential(
            nn.GroupNorm(32, 64),
            nn.SiLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(32, 64),
            nn.SiLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
        )

        self.downsample1 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1)

    def forward(self, raw_image):
        x = self.initial_conv(raw_image)

        x_p = self.block1(x)
        x_p += x

        x_pp = self.downsample1(x_p)

        return x_pp

Enc = Encoder()
res = Enc.forward(image_tensor)
print(res.shape)




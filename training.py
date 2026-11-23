import torch 
import torch.nn as nn

from loader import PixelDataLoader
from encoder import Encoder
from decoder import Decoder

### SETUP ###
DEVICE = torch.device("mps")
Enc = Encoder().to(DEVICE)
Dec = Decoder().to(DEVICE)
PDL = PixelDataLoader()

### TRAINING LOOP ###
BATCH_SIZE = 256
EPOCHS = 10

optimizer = torch.optim.AdamW(list(Enc.parameters()) + list(Dec.parameters()), lr=1e-4)

for epoch in range(EPOCHS):
    for batch in PDL.iter_batches(batch_size=BATCH_SIZE, shuffle=True):
        optimizer.zero_grad(set_to_none=True)

        z = Enc(batch)
        recon = Dec(z)

        loss = nn.functional.mse_loss(recon, batch)
        loss.backward()
        optimizer.step()

# test_batch = PDL.load_batch(list(range(2500, 2532))).to(DEVICE)
# z = Enc(test_batch)
# recon = Dec(z)

# print("RECON SIZE: ", recon.shape)  # [B, 3, 32, 32]
# print("TEST SIZE: ", test_batch.shape)  # [B, 3, 32, 32]




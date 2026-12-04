"""
LOADS BEST IMAGE ENCODER AND DECODER
"""


from pathlib import Path
import torch
from vae.decoder import Decoder
from vae.encoder import Encoder

CHECKPOINT = Path(__file__).resolve().parent.parent / "models" / "vae_best.pt"
LATENT_SCALE = 1.127  # 1 / std of the training latents

def load_frozen_encoder(device="cpu"):
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    encoder = Encoder().to(device)
    encoder.load_state_dict(checkpoint["encoder"])
    encoder.eval()
    encoder.requires_grad_(False)
    return encoder

@torch.no_grad()
def encode(encoder, images):
    """(B, 3, 32, 32) in [0, 1] -> (B, 4, 8, 8) scaled latents."""
    _, mean, _ = encoder(images)
    return mean * LATENT_SCALE


def load_frozen_decoder(device="cpu"):
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    decoder = Decoder().to(device)
    decoder.load_state_dict(checkpoint["decoder"])
    decoder.eval()
    decoder.requires_grad_(False)
    return decoder


@torch.no_grad()
def decode(decoder, latents):
    """(B, 4, 8, 8) scaled latents -> (B, 3, 32, 32) images in [0, 1]."""
    return decoder(latents / LATENT_SCALE).clamp(0.0, 1.0)
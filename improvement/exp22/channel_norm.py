"""Experiment 2.2: per-channel shift + scale normalization fitted strictly on train latents.

Exp 0.3 found moderate VAE channel imbalance in train_latents.npy:
    Ch0: mean=+0.209, std=1.215 (var=1.48)
    Ch1: mean=+0.003, std=0.982 (var=0.96)
    Ch2: mean=-0.101, std=0.797 (var=0.64)
    Ch3: mean=+0.210, std=0.920 (var=0.85)

ChannelNormalizer standardizes each channel to mean=0, std=1 using train-only stats
before U-Net training/validation, and inverts that exact affine map right before the
frozen VAE decoder.
"""
import numpy as np
import torch


class ChannelNormalizer:
    """Affine per-channel normalizer operating on (B, 4, H, W) latents."""

    def __init__(self, mean, std, device="cpu"):
        """mean, std: 1D sequence/array/tensor of length C (4)."""
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device).view(1, -1, 1, 1)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.mean = mean_t
        self.std = std_t

    @classmethod
    def fit(cls, train_latents, device="cpu"):
        """Compute per-channel mean and std from train_latents (N, C, H, W) only."""
        if isinstance(train_latents, torch.Tensor):
            mean = train_latents.float().mean(dim=(0, 2, 3))
            std = train_latents.float().std(dim=(0, 2, 3), unbiased=False)
        else:
            arr = np.asarray(train_latents, dtype=np.float64)
            mean = arr.mean(axis=(0, 2, 3)).astype(np.float32)
            std = arr.std(axis=(0, 2, 3)).astype(np.float32)
        return cls(mean, std, device=device)

    @classmethod
    def from_state_dict(cls, state, device="cpu"):
        return cls(state["mean"], state["std"], device=device)

    def state_dict(self):
        return {
            "mean": self.mean.view(-1).cpu().tolist(),
            "std": self.std.view(-1).cpu().tolist(),
        }

    def normalize(self, z):
        """Original LATENT_SCALE space -> per-channel zero-mean, unit-std space."""
        return (z - self.mean.to(z.device, z.dtype)) / self.std.to(z.device, z.dtype)

    def denormalize(self, z_norm):
        """Per-channel normalized space -> original LATENT_SCALE space (ready for vae.frozen.decode)."""
        return z_norm * self.std.to(z_norm.device, z_norm.dtype) + self.mean.to(z_norm.device, z_norm.dtype)

    def denormalize_np(self, z_norm):
        """NumPy version for post-sampling arrays (N, C, H, W)."""
        mean = self.mean.cpu().numpy()
        std = self.std.cpu().numpy()
        return (z_norm * std + mean).astype(np.float32)

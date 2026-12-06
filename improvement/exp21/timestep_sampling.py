"""Experiment 2.1: Logit-Normal timestep sampling (Esser et al., 2024 — SD3).

Instead of sampling s ~ Uniform(0, 1), draw u ~ Normal(mean, std^2) and map through
sigmoid: s = 1 / (1 + exp(-u)). With the canonical default (mean=0, std=1), training
concentrates updates in the critical middle zone (s in [0.2, 0.8]) where silhouettes,
outlines, and patterns form, while tapering gently toward 0 at both endpoints.
"""
import numpy as np
import torch


def sample_logit_normal(batch_size, device, mean=0.0, std=1.0, eps=1e-5):
    """Draw (batch_size,) timesteps in (eps, 1 - eps) from LogitNormal(mean, std)."""
    u = torch.randn(batch_size, device=device) * std + mean
    return torch.sigmoid(u).clamp(eps, 1.0 - eps)


def logit_normal_pdf(s, mean=0.0, std=1.0):
    """Analytical density p(s) of LogitNormal(mean, std) for plotting."""
    s = np.asarray(s, dtype=np.float64)
    logit = np.log(s / (1.0 - s))
    coef = 1.0 / (std * np.sqrt(2.0 * np.pi) * s * (1.0 - s))
    return coef * np.exp(-0.5 * ((logit - mean) / std) ** 2)

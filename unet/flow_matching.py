"""Flow matching objective.

Convention: s = 0 is pure noise and s = 1 is clean data.
    x_s    = (1 - s) * noise + s * data       (straight line between them)
    target = data - noise                     (the velocity along that line)
The U-Net receives t = 1000 * s, which is the range the timestep embedder expects.
"""
import torch
import torch.nn.functional as F

T_MAX = 1000.0


def flow_matching_loss(model, latents, context, context_mask=None, s=None, noise=None):
    """MSE between the predicted and true velocity.

    latents: (B, 4, 8, 8) clean data, context: (B, 20, 384) text features,
    context_mask: (B, 20) bool, True for real tokens.
    s: (B,) times in [0, 1], noise: (B, 4, 8, 8). Both are drawn if not given.
    """
    if s is None:
        s = torch.rand(latents.shape[0], device=latents.device)
    if noise is None:
        noise = torch.randn_like(latents)

    s_map = s[:, None, None, None]
    noisy = (1.0 - s_map) * noise + s_map * latents
    target = latents - noise

    prediction = model(noisy, s * T_MAX, context, context_mask)
    return F.mse_loss(prediction, target)

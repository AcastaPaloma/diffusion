"""Experiment 1.2: modular CFG samplers (Guidance Interval + CFG Rescaling).

Implements two drop-in modifications to raw classifier-free guidance on top of the
2nd-order Midpoint ODE solver validated in Experiment 1.1:

  1. Guidance Interval (Kynkaanniemi et al., 2024):
       Apply g > 1 only when s_low <= s <= s_high; outside that window, fall back to
       pure conditional velocity v_caption (g = 1) so late steps pull x_s cleanly back
       onto the real VAE manifold.
  2. CFG Rescaling (Lin et al., 2024):
       Keep the direction of v_cfg = v_empty + g * (v_caption - v_empty), but blend
       its per-image standard deviation back toward std(v_caption) by factor phi in [0, 1].
"""
import torch

from unet.flow_matching import T_MAX


def apply_cfg(v_caption, v_empty, guidance, rescale_phi=0.0):
    """Combine conditional and unconditional velocities with optional CFG rescaling."""
    v_cfg = v_empty + guidance * (v_caption - v_empty)
    if rescale_phi <= 0.0 or guidance == 1.0:
        return v_cfg

    std_cap = v_caption.std(dim=(1, 2, 3), keepdim=True)
    std_cfg = v_cfg.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    v_scaled = v_cfg * (std_cap / std_cfg)
    return rescale_phi * v_scaled + (1.0 - rescale_phi) * v_cfg


def _velocity_at(model, x, s_val, ctx, msk, both_ctx, both_msk,
                 guidance, interval, rescale_phi):
    """Evaluate velocity at time s_val, applying CFG only inside [s_low, s_high]."""
    batch = x.shape[0]
    s_low, s_high = interval
    use_cfg = (guidance != 1.0) and (s_low <= s_val <= s_high)

    if not use_cfg:
        t = torch.full((batch,), float(s_val) * T_MAX, device=x.device)
        return model(x, t, ctx, msk)

    t = torch.full((2 * batch,), float(s_val) * T_MAX, device=x.device)
    v_caption, v_empty = model(torch.cat([x, x]), t, both_ctx, both_msk).chunk(2)
    return apply_cfg(v_caption, v_empty, guidance=guidance, rescale_phi=rescale_phi)


@torch.no_grad()
def sample_cfg_midpoint(model, x0, context, mask, empty_context, empty_mask,
                        nfe=40, guidance=3.0, interval=(0.0, 1.0),
                        rescale_phi=0.0, batch_size=64):
    """2nd-order Midpoint ODE integration from s = 0 to s = 1 with configurable CFG.

    x0: (N, 4, 8, 8) initial Gaussian noise on CPU.
    nfe: total velocity evaluations (must be even; steps = nfe // 2).
    interval: (s_low, s_high) window where g > 1 is active.
    rescale_phi: 0.0 = raw CFG, 0.5-0.7 = typical CFG rescaling.
    """
    if nfe % 2 != 0:
        raise ValueError(f"Midpoint uses 2 NFEs/step, so nfe must be even (got {nfe})")
    steps = nfe // 2
    device = context.device
    times = torch.linspace(0.0, 1.0, steps + 1)
    chunks = []

    for start in range(0, len(x0), batch_size):
        end = min(start + batch_size, len(x0))
        x = x0[start:end].to(device).clone()
        ctx = context[start:end]
        msk = mask[start:end]
        batch = x.shape[0]

        both_ctx = torch.cat([ctx, empty_context.expand(batch, -1, -1)])
        both_msk = torch.cat([msk, empty_mask.expand(batch, -1)])

        for s_t, s_next_t in zip(times[:-1], times[1:]):
            s = float(s_t)
            dt = float(s_next_t) - s

            v1 = _velocity_at(model, x, s, ctx, msk, both_ctx, both_msk,
                              guidance, interval, rescale_phi)
            x_mid = x + 0.5 * dt * v1
            v_mid = _velocity_at(model, x_mid, s + 0.5 * dt, ctx, msk, both_ctx, both_msk,
                                 guidance, interval, rescale_phi)
            x = x + dt * v_mid

        chunks.append(x.cpu())

    return torch.cat(chunks).numpy().astype("float32")

"""
DDIM sampler for CDDSR.

DDIM is the lowest-risk architecture upgrade because it can reuse a DDPM-trained
model and replace only the reverse sampler. It is also deterministic when eta=0,
which makes alpha-sensitivity analysis less noisy.
"""

from typing import Optional

import torch
import torch.nn.functional as F


def _call_diffusion(model, x, t, cond, alpha_tensor=None):
    """Support both baseline diffusion(x,t,cond) and alpha-aware diffusion(x,t,cond,alpha)."""
    if alpha_tensor is None:
        try:
            return model.diffusion(x, t, cond)
        except TypeError:
            alpha_tensor = torch.zeros(x.size(0), device=x.device)
            return model.diffusion(x, t, cond, alpha_tensor)
    try:
        return model.diffusion(x, t, cond, alpha_tensor)
    except TypeError:
        return model.diffusion(x, t, cond)


def make_ddim_timesteps(total_timesteps: int, ddim_steps: int, device):
    if ddim_steps >= total_timesteps:
        return torch.arange(total_timesteps, device=device, dtype=torch.long)
    return torch.linspace(0, total_timesteps - 1, steps=ddim_steps, device=device).long().unique()


@torch.no_grad()
def generate_ddim(
    model,
    item_seq,
    betas,
    alphas_cumprod,
    config,
    alpha: float = 0.0,
    ddim_steps: int = 20,
    eta: float = 0.0,
    guidance_scale: Optional[float] = None,
):
    if item_seq.size(0) == 0:
        return torch.empty(0, config.hidden_dim, device=item_seq.device)

    guidance_scale = config.guidance_scale if guidance_scale is None else guidance_scale
    batch_size = item_seq.size(0)
    device = item_seq.device

    # Encode: call the encoder sub-modules directly (no encode_parts dependency).
    h_raw = model.encoder(item_seq)
    h_int = model.w_int(h_raw)
    h_bias = model.w_bias(h_raw)

    if isinstance(alpha, torch.Tensor):
        alpha_tensor = alpha.to(device).float().reshape(-1)
        if alpha_tensor.numel() == 1:
            alpha_tensor = alpha_tensor.expand(batch_size)
    else:
        alpha_tensor = torch.full((batch_size,), float(alpha), device=device)

    # make_condition returns a (cond, h_int_n, h_bias_n) tuple; we only need cond.
    cond_cf, _, _ = model.make_condition(h_int, h_bias, alpha=alpha_tensor.unsqueeze(-1))
    cond_uncond = torch.zeros_like(cond_cf)
    alpha_uncond = torch.zeros_like(alpha_tensor)

    x = torch.randn(batch_size, config.hidden_dim, device=device)
    timesteps = make_ddim_timesteps(config.timesteps, ddim_steps, device)
    reversed_steps = list(reversed(timesteps.tolist()))

    for step_idx, t_value in enumerate(reversed_steps):
        t = torch.full((batch_size,), t_value, device=device, dtype=torch.long)

        pred_cond = _call_diffusion(model, x, t, cond_cf, alpha_tensor)
        pred_uncond = _call_diffusion(model, x, t, cond_uncond, alpha_uncond)
        pred_x0 = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

        alpha_bar = alphas_cumprod[t_value]
        if step_idx == len(reversed_steps) - 1:
            alpha_bar_prev = torch.tensor(1.0, device=device)
        else:
            t_prev = reversed_steps[step_idx + 1]
            alpha_bar_prev = alphas_cumprod[t_prev]

        eps = (x - torch.sqrt(alpha_bar) * pred_x0) / torch.sqrt(1 - alpha_bar).clamp_min(1e-8)

        # DDIM variance. eta=0 gives deterministic implicit sampling.
        sigma = eta * torch.sqrt(
            ((1 - alpha_bar_prev) / (1 - alpha_bar)).clamp_min(0.0)
            * (1 - alpha_bar / alpha_bar_prev).clamp_min(0.0)
        )
        direction = torch.sqrt((1 - alpha_bar_prev - sigma.pow(2)).clamp_min(0.0)) * eps
        x_prev = torch.sqrt(alpha_bar_prev) * pred_x0 + direction
        if eta > 0 and step_idx < len(reversed_steps) - 1:
            x_prev = x_prev + sigma * torch.randn_like(x)
        x = x_prev
    return x


@torch.no_grad()
def compare_ddpm_ddim_outputs(
    model,
    item_seq,
    betas,
    alphas_cumprod,
    config,
    alpha: float = 1.0,
    ddim_steps: int = 20,
):
    """Small utility for debugging whether DDIM output scale matches DDPM."""
    ddpm_emb = model.generate(item_seq, betas, alphas_cumprod, config.guidance_scale, alpha=alpha)
    ddim_emb = generate_ddim(
        model,
        item_seq,
        betas,
        alphas_cumprod,
        config,
        alpha=alpha,
        ddim_steps=ddim_steps,
        eta=0.0,
    )
    return {
        "ddpm_norm": float(torch.norm(ddpm_emb, p=2, dim=-1).mean().item()),
        "ddim_norm": float(torch.norm(ddim_emb, p=2, dim=-1).mean().item()),
        "cosine": float(F.cosine_similarity(ddpm_emb, ddim_emb, dim=-1).mean().item()),
    }
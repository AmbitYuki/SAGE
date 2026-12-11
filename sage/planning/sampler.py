from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch

from ..config import SAGEConfig
from ..models.codebook import StrategyCodebook
from ..models.denoiser import ConditionalDenoiser
from ..utils.schedule import cosine_alpha_bar, ddim_timesteps


@dataclass
class SamplerInputs:
    z: torch.Tensor
    z_global: torch.Tensor
    node_mask: torch.Tensor
    veh_mask: torch.Tensor


class GuidedDDIMSampler:
    """Strategy-conditioned DDIM with classifier-free guidance (Eq. cfg) and barrier guidance (Eq. guide)."""

    def __init__(self, cfg: SAGEConfig, denoiser: ConditionalDenoiser, codebook: StrategyCodebook):
        self.cfg = cfg
        self.den = denoiser
        self.cb = codebook
        self.alpha_bar = cosine_alpha_bar(cfg.planner.diffusion_steps)
        self.scale = cfg.planner.plan_scale

    def _eps(self, tau_n: torch.Tensor, n: int, inp: SamplerInputs, code: Optional[torch.Tensor], cfg_w: float) -> torch.Tensor:
        b = tau_n.shape[0]
        nn_ = torch.full((b,), n, device=tau_n.device, dtype=torch.long)
        null = self.cb.null
        if code is None or cfg_w == 0.0:
            return self.den(tau_n, nn_, inp.z, inp.z_global, inp.node_mask, inp.veh_mask, code, null)
        cat = lambda t: torch.cat([t, t], dim=0)
        both = self.den(
            cat(tau_n), torch.cat([nn_, nn_]), cat(inp.z), cat(inp.z_global), cat(inp.node_mask), cat(inp.veh_mask),
            torch.cat([code, null.unsqueeze(0).expand(b, -1)], dim=0), null,
        )
        e_c, e_u = both[:b], both[b:]
        return (1.0 + cfg_w) * e_c - cfg_w * e_u

    def sample(
        self,
        inp: SamplerInputs,
        code: Optional[torch.Tensor],
        num: int,
        energy: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        tau_init: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Draw ``num`` plans in the formation frame (meters). ``tau_init`` triggers the warm-start schedule."""
        p = self.cfg.planner
        dev = inp.z.device
        n_veh, horizon = inp.veh_mask.shape[-1], p.horizon
        ab = self.alpha_bar.to(dev)
        if tau_init is not None and p.use_warm_start:
            seq = ddim_timesteps(p.diffusion_steps, p.warm_start_steps, p.warm_start_level)
            x0 = tau_init / self.scale
            noise = torch.randn(x0.shape, device=dev, generator=generator)
            n0 = int(seq[0])
            x = ab[n0].sqrt() * x0 + (1 - ab[n0]).sqrt() * noise
        else:
            seq = ddim_timesteps(p.diffusion_steps, p.ddim_steps)
            x = torch.randn(num, n_veh, horizon, 3, device=dev, generator=generator)
        vm = inp.veh_mask.view(num, n_veh, 1, 1).to(x.dtype)
        x = x * vm
        for k in range(len(seq) - 1):
            n, n2 = int(seq[k]), int(seq[k + 1])
            a, a2 = ab[n], ab[n2]
            guided = energy is not None and p.guidance_scale > 0
            if guided and p.guidance_jacobian == "dps":
                with torch.enable_grad():
                    xg = x.detach().requires_grad_(True)
                    eps = self._eps(xg, n, inp, code, p.cfg_weight)
                    x0_hat = (xg - (1 - a).sqrt() * eps) / a.sqrt()
                    j = energy(x0_hat * self.scale).sum()
                    (grad,) = torch.autograd.grad(j, xg)
                eps = eps.detach()
            else:
                with torch.no_grad():
                    eps = self._eps(x, n, inp, code, p.cfg_weight)
                if guided:
                    with torch.enable_grad():
                        x0_hat = ((x - (1 - a).sqrt() * eps) / a.sqrt()).detach().requires_grad_(True)
                        j = energy(x0_hat * self.scale).sum()
                        (g0,) = torch.autograd.grad(j, x0_hat)
                    grad = g0 / a.sqrt()
            if guided:
                g_norm = grad.flatten(1).norm(dim=1).clamp_min(1e-8)
                e_norm = eps.flatten(1).norm(dim=1)
                zeta = p.guidance_scale * torch.clamp(e_norm / g_norm, max=1.0)
                eps = eps + zeta.view(-1, 1, 1, 1) * (1 - a).sqrt() * grad * vm
            x0_hat = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-p.guidance_clip, p.guidance_clip)
            x = (a2.sqrt() * x0_hat + (1 - a2).sqrt() * eps).detach() * vm
        return x * self.scale

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..config import SAGEConfig
from ..models.system import SAGEModels
from ..utils.schedule import cosine_alpha_bar
from .checkpoint import TrainState, load_checkpoint, restore_rng, rng_state, save_checkpoint
from .dataset import PlanDataset
from .logging import MetricLogger


class EMA:
    """Exponential moving average of model parameters (decay 0.999)."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        sd = model.state_dict()
        for k, v in self.shadow.items():
            sd[k].copy_(v)


def cosine_lr(step: int, total: int, base: float, warmup: int = 100, floor: float = 0.05) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog)))


class Trainer:
    """Three-stage learning of Section III-F: perception pretraining, planner learning, closed-loop aggregation."""

    def __init__(self, cfg: SAGEConfig, models: SAGEModels, device: str = "cpu"):
        self.cfg = cfg
        self.m = models.to(device)
        self.device = device
        self.ab = cosine_alpha_bar(cfg.planner.diffusion_steps).to(device)
        self.rng = np.random.default_rng(cfg.train.seed)
        self.history: List[Dict[str, float]] = []
        self.ema: Optional[EMA] = None

    def _encode(self, batch, grad: bool = True):
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            return self.m.encoder.encode_sequence(batch["hist"])

    def stage1_loss(self, batch) -> Dict[str, torch.Tensor]:
        t = self.cfg.train
        out = self._encode(batch)
        last = batch["hist"][-1]
        fc = self.m.forecaster(out.z, last["anchor"], last["anchor_vel"])
        l_fc = self.m.forecaster.nll(fc, batch["fc_target"], batch["fc_valid"])
        lab = self.m.labels
        l_sem = self.m.semantic.loss_sem(lab.emb, lab.hazard, lab.seen_mask)
        total = t.lambda_fc * l_fc + t.lambda_sem * l_sem
        return dict(total=total, fc=l_fc.detach(), sem=l_sem.detach())

    def stage2_loss(self, batch, freeze_encoder: bool) -> Dict[str, torch.Tensor]:
        cfg, t, p = self.cfg, self.cfg.train, self.cfg.planner
        out = self._encode(batch, grad=not freeze_encoder)
        z, zg = out.z, out.z_global
        if freeze_encoder:
            z, zg = z.detach(), zg.detach()
        nm = batch["hist"][-1]["node_mask"]
        vm = batch["veh_mask"]
        tau0 = batch["plan"] / p.plan_scale
        b = tau0.shape[0]
        z_e = self.m.codebook.encode(tau0, vm, zg)
        vq = self.m.codebook.quantize(z_e)
        n = torch.randint(1, p.diffusion_steps + 1, (b,), device=tau0.device)
        eps = torch.randn_like(tau0) * vm.view(b, -1, 1, 1)
        a = self.ab[n].view(b, 1, 1, 1)
        tau_n = a.sqrt() * tau0 + (1 - a).sqrt() * eps
        drop = torch.rand(b, device=tau0.device) < p.p_uncond
        eps_hat = self.m.denoiser(tau_n, n, z, zg, nm, vm, vq.code, self.m.codebook.null, drop)
        w = vm.view(b, -1, 1, 1).to(eps.dtype)
        l_diff = (((eps_hat - eps) ** 2) * w).sum() / (w.sum() * eps.shape[2] * 3).clamp_min(1.0)
        l_pi = F.cross_entropy(self.m.codebook.prior_logits(zg), vq.index)
        v = batch["variants"].shape[1]
        zv = z.unsqueeze(1).expand(-1, v, -1, -1).reshape(b * v, *z.shape[1:])
        zgv = zg.unsqueeze(1).expand(-1, v, -1).reshape(b * v, -1)
        nmv = nm.unsqueeze(1).expand(-1, v, -1).reshape(b * v, -1)
        vmv = vm.unsqueeze(1).expand(-1, v, -1).reshape(b * v, -1)
        plans = batch["variants"].reshape(b * v, *batch["variants"].shape[2:]) / p.plan_scale
        theta = self.m.critic(zv.detach(), zgv.detach(), nmv, plans, vmv)
        costs = batch["costs"].reshape(b * v, -1) / p.cost_scale
        l_q = sum(self.m.critic.quantile_huber_loss(theta, costs[:, s], p.huber_kappa) for s in range(costs.shape[1])) / costs.shape[1]
        total = l_diff + t.lambda_vq * vq.loss + t.lambda_pi * l_pi + t.lambda_q * l_q
        return dict(total=total, diff=l_diff.detach(), vq=vq.loss.detach(), pi=l_pi.detach(), q=l_q.detach(), z_e=z_e.detach())

    def fit_stage(
        self,
        stage: int,
        dataset: PlanDataset,
        iters: int,
        lr: Optional[float] = None,
        log_every: int = 50,
        freeze_iters: int = 0,
        callback: Optional[Callable] = None,
        ckpt_path: Optional[str] = None,
        ckpt_every: int = 0,
        logger: Optional[MetricLogger] = None,
    ) -> List[Dict[str, float]]:
        t = self.cfg.train
        base = lr or (t.lr_stage3 if stage == 3 else t.lr)
        mods = self.m.stage_modules(stage)
        seen, params = set(), []
        for mod in mods:
            for q_ in mod.parameters():
                if id(q_) not in seen:
                    seen.add(id(q_))
                    params.append(q_)
        opt = torch.optim.AdamW(params, lr=base, weight_decay=t.weight_decay)
        self.ema = EMA(self.m, t.ema)
        self.m.train()
        for mod in self.m.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
        start = 0
        state = load_checkpoint(ckpt_path, self.device) if ckpt_path else None
        if state is not None and state.stage == stage and state.iteration < iters:
            self.m.load_state_dict(state.model)
            opt.load_state_dict(state.optimizer)
            self.ema.shadow = state.ema
            restore_rng(self.rng, state.rng)
            start = state.iteration + 1
        stream = dataset.sampler(t.batch_size, self.rng)
        logs = []
        t0 = time.time()
        for it in range(start, iters):
            idx = next(stream)
            batch = dataset.batch(idx, self.rng, self.device)
            lr_now = cosine_lr(it, iters, base)
            if stage == 2 and it >= freeze_iters:
                lr_now *= t.stage2_unfreeze_lr_mult if freeze_iters > 0 else 1.0
            for g in opt.param_groups:
                g["lr"] = lr_now
            if stage == 1:
                loss = self.stage1_loss(batch)
            elif stage == 2:
                loss = self.stage2_loss(batch, freeze_encoder=it < freeze_iters)
            else:
                l1 = self.stage1_loss(batch)
                l2 = self.stage2_loss(batch, freeze_encoder=False)
                loss = dict(total=l1["total"] + l2["total"], **{k: v for k, v in l1.items() if k != "total"}, **{k: v for k, v in l2.items() if k not in ("total", "z_e")})
            opt.zero_grad(set_to_none=True)
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, t.grad_clip)
            opt.step()
            self.ema.update(self.m)
            if stage >= 2 and it % 200 == 199:
                z_e = loss.get("z_e")
                if z_e is not None:
                    self.m.codebook.restart_dead_codes(z_e)
            scalars = {k: float(v.detach()) for k, v in loss.items() if k not in ("z_e",)}
            if logger is not None:
                logger.update(scalars)
            if ckpt_path and ckpt_every and (it + 1) % ckpt_every == 0:
                save_checkpoint(ckpt_path, TrainState(stage, it, self.m.state_dict(), opt.state_dict(), self.ema.shadow, rng_state(self.rng)))
            if it % log_every == 0 or it == iters - 1:
                rec = dict(scalars)
                rec.update(stage=stage, iter=it, lr=lr_now, sec=time.time() - t0)
                if logger is not None:
                    logger.log(it, stage, {"lr": lr_now})
                logs.append(rec)
                self.history.append(rec)
                if callback is not None:
                    callback(rec)
        self.m.eval()
        return logs

    def apply_ema(self) -> None:
        if self.ema is not None:
            self.ema.copy_to(self.m)

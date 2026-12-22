#!/usr/bin/env python3
"""PyTorch 2.9.1 neural score diffusion engine for RicciDiff.

Implements:
  - Continuous-time VP-SDE schedule (linear beta(t))
  - Smooth SiLU Residual MLP ScoreNet s_theta(x, t) = -eps_theta(x, t) / sigma_t
  - Four samplers sharing identical trained weights under strict matched-NFE accounting:
      1. vp_sde              (Euler-Maruyama Reverse VP-SDE)
      2. pf_ode_ddim         (Deterministic Probability Flow ODE / DDIM)
      3. predictor_corrector (VP-SDE Predictor + Annealed Langevin Corrector)
      4. riccidiff_surgery   (Bakry-Emery Score-Jacobian Perelman Saddle-Neck Surgery
                              + Metric Preconditioning, counting every FD probe in NFE)
  - Real dataset generators (A1 2D asym 4-mode, A2 2D twin rings, A3 8D 4-mode,
    B 16D 6-mode bottleneck, C real 29,790 x 1024 antigravity_vec.db PCA-12)
  - Calibrated evaluation metrics: SW2, RBF-MMD, Ghost-Bridge Rate, Mode Balance KL,
    exact NFE used, and wall-clock runtime.
"""

from __future__ import annotations

import math
import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import chi2, entropy

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    HAS_SKLEARN = True
except ImportError:
    MiniBatchKMeans = Any  # type: ignore[misc,assignment]
    PCA = None  # type: ignore[assignment]
    NearestNeighbors = Any  # type: ignore[misc,assignment]
    HAS_SKLEARN = False


def _require_torch() -> None:
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for RicciDiff neural score training and sampling.")


def _no_grad(fn: Any) -> Any:
    return torch.no_grad()(fn) if HAS_TORCH else fn


# ---------------------------------------------------------------------------
# VP-SDE Continuous-Time Schedule
# ---------------------------------------------------------------------------


if HAS_TORCH:

    @dataclass(frozen=True)
    class VPSchedule:
        beta_min: float = 0.1
        beta_max: float = 20.0
        t_min: float = 1e-3
        t_max: float = 1.0

        def beta(self, t: torch.Tensor) -> torch.Tensor:
            return self.beta_min + t * (self.beta_max - self.beta_min)

        def int_beta(self, t: torch.Tensor) -> torch.Tensor:
            return self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t * t

        def alpha_sigma(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            log_alpha = -0.5 * self.int_beta(t)
            alpha = torch.exp(log_alpha)
            sigma = torch.sqrt(torch.clamp(1.0 - alpha * alpha, min=1e-6))
            return alpha, sigma


    class SinusoidalTimeEmbed(nn.Module):
        def __init__(self, dim: int = 64) -> None:
            super().__init__()
            self.dim = dim
            half = dim // 2
            freqs = torch.exp(
                -math.log(1000.0) * torch.arange(0, half, dtype=torch.float32) / max(half - 1, 1)
            )
            self.register_buffer("freqs", freqs)

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            # t shape: (B,) or (B, 1)
            t_flat = t.reshape(-1, 1)
            args = t_flat * self.freqs.unsqueeze(0) * (2.0 * math.pi)
            return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


    class ResBlock(nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.fc1 = nn.Linear(hidden, hidden)
            self.fc2 = nn.Linear(hidden, hidden)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return h + self.fc2(F.silu(self.fc1(F.silu(h))))


    class ScoreNet(nn.Module):
        """Smooth C-infinity SiLU residual MLP predicting eps_theta(x, t).

        Score is s_theta(x, t) = -eps_theta(x, t) / sigma_t.
        """

        def __init__(self, data_dim: int, hidden: int = 256, n_blocks: int = 4, t_dim: int = 64) -> None:
            super().__init__()
            self.data_dim = data_dim
            self.time_embed = SinusoidalTimeEmbed(t_dim)
            self.in_proj = nn.Linear(data_dim + t_dim, hidden)
            self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(n_blocks)])
            self.out_proj = nn.Linear(hidden, data_dim)

        def forward_eps(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            t_emb = self.time_embed(t)
            if t_emb.shape[0] == 1 and x.shape[0] > 1:
                t_emb = t_emb.expand(x.shape[0], -1)
            h = self.in_proj(torch.cat([x, t_emb], dim=-1))
            for blk in self.blocks:
                h = blk(h)
            return self.out_proj(F.silu(h))

        def score(self, x: torch.Tensor, t: torch.Tensor, sched: VPSchedule) -> torch.Tensor:
            _, sigma = sched.alpha_sigma(t)
            if sigma.ndim == 1:
                sigma = sigma.unsqueeze(-1)
            eps_pred = self.forward_eps(x, t)
            return -eps_pred / sigma
else:

    @dataclass(frozen=True)
    class VPSchedule:  # type: ignore[no-redef]
        beta_min: float = 0.1
        beta_max: float = 20.0
        t_min: float = 1e-3
        t_max: float = 1.0

    class SinusoidalTimeEmbed:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class ResBlock:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class ScoreNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


def train_score_net(
    x_train_raw: np.ndarray,
    data_scale: float,
    data_mean: np.ndarray,
    *,
    device: torch.device,
    sched: VPSchedule,
    steps: int = 3500,
    batch_size: int = 512,
    lr: float = 2e-3,
    hidden: int = 256,
    n_blocks: int = 4,
    seed: int = 2026,
) -> tuple[ScoreNet, dict[str, Any]]:
    _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_norm = ((x_train_raw - data_mean) / data_scale).astype(np.float32)
    x_tensor = torch.from_numpy(x_norm).to(device)
    n_samples, data_dim = x_tensor.shape

    model = ScoreNet(data_dim=data_dim, hidden=hidden, n_blocks=n_blocks).to(device)
    ema_model = ScoreNet(data_dim=data_dim, hidden=hidden, n_blocks=n_blocks).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_decay = 0.995

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    cos_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    t0 = time.perf_counter()
    losses: list[float] = []
    for step in range(steps):
        idx = torch.randint(0, n_samples, (batch_size,), device=device)
        x0 = x_tensor[idx]
        t = torch.rand((batch_size, 1), device=device) * (sched.t_max - sched.t_min) + sched.t_min
        alpha, sigma = sched.alpha_sigma(t)
        noise = torch.randn_like(x0)
        xt = alpha * x0 + sigma * noise
        eps_pred = model.forward_eps(xt, t)
        loss = F.mse_loss(eps_pred, noise)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        cos_sched.step()

        with torch.no_grad():
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

        if step == 0 or (step + 1) % 250 == 0 or step == steps - 1:
            losses.append(float(loss.detach().cpu().item()))

    if device.type == "mps":
        torch.mps.synchronize()
    train_sec = time.perf_counter() - t0
    ema_model.eval()
    return ema_model, {
        "steps": steps,
        "batch_size": batch_size,
        "hidden": hidden,
        "n_blocks": n_blocks,
        "data_dim": data_dim,
        "train_seconds": round(train_sec, 3),
        "initial_dsm_loss": round(losses[0], 5),
        "final_dsm_loss": round(losses[-1], 5),
        "loss_trace": [round(v, 5) for v in losses],
        "param_count": sum(p.numel() for p in ema_model.parameters()),
    }


# ---------------------------------------------------------------------------
# Strict Matched-NFE Counted Wrapper & 4 Samplers
# ---------------------------------------------------------------------------


class NFETracker:
    def __init__(self) -> None:
        self.count = 0

    def eps(self, model: ScoreNet, x: torch.Tensor, t_val: float) -> torch.Tensor:
        self.count += 1
        t = torch.full((x.shape[0], 1), t_val, device=x.device, dtype=x.dtype)
        return model.forward_eps(x, t)

    def score(self, model: ScoreNet, x: torch.Tensor, t_val: float, sched: VPSchedule) -> torch.Tensor:
        eps_pred = self.eps(model, x, t_val)
        _, sigma = sched.alpha_sigma(torch.tensor(t_val, device=x.device, dtype=x.dtype))
        return -eps_pred / sigma


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


@_no_grad
def sample_vp_sde(
    model: ScoreNet,
    n_samples: int,
    data_dim: int,
    total_nfe: int,
    sched: VPSchedule,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Standard Euler-Maruyama Reverse VP-SDE using exact total_nfe score evals."""
    _require_torch()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_samples, data_dim), generator=g, device=device)
    ts = torch.linspace(sched.t_max, sched.t_min, total_nfe + 1, device=device)
    tracker = NFETracker()
    _sync(device)
    t0 = time.perf_counter()

    for i in range(total_nfe):
        t_cur = float(ts[i].item())
        t_next = float(ts[i + 1].item())
        dt = t_next - t_cur  # negative
        beta_t = float(sched.beta(ts[i]).item())
        s = tracker.score(model, x, t_cur, sched)
        drift = -0.5 * beta_t * x - beta_t * s
        x_mean = x + drift * dt
        if i < total_nfe - 1:
            noise = torch.randn((n_samples, data_dim), generator=g, device=device)
            x = x_mean + math.sqrt(beta_t * abs(dt)) * noise
        else:
            x = x_mean

    _sync(device)
    return x, {
        "nfe_used": tracker.count,
        "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@_no_grad
def sample_pf_ode_ddim(
    model: ScoreNet,
    n_samples: int,
    data_dim: int,
    total_nfe: int,
    sched: VPSchedule,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Deterministic Probability Flow ODE / DDIM (Song et al.) using exact total_nfe evals."""
    _require_torch()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_samples, data_dim), generator=g, device=device)
    ts = torch.linspace(sched.t_max, sched.t_min, total_nfe + 1, device=device)
    tracker = NFETracker()
    _sync(device)
    t0 = time.perf_counter()

    for i in range(total_nfe):
        t_cur = float(ts[i].item())
        t_next = float(ts[i + 1].item())
        a_cur, s_cur = sched.alpha_sigma(ts[i])
        a_next, s_next = sched.alpha_sigma(ts[i + 1])
        eps_pred = tracker.eps(model, x, t_cur)
        x0_hat = (x - s_cur * eps_pred) / torch.clamp(a_cur, min=1e-4)
        if i < total_nfe - 1:
            x = a_next * x0_hat + s_next * eps_pred
        else:
            x = x0_hat

    _sync(device)
    return x, {
        "nfe_used": tracker.count,
        "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@_no_grad
def sample_predictor_corrector(
    model: ScoreNet,
    n_samples: int,
    data_dim: int,
    total_nfe: int,
    sched: VPSchedule,
    device: torch.device,
    seed: int,
    snr: float = 0.16,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Song et al. VP-SDE Predictor + Annealed Langevin Corrector at exact total_nfe."""
    _require_torch()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_samples, data_dim), generator=g, device=device)
    n_corr = total_nfe // 3
    n_pred = total_nfe - n_corr
    # Place corrector steps evenly after predictor steps (except final step)
    corr_indices = set(
        np.linspace(1, max(n_pred - 2, 1), n_corr, dtype=int).tolist()
    ) if n_corr > 0 and n_pred > 2 else set()
    # Adjust exact count if rounding collapsed duplicates
    idx_cand = 1
    while len(corr_indices) < n_corr and idx_cand < n_pred - 1:
        corr_indices.add(idx_cand)
        idx_cand += 1
    # Recompute n_pred so n_pred + len(corr_indices) == total_nfe strictly
    n_pred = total_nfe - len(corr_indices)

    ts = torch.linspace(sched.t_max, sched.t_min, n_pred + 1, device=device)
    tracker = NFETracker()
    _sync(device)
    t0 = time.perf_counter()

    for i in range(n_pred):
        t_cur = float(ts[i].item())
        t_next = float(ts[i + 1].item())
        dt = t_next - t_cur
        beta_t = float(sched.beta(ts[i]).item())
        # Predictor step (VP-SDE)
        s = tracker.score(model, x, t_cur, sched)
        drift = -0.5 * beta_t * x - beta_t * s
        x_mean = x + drift * dt
        if i < n_pred - 1:
            z = torch.randn((n_samples, data_dim), generator=g, device=device)
            x = x_mean + math.sqrt(beta_t * abs(dt)) * z
        else:
            x = x_mean

        # Corrector step (Annealed Langevin at t_next)
        if i in corr_indices and tracker.count < total_nfe:
            sc = tracker.score(model, x, t_next, sched)
            zc = torch.randn((n_samples, data_dim), generator=g, device=device)
            grad_norm = torch.linalg.norm(sc, dim=-1).mean()
            noise_norm = torch.linalg.norm(zc, dim=-1).mean()
            step_size = float((2.0 * ((snr * noise_norm / (grad_norm + 1e-8)) ** 2)).item())
            step_size = min(step_size, 0.25)
            x = x + step_size * sc + math.sqrt(2.0 * step_size) * zc

    _sync(device)
    return x, {
        "nfe_used": tracker.count,
        "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "n_predictor": n_pred,
        "n_corrector": len(corr_indices),
    }


@_no_grad
def sample_riccidiff_surgery(
    model: ScoreNet,
    n_samples: int,
    data_dim: int,
    total_nfe: int,
    sched: VPSchedule,
    device: torch.device,
    seed: int,
    *,
    gamma: float = 3.0,
    fd_eps: float = 1e-2,
    probe_budget_frac: float = 0.25,
    k_sel: float = 0.25,
    probe_t_lo: float = 0.04,
    probe_t_hi: float = 0.65,
    neck_decay: float = 0.5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """SPD Bakry-Emery Anisotropic Ricci Metric Flow with Score-Jacobian Saddle Detection.

    Strictly counts every finite-difference directional probe in the NFE budget so
    mean_nfe_per_sample <= total_nfe. Uses zero knowledge of ground-truth modes.

    Key mathematical step (proved in proofs_riccidiff.py):
      - Ric_BE(x, t) = -grad_x s(x, t), so lambda = v^T (J v) > 0 detects negative
        Bakry-Emery curvature (saddle neck).
      - Shifted power iteration w = J v + (1 / sigma_t^2) v cancels background
        Gaussian curvature -1/sigma_t^2 and isolates the unstable saddle eigenmode v.
      - Selective stalled-score probing inspects only the bottom k_sel fraction by
        ||s_theta(x, t)|| (where opposing mode scores cancel), minimizing wasted NFE.
      - SPD preconditioner G^{-1}(x, t) = I + gamma * neck * v v^T (with
        neck = relu(sigma_t^2 * lambda) / (1 + relu(sigma_t^2 * lambda)) in [0, 1))
        accelerates drift (-0.5*beta*G_extra*s*dt) and matched fluctuation noise
        (sqrt(I + G_extra)) strictly along the true score direction on v.
        Inside positively-curved mode charts (lambda <= 0), G^{-1} = I identically.
    """
    _require_torch()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_samples, data_dim), generator=g, device=device)
    v = torch.randn((n_samples, data_dim), generator=g, device=device)
    v = v / torch.clamp(torch.linalg.norm(v, dim=-1, keepdim=True), min=1e-8)

    n_probe_rounds = max(1, int(round(total_nfe * probe_budget_frac)))
    probe_cost = int(math.ceil(n_probe_rounds * k_sel))
    n_steps = total_nfe - probe_cost

    ts = torch.linspace(sched.t_max, sched.t_min, n_steps + 1, device=device)
    t_np = ts[:-1].cpu().numpy()
    eligible = [i for i, tv in enumerate(t_np) if probe_t_lo <= tv <= probe_t_hi]
    if len(eligible) < n_probe_rounds:
        eligible = list(range(1, max(n_steps - 1, 2)))
    probe_indices: set[int] = set()
    for p in np.linspace(0, len(eligible) - 1, min(n_probe_rounds, len(eligible))):
        probe_indices.add(eligible[int(round(p))])

    neck_active = torch.zeros((n_samples, 1), device=device)
    eval_calls = 0
    probe_calls = 0
    n_saddle_hits = 0
    peak_lam_pos = 0.0
    traj_ever_saddle = torch.zeros(n_samples, dtype=torch.bool, device=device)

    _sync(device)
    t0 = time.perf_counter()

    for i in range(n_steps):
        t_cur = float(ts[i].item())
        t_next = float(ts[i + 1].item())
        dt = t_next - t_cur  # negative
        _, s_cur = sched.alpha_sigma(ts[i])
        s_cur_f = float(s_cur.item())
        inv_sig2 = 1.0 / max(s_cur_f * s_cur_f, 1e-4)

        t_vec = torch.full((n_samples, 1), t_cur, device=device, dtype=x.dtype)
        eps_pred = model.forward_eps(x, t_vec)
        eval_calls += n_samples
        s_k = -eps_pred / s_cur

        neck_active.mul_(neck_decay)
        if i in probe_indices:
            m_sel = max(1, int(round(n_samples * k_sel)))
            if k_sel < 0.99:
                idx_sel = torch.topk(-torch.linalg.norm(s_k, dim=-1), k=m_sel).indices
            else:
                idx_sel = torch.arange(n_samples, device=device)
            xs, vs, sks = x[idx_sel], v[idx_sel], s_k[idx_sel]
            ts_sel = torch.full((idx_sel.shape[0], 1), t_cur, device=device, dtype=x.dtype)
            eps_p = model.forward_eps(xs + fd_eps * vs, ts_sel)
            eval_calls += int(idx_sel.shape[0])
            probe_calls += int(idx_sel.shape[0])

            s_p = -eps_p / s_cur
            jv = (s_p - sks) / fd_eps
            lam = (vs * jv).sum(dim=-1, keepdim=True)
            w = jv + inv_sig2 * vs
            w_norm = torch.linalg.norm(w, dim=-1, keepdim=True)
            v_new = torch.where(w_norm > 1e-6, w / torch.clamp(w_norm, min=1e-6), vs)
            v[idx_sel] = v_new

            is_saddle = lam.squeeze(-1) > 0.0
            if bool(is_saddle.any().item()):
                traj_ever_saddle[idx_sel] |= is_saddle
                n_saddle_hits += int(is_saddle.sum().item())
                peak_lam_pos = max(peak_lam_pos, float(lam.max().item()))

            sig2_lam_pos = F.relu((s_cur_f * s_cur_f) * lam)
            neck_active[idx_sel] = sig2_lam_pos / (1.0 + sig2_lam_pos)

        s_par_scalar = (s_k * v).sum(dim=-1, keepdim=True)
        boost = gamma * neck_active  # >= 0; 0 inside positively-curved charts
        beta_t = float(sched.beta(ts[i]).item())
        drift = -0.5 * beta_t * x - beta_t * (s_k + 0.5 * boost * s_par_scalar * v)
        x_mean = x + drift * dt
        if i < n_steps - 1:
            z = torch.randn((n_samples, data_dim), generator=g, device=device)
            z_par = (z * v).sum(dim=-1, keepdim=True)
            z = z + (torch.sqrt(1.0 + boost) - 1.0) * z_par * v
            x = x_mean + math.sqrt(beta_t * abs(dt)) * z
        else:
            x = x_mean

    _sync(device)
    mean_nfe = eval_calls / float(n_samples)
    return x, {
        "nfe_used": round(mean_nfe, 3),
        "total_eval_calls": eval_calls,
        "total_probe_calls": probe_calls,
        "n_steps": n_steps,
        "n_probe_rounds": len(probe_indices),
        "k_sel": k_sel,
        "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "traj_saddle_detected_frac": round(float(traj_ever_saddle.float().mean().item()), 4),
        "total_saddle_node_hits": n_saddle_hits,
        "peak_lam_pos_normspace": round(peak_lam_pos, 4),
    }


@_no_grad
def sample_riccidiff_xsep_ddim(
    model: ScoreNet,
    n_samples: int,
    data_dim: int,
    total_nfe: int,
    sched: VPSchedule,
    device: torch.device,
    seed: int,
    *,
    c_sep: float = 1.0,
    fd_eps: float = 1e-2,
    probe_budget_frac: float = 0.14,
    probe_t_lo: float = 0.05,
    probe_t_hi: float = 0.55,
    t_sym_eps: float = 0.05,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Diagnostic ablation arm: hard Perelman separatrix ejection on DDIM (Proof R1.3).

    Computes exact closed-form separatrix half-width x_sep = sigma_t * arccosh(u) / u
    with u = sqrt(1 + sigma_t^2 * relu(lambda)). Uses symmetric Rademacher tie-break
    when |<s, v>| <= t_sym_eps; included honestly to expose the ghost-vs-asymmetric-KL
    tradeoff compared to SPD Bakry-Emery anisotropic metric flow.
    """
    _require_torch()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_samples, data_dim), generator=g, device=device)
    v = torch.randn((n_samples, data_dim), generator=g, device=device)
    v = v / torch.clamp(torch.linalg.norm(v, dim=-1, keepdim=True), min=1e-8)

    n_probe_rounds = max(1, int(round(total_nfe * probe_budget_frac)))
    n_steps = total_nfe - n_probe_rounds
    ts = torch.linspace(sched.t_max, sched.t_min, n_steps + 1, device=device)
    t_np = ts[:-1].cpu().numpy()
    eligible = [i for i, tv in enumerate(t_np) if probe_t_lo <= tv <= probe_t_hi]
    if len(eligible) < n_probe_rounds:
        eligible = list(range(max(n_steps - 6, 1), max(n_steps - 1, 2)))
    probe_indices: set[int] = set()
    for p in np.linspace(0, len(eligible) - 1, min(n_probe_rounds, len(eligible))):
        probe_indices.add(eligible[int(round(p))])
    # Reconcile exact step count so n_steps + len(probe_indices) == total_nfe
    n_steps = total_nfe - len(probe_indices)
    ts = torch.linspace(sched.t_max, sched.t_min, n_steps + 1, device=device)
    t_np = ts[:-1].cpu().numpy()
    eligible = [i for i, tv in enumerate(t_np) if probe_t_lo <= tv <= probe_t_hi]
    target_probes = total_nfe - n_steps
    if len(eligible) < target_probes:
        eligible = list(range(1, max(n_steps - 1, 2)))
    probe_indices = set()
    for p in np.linspace(0, len(eligible) - 1, min(target_probes, len(eligible))):
        probe_indices.add(eligible[int(round(p))])
    for i in eligible:
        if len(probe_indices) >= target_probes:
            break
        probe_indices.add(i)

    tracker = NFETracker()
    _sync(device)
    t0 = time.perf_counter()

    for i in range(n_steps):
        t_cur = float(ts[i].item())
        a_cur, s_cur = sched.alpha_sigma(ts[i])
        a_next, s_next = sched.alpha_sigma(ts[i + 1])
        s_cur_f = float(s_cur.item())
        inv_sig2 = 1.0 / max(s_cur_f * s_cur_f, 1e-4)

        eps_pred = tracker.eps(model, x, t_cur)
        s_k = -eps_pred / s_cur
        delta_next = torch.zeros_like(x)

        if i in probe_indices and tracker.count < total_nfe:
            eps_p = tracker.eps(model, x + fd_eps * v, t_cur)
            s_p = -eps_p / s_cur
            jv = (s_p - s_k) / fd_eps
            lam = (v * jv).sum(dim=-1, keepdim=True)
            w = jv + inv_sig2 * v
            w_norm = torch.linalg.norm(w, dim=-1, keepdim=True)
            v = torch.where(w_norm > 1e-6, w / torch.clamp(w_norm, min=1e-6), v)

            sig2_lam_pos = F.relu((s_cur_f * s_cur_f) * lam)
            u = torch.sqrt(1.0 + sig2_lam_pos)
            x_sep = s_cur_f * torch.acosh(torch.clamp(u, min=1.0)) / u
            proj = (s_k * v).sum(dim=-1, keepdim=True)
            rade = torch.where(
                torch.rand((n_samples, 1), generator=g, device=device) < 0.5,
                -torch.ones((n_samples, 1), device=device),
                torch.ones((n_samples, 1), device=device),
            )
            sgn = torch.where(proj.abs() > t_sym_eps, proj.sign(), rade)
            delta_next = c_sep * x_sep * sgn * v

        x0_hat = (x - s_cur * eps_pred) / torch.clamp(a_cur, min=1e-4)
        if i < n_steps - 1:
            x = a_next * x0_hat + s_next * eps_pred + delta_next
        else:
            x = x0_hat + delta_next

    _sync(device)
    return x, {
        "nfe_used": tracker.count,
        "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "n_steps": n_steps,
        "n_probes": len(probe_indices),
    }


# ---------------------------------------------------------------------------
# Benchmarks A1, A2, A3, B, C Data Loaders
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkData:
    name: str
    title: str
    data_dim: int
    x_train: np.ndarray
    x_test: np.ndarray
    data_mean: np.ndarray
    data_scale: float
    weights: np.ndarray
    metadata: dict[str, Any]
    # Evaluator closures implemented via helper fields
    kind: str  # "gmm", "twin_rings", "real_vec"
    centers: np.ndarray | None = None
    sigma: float | None = None
    ring_radii: tuple[float, float] | None = None
    ghost_radius_thresh: float | None = None
    real_nn_thresh: float | None = None
    real_nn_index: NearestNeighbors | None = None
    real_kmeans: MiniBatchKMeans | None = None


def _sample_gmm(
    rng: np.random.Generator,
    n: int,
    centers: np.ndarray,
    weights: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    k, d = centers.shape
    labels = rng.choice(k, size=n, p=weights)
    x = centers[labels] + rng.normal(0.0, sigma, size=(n, d))
    return x.astype(np.float32), labels


def load_benchmark_a1(seed: int = 101) -> BenchmarkData:
    """2D asymmetric 4-mode disconnected clusters, R = 6.0."""
    rng = np.random.default_rng(seed)
    R, sigma = 6.0, 0.45
    centers = np.array([[R, 0.0], [-R, 0.0], [0.0, R], [0.0, -R]], dtype=np.float32)
    weights = np.array([0.40, 0.25, 0.20, 0.15], dtype=np.float64)
    x_train, _ = _sample_gmm(rng, 20000, centers, weights, sigma)
    x_test, _ = _sample_gmm(rng, 4000, centers, weights, sigma)
    mean = x_train.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.var(x_train - mean, axis=0))))
    ghost_r = float(np.sqrt(chi2.ppf(0.999, df=2)) * sigma)
    return BenchmarkData(
        name="a1_2d_asym4_R6",
        title="Benchmark A1: 2D Asymmetric 4-Mode Disconnected Clusters (R=6.0)",
        data_dim=2,
        x_train=x_train,
        x_test=x_test,
        data_mean=mean,
        data_scale=scale,
        weights=weights,
        kind="gmm",
        centers=centers,
        sigma=sigma,
        ghost_radius_thresh=ghost_r,
        metadata={
            "R": R,
            "sigma": sigma,
            "R_over_sigma": round(R / sigma, 3),
            "n_modes": 4,
            "weights": weights.tolist(),
            "ghost_rule": f"dist_to_nearest_mode > sqrt(chi2_0.999(2))*sigma = {ghost_r:.3f}",
            "expected_real_ghost_rate": 0.001,
        },
    )


def load_benchmark_a2(seed: int = 102) -> BenchmarkData:
    """2D concentric twin rings (r1=2.0, r2=6.0, sigma=0.22): hard radial neck."""
    rng = np.random.default_rng(seed)
    r1, r2, sigma = 2.0, 6.0, 0.22
    weights = np.array([0.45, 0.55], dtype=np.float64)

    def gen(n: int) -> np.ndarray:
        lbl = rng.choice(2, size=n, p=weights)
        radii = np.where(lbl == 0, r1, r2) + rng.normal(0.0, sigma, size=n)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n)
        return np.stack([radii * np.cos(ang), radii * np.sin(ang)], axis=-1).astype(np.float32)

    x_train = gen(20000)
    x_test = gen(4000)
    mean = x_train.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.var(x_train - mean, axis=0))))
    ghost_band = 3.29 * sigma  # 99.9% two-sided normal quantile
    return BenchmarkData(
        name="a2_2d_twin_rings",
        title="Benchmark A2: 2D Concentric Twin Rings (r1=2.0, r2=6.0, hard radial neck)",
        data_dim=2,
        x_train=x_train,
        x_test=x_test,
        data_mean=mean,
        data_scale=scale,
        weights=weights,
        kind="twin_rings",
        sigma=sigma,
        ring_radii=(r1, r2),
        ghost_radius_thresh=float(ghost_band),
        metadata={
            "r1": r1,
            "r2": r2,
            "sigma": sigma,
            "weights": weights.tolist(),
            "ghost_rule": f"min(|r-r1|, |r-r2|) > 3.29*sigma = {ghost_band:.3f}",
            "expected_real_ghost_rate": 0.001,
        },
    )


def load_benchmark_a3(seed: int = 103) -> BenchmarkData:
    """8D separated 4-mode disconnected clusters, R = 6.0."""
    rng = np.random.default_rng(seed)
    d, R, sigma = 8, 6.0, 0.55
    centers = np.zeros((4, d), dtype=np.float32)
    centers[0, 0] = R
    centers[1, 0] = -R
    centers[2, 1] = R
    centers[3, 1] = -R
    weights = np.array([0.35, 0.25, 0.25, 0.15], dtype=np.float64)
    x_train, _ = _sample_gmm(rng, 20000, centers, weights, sigma)
    x_test, _ = _sample_gmm(rng, 4000, centers, weights, sigma)
    mean = x_train.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.var(x_train - mean, axis=0))))
    ghost_r = float(np.sqrt(chi2.ppf(0.999, df=d)) * sigma)
    return BenchmarkData(
        name="a3_8d_sep4_R6",
        title="Benchmark A3: 8D Separated 4-Mode Clusters (R=6.0)",
        data_dim=d,
        x_train=x_train,
        x_test=x_test,
        data_mean=mean,
        data_scale=scale,
        weights=weights,
        kind="gmm",
        centers=centers,
        sigma=sigma,
        ghost_radius_thresh=ghost_r,
        metadata={
            "R": R,
            "sigma": sigma,
            "R_over_sigma": round(R / sigma, 3),
            "n_modes": 4,
            "weights": weights.tolist(),
            "ghost_rule": f"dist_to_nearest_mode > sqrt(chi2_0.999(8))*sigma = {ghost_r:.3f}",
            "expected_real_ghost_rate": 0.001,
        },
    )


def load_benchmark_b(seed: int = 104) -> BenchmarkData:
    """16D high-dimensional bottleneck mixture, R = 5.0, 6 modes."""
    rng = np.random.default_rng(seed)
    d, R, sigma = 16, 5.0, 0.35
    centers = np.zeros((6, d), dtype=np.float32)
    centers[0, 0] = R
    centers[1, 0] = -R
    centers[2, 1] = R
    centers[3, 1] = -R
    centers[4, 2] = R
    centers[5, 2] = -R
    weights = np.array([0.25, 0.20, 0.18, 0.15, 0.12, 0.10], dtype=np.float64)
    x_train, _ = _sample_gmm(rng, 24000, centers, weights, sigma)
    x_test, _ = _sample_gmm(rng, 4000, centers, weights, sigma)
    mean = x_train.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.var(x_train - mean, axis=0))))
    ghost_r = float(np.sqrt(chi2.ppf(0.999, df=d)) * sigma)
    return BenchmarkData(
        name="b_16d_bottleneck6_R5",
        title="Benchmark B: 16D High-Dimensional 6-Mode Bottleneck Mixture (R=5.0)",
        data_dim=d,
        x_train=x_train,
        x_test=x_test,
        data_mean=mean,
        data_scale=scale,
        weights=weights,
        kind="gmm",
        centers=centers,
        sigma=sigma,
        ghost_radius_thresh=ghost_r,
        metadata={
            "R": R,
            "sigma": sigma,
            "R_over_sigma": round(R / sigma, 3),
            "n_modes": 6,
            "weights": weights.tolist(),
            "ghost_rule": f"dist_to_nearest_mode > sqrt(chi2_0.999(16))*sigma = {ghost_r:.3f}",
            "expected_real_ghost_rate": 0.001,
        },
    )


def load_benchmark_c(seed: int = 105) -> BenchmarkData:
    """Standardize the real 29,790 x 1024 vec DB PCA-12 cognitive manifold (raw float32, no vec0)."""
    if not HAS_SKLEARN:
        raise ImportError("scikit-learn is required for load_benchmark_c.")
    db_path = os.path.expanduser("~/.agent-core/storage/antigravity_vec.db")
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    meta_rows = dict(con.execute("SELECT key, value FROM vec_index_meta").fetchall())
    chunks = con.execute(
        "SELECT c.chunk_id, c.size, c.validity, v.vectors "
        "FROM vec_findings_chunks c "
        "JOIN vec_findings_vector_chunks00 v ON c.chunk_id = v.rowid "
        "ORDER BY c.chunk_id"
    ).fetchall()
    con.close()

    vecs = []
    for _cid, sz, val, raw in chunks:
        arr = np.frombuffer(raw, dtype=np.float32).reshape(sz, 1024)
        mask = np.unpackbits(np.frombuffer(val, dtype=np.uint8), bitorder="little")[:sz].astype(bool)
        vecs.append(arr[mask])
    X = np.vstack(vecs).astype(np.float32)
    assert X.shape[1] == 1024 and np.isfinite(X).all()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(X.shape[0])
    n_train = int(0.8 * X.shape[0])
    X_tr, X_te = X[perm[:n_train]], X[perm[n_train:]]

    pca = PCA(n_components=12, random_state=seed)
    Z_tr = pca.fit_transform(X_tr).astype(np.float32)
    Z_te = pca.transform(X_te).astype(np.float32)

    mean = Z_tr.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.var(Z_tr - mean, axis=0))))

    # 6-cluster cognitive partition fitted strictly on Z_tr
    km = MiniBatchKMeans(n_clusters=6, random_state=seed, n_init=10, batch_size=1024)
    km.fit(Z_tr)
    te_labels = km.predict(Z_te)
    counts = np.bincount(te_labels, minlength=6).astype(np.float64)
    weights = counts / counts.sum()

    # Non-parametric ghost-bridge detector: 15-NN distance to Z_tr exceeding 99th pct of real Z_te
    nn = NearestNeighbors(n_neighbors=15, algorithm="auto", n_jobs=-1).fit(Z_tr)
    d_te, _ = nn.kneighbors(Z_te)
    te_d15 = d_te[:, -1]
    nn_thresh = float(np.quantile(te_d15, 0.99))

    return BenchmarkData(
        name="c_real_vec_pca12",
        title="Benchmark C: Real 29,790x1024 antigravity_vec.db PCA-12 Cognitive Manifold",
        data_dim=12,
        x_train=Z_tr,
        x_test=Z_te,
        data_mean=mean,
        data_scale=scale,
        weights=weights,
        kind="real_vec",
        real_nn_thresh=nn_thresh,
        real_nn_index=nn,
        real_kmeans=km,
        metadata={
            "source_db": "~/.agent-core/storage/antigravity_vec.db",
            "total_vectors": int(X.shape[0]),
            "raw_dim": int(X.shape[1]),
            "pca_dim": 12,
            "pca_explained_variance_ratio_sum": round(float(pca.explained_variance_ratio_.sum()), 4),
            "n_train": int(Z_tr.shape[0]),
            "n_test": int(Z_te.shape[0]),
            "vec_index_meta": meta_rows,
            "vec_index_meta_note": "Raw float32 blobs are 1024-dim unit-normalized vectors read without vec0 extension; table metadata label all-MiniLM-L6-v2 is reported verbatim as stored in the DB.",
            "n_modes_kmeans": 6,
            "test_cluster_weights": [round(float(w), 4) for w in weights],
            "ghost_rule": f"15-NN dist to train > 99th pct of real held-out test ({nn_thresh:.4f})",
            "expected_real_ghost_rate": 0.01,
        },
    )


# ---------------------------------------------------------------------------
# Metrics: SW2, RBF-MMD, Ghost-Bridge Rate, Mode Balance KL
# ---------------------------------------------------------------------------


def compute_sw2(x: np.ndarray, y: np.ndarray, n_proj: int = 128, seed: int = 777) -> float:
    """Sliced Wasserstein-2 distance (exact 1D W2 averaged over random unit directions)."""
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    dirs = rng.normal(size=(n_proj, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    px = np.sort(x @ dirs.T, axis=0)
    py = np.sort(y @ dirs.T, axis=0)
    if px.shape[0] != py.shape[0]:
        q = np.linspace(0.0, 1.0, min(px.shape[0], py.shape[0]))
        px = np.quantile(px, q, axis=0)
        py = np.quantile(py, q, axis=0)
    w2_sq = np.mean((px - py) ** 2, axis=0)
    return float(np.mean(np.sqrt(np.maximum(w2_sq, 0.0))))


def compute_rbf_mmd(x: np.ndarray, y: np.ndarray, n_sub: int = 1000, seed: int = 778) -> float:
    """Unbiased multi-bandwidth RBF-MMD^2 averaged over median heuristic scales."""
    rng = np.random.default_rng(seed)
    ix = rng.choice(x.shape[0], size=min(n_sub, x.shape[0]), replace=False)
    iy = rng.choice(y.shape[0], size=min(n_sub, y.shape[0]), replace=False)
    xs, ys = x[ix].astype(np.float64), y[iy].astype(np.float64)
    dxx = cdist(xs, xs, "sqeuclidean")
    dyy = cdist(ys, ys, "sqeuclidean")
    dxy = cdist(xs, ys, "sqeuclidean")
    med = float(np.median(dxy[dxy > 0])) if np.any(dxy > 0) else 1.0
    mmd2_vals = []
    for mult in (0.5, 1.0, 2.0):
        gamma = 1.0 / max(2.0 * mult * med, 1e-8)
        kxx = np.exp(-gamma * dxx)
        kyy = np.exp(-gamma * dyy)
        kxy = np.exp(-gamma * dxy)
        n, m = xs.shape[0], ys.shape[0]
        np.fill_diagonal(kxx, 0.0)
        np.fill_diagonal(kyy, 0.0)
        mmd2 = kxx.sum() / (n * (n - 1)) + kyy.sum() / (m * (m - 1)) - 2.0 * kxy.mean()
        mmd2_vals.append(max(float(mmd2), 0.0))
    return float(np.mean(mmd2_vals))


def evaluate_samples(bench: BenchmarkData, x_gen_raw: np.ndarray, seed: int = 777) -> dict[str, float]:
    """Compute SW2, RBF-MMD, Ghost-Bridge Rate, and Mode Balance KL in raw coordinates."""
    # Guard against numerical blowup (e.g. Euler-Maruyama at very low NFE)
    finite_mask = np.isfinite(x_gen_raw).all(axis=1)
    finite_frac = float(finite_mask.mean())
    if finite_frac < 1.0:
        x_clean = np.nan_to_num(x_gen_raw, nan=0.0, posinf=50.0, neginf=-50.0)
    else:
        x_clean = x_gen_raw

    sw2 = compute_sw2(x_clean, bench.x_test, n_proj=128, seed=seed)
    mmd = compute_rbf_mmd(x_clean, bench.x_test, n_sub=1000, seed=seed + 1)

    if bench.kind == "gmm":
        assert bench.centers is not None and bench.ghost_radius_thresh is not None
        dists = cdist(x_clean, bench.centers)
        min_d = dists.min(axis=1)
        assign = dists.argmin(axis=1)
        ghost_mask = min_d > bench.ghost_radius_thresh
        ghost_rate = float(ghost_mask.mean())
        # Mode balance KL over valid (non-ghost) samples, with Laplace 1e-6 smoothing
        valid_assign = assign[~ghost_mask] if (~ghost_mask).any() else assign
        k = bench.centers.shape[0]
        emp = np.bincount(valid_assign, minlength=k).astype(np.float64) + 1e-6
        emp /= emp.sum()
        mode_kl = float(entropy(emp, bench.weights))
    elif bench.kind == "twin_rings":
        assert bench.ring_radii is not None and bench.ghost_radius_thresh is not None
        r1, r2 = bench.ring_radii
        radii = np.linalg.norm(x_clean, axis=1)
        d1 = np.abs(radii - r1)
        d2 = np.abs(radii - r2)
        ghost_mask = np.minimum(d1, d2) > bench.ghost_radius_thresh
        ghost_rate = float(ghost_mask.mean())
        # Also record annulus-gap ghost rate specifically
        assign = (d2 < d1).astype(np.int64)
        valid_assign = assign[~ghost_mask] if (~ghost_mask).any() else assign
        emp = np.bincount(valid_assign, minlength=2).astype(np.float64) + 1e-6
        emp /= emp.sum()
        mode_kl = float(entropy(emp, bench.weights))
    else:
        assert bench.real_nn_index is not None and bench.real_nn_thresh is not None and bench.real_kmeans is not None
        d_gen, _ = bench.real_nn_index.kneighbors(x_clean)
        ghost_rate = float((d_gen[:, -1] > bench.real_nn_thresh).mean())
        assign = bench.real_kmeans.predict(x_clean)
        emp = np.bincount(assign, minlength=len(bench.weights)).astype(np.float64) + 1e-6
        emp /= emp.sum()
        mode_kl = float(entropy(emp, bench.weights))

    return {
        "sw2": sw2,
        "rbf_mmd": mmd,
        "ghost_bridge_rate": ghost_rate,
        "mode_balance_kl": mode_kl,
        "finite_frac": finite_frac,
    }


def verify_neural_saddle_curvature(
    model: ScoreNet,
    bench: BenchmarkData,
    sched: VPSchedule,
    device: torch.device,
) -> dict[str, Any]:
    """Compare neural score Jacobian eigenvalues at the saddle x=0 against analytical truth (A1/A3/B)."""
    _require_torch()
    if bench.kind != "gmm":
        return {"applicable": False}
    x0 = torch.zeros((1, bench.data_dim), device=device, dtype=torch.float32, requires_grad=True)
    # Check at low noise t = 0.15 where saddle is sharply developed
    t_val = 0.15
    t = torch.tensor([[t_val]], device=device, dtype=torch.float32)
    a_t, s_t = sched.alpha_sigma(t)
    a_f, s_f = float(a_t.item()), float(s_t.item())
    s_vec = model.score(x0, t, sched)[0]
    jac_rows = []
    for j in range(bench.data_dim):
        grad_j = torch.autograd.grad(s_vec[j], x0, retain_graph=(j < bench.data_dim - 1))[0][0]
        jac_rows.append(grad_j.detach().cpu().numpy())
    J = np.stack(jac_rows, axis=0)
    J_sym = 0.5 * (J + J.T)
    eigs = np.linalg.eigvalsh(J_sym)
    lam_max_neural = float(eigs[-1])
    lam_min_neural = float(eigs[0])

    # Analytical curvature in normalized space at x=0 (for symmetric +/- R pairs)
    assert bench.sigma is not None and bench.centers is not None
    R_norm = float(np.linalg.norm(bench.centers[0]) / bench.data_scale)
    sig_norm = bench.sigma / bench.data_scale
    veff = (a_f * sig_norm) ** 2 + s_f ** 2
    # Exact analytical eigenvalue of -grad^2 V_t(0) along axis of +/- R pair for equal weights:
    # For k/2 orthogonal +/- R axes with equal weights, lambda_axis(0) = (a_t^2 R^2 / k_axes) / veff^2 - 1/veff
    k_axes = bench.centers.shape[0] // 2
    lam_max_analytic = ((a_f * R_norm) ** 2) / (k_axes * veff * veff) - 1.0 / veff
    return {
        "applicable": True,
        "t_eval": t_val,
        "alpha_t": round(a_f, 4),
        "sigma_t": round(s_f, 4),
        "neural_lambda_max_Js": round(lam_max_neural, 4),
        "neural_lambda_min_Js": round(lam_min_neural, 4),
        "neural_Ric_BE_min": round(-lam_max_neural, 4),
        "analytic_approx_lambda_max_Js": round(float(lam_max_analytic), 4),
        "negative_ric_detected_by_network": bool(lam_max_neural > 0.0),
    }

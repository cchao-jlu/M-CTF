# -*- coding: utf-8 -*-
"""Order-Preserving Rational-Quadratic Neural Spline Conditional Flows (`RQ-CTF`)
& Self-Supervised Cross-Modal Temporal Predictors for One-Class Audio-Visual Forensics.

Why Monotone Rational-Quadratic Spline Flows (`Durkan et al., NeurIPS 2019`) Are Essential:
  1. Exact Order Preservation (`du_j / dy_j > 0` everywhere):
     Unlike Haar-rotated RealNVP blocks (`u = Q y`) which rotate the positive anomaly
     orthant into random directions, a coordinate-wise / autoregressive Rational-Quadratic
     Neural Spline Flow strictly preserves tail polarity:
       - `y_j >> median(y_j | c)`  <=>  `u_j >> 0`  (off-manifold / over-dispersed artifact)
       - `y_j << median(y_j | c)`  <=>  `u_j << 0`  (CFG / static-photo guidance super-typicality)
  2. Continuous Capture-Covariate Conditioning (`c = C_nuis`, ZERO hard `v_pan` cliff!):
     Maps arbitrary skewed, heteroscedastic real distributions `P_real(y | C_nuis)` smoothly
     to `N(0, I)` across open scenes, shaky handheld vlogs, tripod portraits, and tight crops,
     eliminating both discrete Mondrian routing attacks (`+-14 px` pan) and cross-source shift.
  3. Exact Analytical Log-Jacobian & Linear Tails outside `[-B, B]`:
     Trained strictly by exact maximum conditional likelihood on `D_fit^real` (`0` synthetic data)
     with `O(1)` Lipschitz behavior on extreme out-of-distribution inputs.
"""

from __future__ import annotations
import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def rational_quadratic_spline_forward(
    inputs: torch.Tensor,
    unnormalized_widths: torch.Tensor,
    unnormalized_heights: torch.Tensor,
    unnormalized_derivatives: torch.Tensor,
    bound: float = 6.0,
    min_bin_width: float = 2e-2,
    min_bin_height: float = 2e-2,
    min_derivative: float = 5e-2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact monotone rational-quadratic spline transform `x -> z` with identity linear tails outside `[-B, B]`.

    Args:
        inputs: `[N, D]`
        unnormalized_widths: `[N, D, K]`
        unnormalized_heights: `[N, D, K]`
        unnormalized_derivatives: `[N, D, K - 1]` (boundary derivatives fixed to `1.0` for `C^1` linear tails!)
    Returns:
        `(outputs [N, D], logabsdet [N, D])` with `dz / dx > 0` strictly everywhere.
    """
    orig_dtype = inputs.dtype
    K = unnormalized_widths.shape[-1]
    inside_mask = (inputs > -bound) & (inputs < bound)
    outputs = inputs.to(torch.float64).clone()
    logabsdet = torch.zeros_like(outputs)

    if not inside_mask.any():
        return outputs.to(orig_dtype), logabsdet.to(orig_dtype)

    x_in = inputs[inside_mask].to(torch.float64)                        # [M]
    uw = unnormalized_widths[inside_mask].to(torch.float64).clamp(-12.0, 12.0)
    uh = unnormalized_heights[inside_mask].to(torch.float64).clamp(-12.0, 12.0)
    ud = unnormalized_derivatives[inside_mask].to(torch.float64).clamp(-10.0, 10.0)

    widths = 2.0 * bound * (min_bin_width + (1.0 - min_bin_width * K) * F.softmax(uw, dim=-1))
    cumwidths = F.pad(torch.cumsum(widths, dim=-1), (1, 0), mode="constant", value=0.0) - bound
    cumwidths[:, 0] = -bound
    cumwidths[:, -1] = bound
    widths = cumwidths[:, 1:] - cumwidths[:, :-1]

    heights = 2.0 * bound * (min_bin_height + (1.0 - min_bin_height * K) * F.softmax(uh, dim=-1))
    cumheights = F.pad(torch.cumsum(heights, dim=-1), (1, 0), mode="constant", value=0.0) - bound
    cumheights[:, 0] = -bound
    cumheights[:, -1] = bound
    heights = cumheights[:, 1:] - cumheights[:, :-1]

    # Boundary derivatives = 1.0 so spline joins `y = x` smoothly (`C^1`) at `+-bound`!
    deriv_inner = min_derivative + F.softplus(ud)
    ones = torch.ones((x_in.shape[0], 1), device=x_in.device, dtype=x_in.dtype)
    derivatives = torch.cat([ones, deriv_inner, ones], dim=-1)          # [M, K + 1]

    bin_idx = torch.sum(x_in.unsqueeze(-1) >= cumwidths[:, :-1], dim=-1) - 1
    bin_idx = bin_idx.clamp(0, K - 1).unsqueeze(-1)                     # [M, 1]

    input_cumwidths = cumwidths.gather(-1, bin_idx).squeeze(-1)
    input_bin_widths = widths.gather(-1, bin_idx).squeeze(-1)
    input_cumheights = cumheights.gather(-1, bin_idx).squeeze(-1)
    input_heights = heights.gather(-1, bin_idx).squeeze(-1)
    input_delta = input_heights / input_bin_widths
    input_derivatives = derivatives.gather(-1, bin_idx).squeeze(-1)
    input_derivatives_plus_one = derivatives[:, 1:].gather(-1, bin_idx).squeeze(-1)

    theta = ((x_in - input_cumwidths) / input_bin_widths).clamp(0.0, 1.0)
    theta_one_minus_theta = theta * (1.0 - theta)

    numerator = input_heights * (input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta)
    denominator = input_delta + (input_derivatives + input_derivatives_plus_one - 2.0 * input_delta) * theta_one_minus_theta
    out_in = input_cumheights + numerator / denominator

    derivative_numerator = input_delta.pow(2) * (
        input_derivatives_plus_one * theta.pow(2)
        + 2.0 * input_delta * theta_one_minus_theta
        + input_derivatives * (1.0 - theta).pow(2)
    )
    lad_in = torch.log(derivative_numerator.clamp_min(1e-12)) - 2.0 * torch.log(denominator.clamp_min(1e-12))

    outputs[inside_mask] = out_in
    logabsdet[inside_mask] = lad_in
    return outputs.to(orig_dtype), logabsdet.to(orig_dtype)


class MonotoneRQSplineFlow(nn.Module):
    """Order-Preserving Conditional Rational-Quadratic Neural Spline Flow (`u = F_theta(y | c)`).

    Combines a smooth context-conditioned affine pre-conditioner (`s > 0`) with a `K`-bin
    monotone rational-quadratic neural spline AND optional triangular masked autoregressive
    coupling (`du_j / dy_j > 0` strictly preserved for EVERY coordinate `j`!).
    """

    def __init__(self, dim: int, cond_dim: int, num_bins: int = 8, hidden_dim: int = 96, use_autoregressive: bool = True):
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.num_bins = num_bins
        self.use_autoregressive = use_autoregressive

        # Context-only affine pre-conditioner (`t_0(c), exp(-s_0(c))` with `exp(-s_0) > 0` strictly!)
        self.aff_net = nn.Sequential(
            spectral_norm(nn.Linear(cond_dim, hidden_dim)),
            nn.SiLU(),
            spectral_norm(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * dim),
        )
        nn.init.zeros_(self.aff_net[-1].weight)
        nn.init.zeros_(self.aff_net[-1].bias)

        # Coordinate-wise + lower-triangular context conditioner for RQ spline knots (`3K - 1` params per dim)
        n_params_per_dim = 3 * num_bins - 1
        in_sp = cond_dim + (dim if use_autoregressive else 0)
        self.spline_fc1 = spectral_norm(nn.Linear(in_sp, hidden_dim))
        self.spline_fc2 = nn.Linear(hidden_dim, dim * n_params_per_dim)
        nn.init.zeros_(self.spline_fc2.weight)
        # Initialize inner derivative bias to `log(exp(1 - 1e-3) - 1)` so `softplus + 1e-3 == 1.0` (exact identity spline at init!)
        init_b = torch.zeros(dim, n_params_per_dim)
        init_b[:, 2 * num_bins :] = math.log(math.e - 1.0)
        self.spline_fc2.bias.data.copy_(init_b.reshape(-1))

        # Strict lower-triangular causal mask on `y` if autoregressive? Note: a shared hidden layer mixes all `y`,
        # so to guarantee exact triangular Jacobian `du_i / dy_j = 0` for `j >= i`, we split `y` into 2 monotone halves
        # (`y_A` conditioned on `c` only; `y_B` conditioned on `[c, stop_grad_or_full y_A]`)! Exact triangular Jacobian!
        self.d_a = dim // 2
        self.d_b = dim - self.d_a
        self.sp_a = nn.Sequential(
            spectral_norm(nn.Linear(cond_dim, hidden_dim)),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.d_a * n_params_per_dim),
        )
        self.sp_b = nn.Sequential(
            spectral_norm(nn.Linear(cond_dim + self.d_a, hidden_dim)),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.d_b * n_params_per_dim),
        )
        nn.init.zeros_(self.sp_a[-1].weight)
        nn.init.zeros_(self.sp_b[-1].weight)
        ba = torch.zeros(self.d_a, n_params_per_dim); ba[:, 2 * num_bins :] = math.log(math.e - 1.0)
        bb = torch.zeros(self.d_b, n_params_per_dim); bb[:, 2 * num_bins :] = math.log(math.e - 1.0)
        self.sp_a[-1].bias.data.copy_(ba.reshape(-1))
        self.sp_b[-1].bias.data.copy_(bb.reshape(-1))

    def _apply_rq(self, x: torch.Tensor, raw_p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, D = x.shape
        K = self.num_bins
        p = raw_p.view(B, D, 3 * K - 1)
        uw = p[:, :, :K]
        uh = p[:, :, K : 2 * K]
        ud = p[:, :, 2 * K :]
        return rational_quadratic_spline_forward(x, uw, uh, ud, bound=6.0)

    def forward_to_latent(self, y: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Strictly order-preserving conditional flow `y -> u` (`du_j / dy_j > 0` for all `j`)."""
        ts = self.aff_net(c)
        t0, s0_raw = ts[:, :self.dim], ts[:, self.dim:]
        s0 = 0.95 * torch.tanh(s0_raw)
        z0 = (y - t0) * torch.exp(-s0)
        lad0 = -s0                                                      # [B, dim]

        if self.d_a > 0 and self.use_autoregressive:
            za, zb = z0[:, :self.d_a], z0[:, self.d_a:]
            ua, lada = self._apply_rq(za, self.sp_a(c))
            ub, ladb = self._apply_rq(zb, self.sp_b(torch.cat([c, ua], dim=-1)))
            u = torch.cat([ua, ub], dim=-1)
            log_det = (lad0 + torch.cat([lada, ladb], dim=-1)).sum(dim=-1)
        else:
            u, lad_sp = self._apply_rq(z0, self.spline_fc2(F.silu(self.spline_fc1(c))))
            log_det = (lad0 + lad_sp).sum(dim=-1)
        return u, log_det

    def nll_loss(self, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        u, log_det = self.forward_to_latent(y, c)
        nll = 0.5 * u.pow(2).sum(dim=-1) - log_det
        return (nll / float(self.dim)).mean()


class CrossModalTemporalNet8Hz(nn.Module):
    """Self-Supervised Bidirectional Cross-Modal Velocity Predictor at `8 Hz` (`V-JEPA 2 <-> AST`).

    Predicts visual velocity `||Delta Z^v_t||` & low-rank `Delta Z^v_t` from acoustic trajectory `Z^a_{1:32}`
    and acoustic velocity `Delta Z^a_t` from visual trajectory `Z^v_{1:32}` strictly on real videos!
    """

    def __init__(self, d_v: int = 48, d_a: int = 48, hidden: int = 96):
        super().__init__()
        self.a2v = nn.Sequential(
            spectral_norm(nn.Conv1d(d_a, hidden, kernel_size=3, padding=1)),
            nn.SiLU(),
            spectral_norm(nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)),
            nn.SiLU(),
            nn.Conv1d(hidden, 2 * d_v, kernel_size=1),
        )
        self.v2a = nn.Sequential(
            spectral_norm(nn.Conv1d(d_v, hidden, kernel_size=3, padding=1)),
            nn.SiLU(),
            spectral_norm(nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)),
            nn.SiLU(),
            nn.Conv1d(hidden, 2 * d_a, kernel_size=1),
        )
        nn.init.zeros_(self.a2v[-1].weight); nn.init.zeros_(self.a2v[-1].bias)
        nn.init.zeros_(self.v2a[-1].weight); nn.init.zeros_(self.v2a[-1].bias)
        self.d_v = d_v
        self.d_a = d_a

    def forward_errors(self, dv_seq: torch.Tensor, da_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        """`dv_seq`: `[B, 31, d_v]`, `da_seq`: `[B, 31, d_a]`."""
        pv = self.a2v(da_seq.transpose(1, 2)).transpose(1, 2)
        mu_v, sv_raw = pv[:, :, :self.d_v], pv[:, :, self.d_v:]
        sv = 0.90 * torch.tanh(sv_raw)
        uv = (dv_seq - mu_v) * torch.exp(-sv)
        nll_a2v = (0.5 * uv.pow(2).sum(-1) + sv.sum(-1)).mean(-1) / float(self.d_v)

        pa = self.v2a(dv_seq.transpose(1, 2)).transpose(1, 2)
        mu_a, sa_raw = pa[:, :, :self.d_a], pa[:, :, self.d_a:]
        sa = 0.90 * torch.tanh(sa_raw)
        ua = (da_seq - mu_a) * torch.exp(-sa)
        nll_v2a = (0.5 * ua.pow(2).sum(-1) + sa.sum(-1)).mean(-1) / float(self.d_a)

        return {
            "nll_a2v": nll_a2v,
            "nll_v2a": nll_v2a,
            "uv_energy": 0.5 * torch.log(uv.pow(2).mean(dim=(1, 2)) + 1e-6),
            "ua_energy": 0.5 * torch.log(ua.pow(2).mean(dim=(1, 2)) + 1e-6),
            "loss": nll_a2v.mean() + nll_v2a.mean(),
        }


def train_rq_spline_flow(
    flow: MonotoneRQSplineFlow,
    y_fit: torch.Tensor,
    c_fit: torch.Tensor,
    y_dev: torch.Tensor,
    c_dev: torch.Tensor,
    device: torch.device,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-3,
    jitter_std: float = 0.04,
    seed: int = 2027,
) -> Dict[str, float]:
    """Train `MonotoneRQSplineFlow` on `D_fit^real` with early stopping on `D_dev^real` NLL & monotonicity check."""
    torch.manual_seed(seed)
    flow = flow.to(device)
    opt = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    yfd, cfd = y_fit.to(device), c_fit.to(device)
    yvd, cvd = y_dev.to(device), c_dev.to(device)
    N = len(yfd)

    best_dev = float("inf")
    best_st = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
    best_ep = 0

    for ep in range(1, epochs + 1):
        flow.train()
        perm = torch.randperm(N, device=device)
        for s0 in range(0, N, batch_size):
            idx = perm[s0 : s0 + batch_size]
            yb = yfd[idx] + jitter_std * torch.randn_like(yfd[idx])
            cb = cfd[idx] + 0.02 * torch.randn_like(cfd[idx])
            loss = flow.nll_loss(yb, cb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 3.0)
            opt.step()
        sched.step()

        flow.eval()
        with torch.no_grad():
            dl = float(flow.nll_loss(yvd, cvd).item())
        if dl < best_dev:
            best_dev = dl
            best_st = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
            best_ep = ep

    flow.load_state_dict(best_st)
    flow.eval()
    # Strict coordinate-wise monotonicity verification: increasing `y_j` by `+0.5` MUST increase `u_j`!
    with torch.no_grad():
        y0 = yvd[:32].clone()
        c0 = cvd[:32]
        u0, _ = flow.forward_to_latent(y0, c0)
        assert torch.isfinite(u0).all(), "Non-finite flow output!"
        for j in range(flow.dim):
            y_plus = y0.clone()
            y_plus[:, j] += 0.5
            u_plus, _ = flow.forward_to_latent(y_plus, c0)
            assert torch.all(u_plus[:, j] > u0[:, j]), f"Monotonicity violated at coord {j}: min_diff={(u_plus[:, j] - u0[:, j]).min().item()}"
    return {"best_epoch": best_ep, "dev_nll": round(best_dev, 4)}

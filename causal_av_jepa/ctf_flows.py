# -*- coding: utf-8 -*-
"""Conditional Typicality Flows (`CTF`): Self-Conditioned Normalizing Flows &
Bidirectional Conformal Typicality Testing for One-Class Audio-Visual Forensics.

Core Mathematical Properties:
  1. Exact Bijective Conditional Normalizing Flows (`ConditionalCouplingFlow`):
     Maps cylindrical subspace + off-subspace coordinates `y` given scene/capture
     context `c` to pivotal Gaussian latents `u = f_theta(y | c) ~ N(0, I_d)` with
     exact tractable log-Jacobian `log |det df_theta(y|c)/dy|` and analytical inverse.
  2. Frame-Synchronized Temporal Articulatory Flow (`TemporalArticulatoryFlow25`):
     Models `25 Hz` (`T = 100`, `40 ms`) landmark-aligned lip-jaw kinematics conditioned
     on a dilated Temporal ConvNet (`TCN`) over `25 Hz` CMVN Mel formants and capture
     quality `c_qual` (pan/jitter/scale), achieving camera-pan invariance without hard
     `v_pan` regime routing while exposing guidance-contracted super-typicality.
  3. Wilson-Hilferty Pivotal Typicality Shell & Exact Finite-Sample Folded Conformal p-Values:
     Tests membership in the conditional typical shell `{u : |Z_WH(u)| <= tau}`, achieving
     minimax power against BOTH guidance-contracted super-typicality (`gamma < 1`, e.g.,
     static-photo diffusion avatars) and off-manifold dispersion (`gamma > 1` or `||delta|| > 0`).
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


@dataclass
class CylindricalSubspaceMap:
    """Orthogonal cylindrical decomposition `x -> [y_parallel (d), log_r_perp (1)]` fit on real data."""
    mean: torch.Tensor          # [D]
    basis: torch.Tensor         # [D, d]
    inv_scale: torch.Tensor     # [d]
    r_mu: float
    r_sd: float
    d_active: int

    @staticmethod
    @torch.no_grad()
    def fit(X: torch.Tensor, d_active: int = 64, shrinkage: float = 1e-2, device: Optional[torch.device] = None) -> "CylindricalSubspaceMap":
        if device is None:
            device = X.device
        Xf = X.to(device=device, dtype=torch.float32)
        N, D = Xf.shape
        d = min(d_active, N - 2, D - 1)
        mu = Xf.mean(dim=0)
        Xc = Xf - mu
        # Economy SVD on centered real training matrix
        _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        V_d = Vh[:d].T.contiguous()                                     # [D, d]
        eig_d = (S[:d] ** 2) / max(float(N - 1), 1.0)
        med_eig = float(torch.median(eig_d).item()) if eig_d.numel() > 0 else 1.0
        reg = shrinkage * max(med_eig, 1e-4)
        inv_scale = torch.rsqrt(eig_d + reg)                            # [d]

        proj = Xc @ V_d                                                 # [N, d]
        res_sq = (Xc.pow(2).sum(dim=-1) - proj.pow(2).sum(dim=-1)).clamp_min(1e-6)
        log_r = 0.5 * torch.log(res_sq)
        r_mu = float(log_r.mean().item())
        r_sd = float(log_r.std().clamp_min(1e-3).item())
        return CylindricalSubspaceMap(
            mean=mu.cpu(),
            basis=V_d.cpu(),
            inv_scale=inv_scale.cpu(),
            r_mu=r_mu,
            r_sd=r_sd,
            d_active=d,
        )

    @torch.no_grad()
    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """Map `X [N, D]` -> standardized cylindrical coordinates `Y [N, d + 1]`."""
        dev = X.device
        Xf = X.to(dtype=torch.float32)
        Xc = Xf - self.mean.to(dev)
        V_d = self.basis.to(dev)
        proj = Xc @ V_d
        y_par = proj * self.inv_scale.to(dev)
        res_sq = (Xc.pow(2).sum(dim=-1) - proj.pow(2).sum(dim=-1)).clamp_min(1e-6)
        y_perp = ((0.5 * torch.log(res_sq) - self.r_mu) / self.r_sd).unsqueeze(-1)
        # Ensure even dimension for clean 50/50 affine coupling splits if needed
        out = torch.cat([y_par, y_perp], dim=-1)
        return out


@dataclass
class ContextStandardizer:
    """Robust standardizer for conditioning vectors `C` fit strictly on `D_fit^real`."""
    mean: torch.Tensor
    std: torch.Tensor

    @staticmethod
    @torch.no_grad()
    def fit(C: torch.Tensor) -> "ContextStandardizer":
        Cf = torch.nan_to_num(C.float(), nan=0.0, posinf=0.0, neginf=0.0)
        mu = Cf.mean(dim=0)
        sd = Cf.std(dim=0).clamp_min(1e-3)
        return ContextStandardizer(mean=mu.cpu(), std=sd.cpu())

    @torch.no_grad()
    def transform(self, C: torch.Tensor) -> torch.Tensor:
        dev = C.device
        Cf = torch.nan_to_num(C.float(), nan=0.0, posinf=0.0, neginf=0.0)
        z = (Cf - self.mean.to(dev)) / self.std.to(dev)
        return z.clamp(-8.0, 8.0)


class SpectralCondMLP(nn.Module):
    """Lipschitz-bounded spectral-normalized conditioning MLP for affine coupling blocks."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 192, dropout: float = 0.08):
        super().__init__()
        self.fc1 = spectral_norm(nn.Linear(in_dim, hidden_dim))
        self.fc2 = spectral_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc_out = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(dropout)
        # Zero-initialize output layer so flow starts at exact identity `u = y`!
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc1(h))
        x = x + F.silu(self.drop(self.fc2(x)))
        return self.fc_out(x)


class ConditionalCouplingFlow(nn.Module):
    """Exact Bijective Conditional Normalizing Flow (`u = f_theta(y | c)`).

    Combines a base heteroscedastic context-conditioned diagonal location-scale block
    with `K` orthogonal-mixed affine coupling layers (RealNVP/Glow style).
    """

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        num_layers: int = 4,
        hidden_dim: int = 192,
        scale_bound_base: float = 1.15,
        scale_bound_coupling: float = 0.70,
        seed: int = 2027,
    ):
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.num_layers = num_layers
        self.scale_bound_base = scale_bound_base
        self.scale_bound_coupling = scale_bound_coupling

        self.d_a = dim // 2
        self.d_b = dim - self.d_a

        self.base_cond = SpectralCondMLP(cond_dim, 2 * dim, hidden_dim=hidden_dim)

        # Register fixed random orthogonal Haar matrices `Q_k in O(dim)` (`log|det Q_k| = 0`)
        g = torch.Generator()
        g.manual_seed(seed)
        q_list = []
        for _ in range(num_layers):
            mat = torch.randn(dim, dim, generator=g)
            q, r = torch.linalg.qr(mat)
            d_sign = torch.sign(torch.diag(r))
            d_sign[d_sign == 0] = 1.0
            q = q * d_sign.unsqueeze(0)
            q_list.append(q)
        self.register_buffer("orth_mats", torch.stack(q_list, dim=0))   # [K, dim, dim]

        self.coupling_nets = nn.ModuleList([
            SpectralCondMLP(self.d_a + cond_dim, 2 * self.d_b, hidden_dim=hidden_dim)
            for _ in range(num_layers)
        ])

    def forward_to_latent(self, y: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward diffeomorphism `y -> u` given `c`, returning `(u, log_det_J)`."""
        bt = self.base_cond(c)
        t0, s0_raw = bt[:, :self.dim], bt[:, self.dim:]
        s0 = self.scale_bound_base * torch.tanh(s0_raw)
        z = (y - t0) * torch.exp(-s0)
        log_det = -s0.sum(dim=-1)

        for k in range(self.num_layers):
            Q = self.orth_mats[k]
            z = z @ Q
            za, zb = z[:, :self.d_a], z[:, self.d_a:]
            st = self.coupling_nets[k](torch.cat([za, c], dim=-1))
            tk, sk_raw = st[:, :self.d_b], st[:, self.d_b:]
            sk = self.scale_bound_coupling * torch.tanh(sk_raw)
            zb = (zb - tk) * torch.exp(-sk)
            z = torch.cat([za, zb], dim=-1)
            log_det = log_det - sk.sum(dim=-1)

        return z, log_det

    def inverse_from_latent(self, u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Exact analytical inverse `u -> y` given `c` (verifies exact bijectivity)."""
        z = u
        for k in range(self.num_layers - 1, -1, -1):
            za, zb = z[:, :self.d_a], z[:, self.d_a:]
            st = self.coupling_nets[k](torch.cat([za, c], dim=-1))
            tk, sk_raw = st[:, :self.d_b], st[:, self.d_b:]
            sk = self.scale_bound_coupling * torch.tanh(sk_raw)
            zb = zb * torch.exp(sk) + tk
            z = torch.cat([za, zb], dim=-1)
            Q = self.orth_mats[k]
            z = z @ Q.T

        bt = self.base_cond(c)
        t0, s0_raw = bt[:, :self.dim], bt[:, self.dim:]
        s0 = self.scale_bound_base * torch.tanh(s0_raw)
        y = z * torch.exp(s0) + t0
        return y

    def nll_loss(self, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Exact per-dimension conditional negative log-likelihood (up to `0.5*log(2*pi)`)."""
        u, log_det = self.forward_to_latent(y, c)
        nll = 0.5 * u.pow(2).sum(dim=-1) - log_det
        return (nll / float(self.dim)).mean()


class DilatedAcousticTCN25(nn.Module):
    """Non-causal dilated Temporal ConvNet (`25 Hz`, `+-280 ms` context) over CMVN Mel formants."""

    def __init__(self, in_dim: int, qual_dim: int, hidden_dim: int = 112, out_dim: int = 48):
        super().__init__()
        self.conv_in = spectral_norm(nn.Conv1d(in_dim + qual_dim, hidden_dim, kernel_size=3, padding=1))
        self.conv_d2 = spectral_norm(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2))
        self.conv_d4 = spectral_norm(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=4, dilation=4))
        self.head = nn.Conv1d(hidden_dim, 2 * out_dim, kernel_size=1)
        self.out_dim = out_dim
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def encode_hidden(self, xa_seq: torch.Tensor, c_qual: torch.Tensor) -> torch.Tensor:
        """Encode `xa_seq [B, T, D_a]` + `c_qual [B, D_q]` -> `h [B, hidden_dim, T]`."""
        B, T, _ = xa_seq.shape
        cq = c_qual.unsqueeze(1).expand(B, T, -1)
        inp = torch.cat([xa_seq, cq], dim=-1).transpose(1, 2)           # [B, D_a + D_q, T]
        h = F.silu(self.conv_in(inp))
        h = h + F.silu(self.conv_d2(h))
        h = h + F.silu(self.conv_d4(h))
        return h

    def forward_innovations(self, yv_seq: torch.Tensor, xa_seq: torch.Tensor, c_qual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map `yv_seq [B, T, d_v]` -> standardized frame innovations `u_seq [B, T, d_v]`."""
        h = self.encode_hidden(xa_seq, c_qual)                          # [B, H, T]
        ms = self.head(h).transpose(1, 2)                               # [B, T, 2*d_v]
        mu, s_raw = ms[:, :, :self.out_dim], ms[:, :, self.out_dim:]
        s = 1.05 * torch.tanh(s_raw)
        u_seq = (yv_seq - mu) * torch.exp(-s)
        log_det_per_frame = -s.sum(dim=-1)                              # [B, T]
        h_pool = torch.cat([h.mean(dim=-1), h.std(dim=-1)], dim=-1)     # [B, 2*H]
        return u_seq, log_det_per_frame, h_pool


class TemporalArticulatoryFlow25(nn.Module):
    """Joint Frame-Synchronized TCN Innovation Model + Clip-Level Biomechanical Conditional Flow."""

    def __init__(self, frame_dim: int = 48, kin_dim: int = 65, aud_seq_dim: int = 192, qual_dim: int = 6, hidden_tcn: int = 96):
        super().__init__()
        self.tcn = DilatedAcousticTCN25(aud_seq_dim, qual_dim, hidden_dim=hidden_tcn, out_dim=frame_dim)
        self.kin_flow = ConditionalCouplingFlow(
            dim=kin_dim,
            cond_dim=2 * hidden_tcn + qual_dim,
            num_layers=4,
            hidden_dim=160,
            seed=202702,
        )
        self.frame_dim = frame_dim
        self.kin_dim = kin_dim

    def forward_all(self, yv_seq: torch.Tensor, y_kin: torch.Tensor, xa_seq: torch.Tensor, c_qual: torch.Tensor) -> Dict[str, torch.Tensor]:
        u_seq, ld_seq, h_pool = self.tcn.forward_innovations(yv_seq, xa_seq, c_qual)
        c_kin = torch.cat([h_pool, c_qual], dim=-1)
        u_kin, ld_kin = self.kin_flow.forward_to_latent(y_kin, c_kin)

        # Self-normalized temporal lag contrast against circularly rolled audio (`+-12, +-24` frames = `+-0.48s, +-0.96s`)
        e_aligned = u_seq.pow(2).mean(dim=(1, 2))
        e_shifts = []
        for shift in (-24, -12, 12, 24):
            xa_sh = torch.roll(xa_seq, shifts=shift, dims=1)
            u_sh, _, _ = self.tcn.forward_innovations(yv_seq, xa_sh, c_qual)
            e_shifts.append(u_sh.pow(2).mean(dim=(1, 2)))
        e_shift_mean = torch.stack(e_shifts, dim=0).mean(dim=0)
        lag_contrast = e_aligned - e_shift_mean                         # < 0 on real synced speech!

        nll_seq = (0.5 * u_seq.pow(2).sum(dim=-1) - ld_seq).mean(dim=-1) / float(self.frame_dim)
        nll_kin = (0.5 * u_kin.pow(2).sum(dim=-1) - ld_kin) / float(self.kin_dim)
        return {
            "u_seq": u_seq,
            "u_kin": u_kin,
            "lag_contrast": lag_contrast,
            "nll_seq": nll_seq,
            "nll_kin": nll_kin,
            "loss": nll_seq.mean() + nll_kin.mean(),
        }


# =============================================================================
# Pivotal Wilson-Hilferty Typicality Transform & Conformal p-Value Primitives
# =============================================================================
def wilson_hilferty_z(u_sq_mean: np.ndarray, dof: float) -> np.ndarray:
    """Exact Wilson-Hilferty cube-root normal approximation for `||u||^2 / d` (`chi^2_d / d -> N(0,1)`)."""
    r = np.maximum(np.asarray(u_sq_mean, dtype=np.float64), 1e-8)
    v = 2.0 / (9.0 * float(dof))
    return (np.power(r, 1.0 / 3.0) - (1.0 - v)) / math.sqrt(v)


def conformal_pvalue_upper(ref_scores: np.ndarray, query_scores: np.ndarray) -> np.ndarray:
    """Upper-tail conformal p-value `p^+(q) = (1 + #{i: R_i >= q}) / (n + 1)` (Bates et al., 2023)."""
    ref_sorted = np.sort(np.asarray(ref_scores, dtype=np.float64))
    n = len(ref_sorted)
    n_ge = n - np.searchsorted(ref_sorted, np.asarray(query_scores, dtype=np.float64), side="left")
    return (n_ge + 1.0) / (n + 1.0)


def conformal_pvalue_folded(ref_scores: np.ndarray, query_scores: np.ndarray) -> np.ndarray:
    """Exact finite-sample two-sided folded conformal typicality p-value `2 * min(p^+, p^-)`."""
    ref_sorted = np.sort(np.asarray(ref_scores, dtype=np.float64))
    q = np.asarray(query_scores, dtype=np.float64)
    n = len(ref_sorted)
    n_ge = n - np.searchsorted(ref_sorted, q, side="left")
    n_le = np.searchsorted(ref_sorted, q, side="right")
    p_hi = (n_ge + 1.0) / (n + 1.0)
    p_lo = (n_le + 1.0) / (n + 1.0)
    return np.minimum(1.0, 2.0 * np.minimum(p_hi, p_lo))


def pval_to_normal_z(p: np.ndarray) -> np.ndarray:
    u = torch.from_numpy(np.clip(1.0 - np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12))
    return torch.special.ndtri(u).numpy()


def train_conditional_flow(
    flow: ConditionalCouplingFlow,
    y_fit: torch.Tensor,
    c_fit: torch.Tensor,
    y_dev: torch.Tensor,
    c_dev: torch.Tensor,
    device: torch.device,
    epochs: int = 90,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-4,
    jitter_std: float = 0.05,
    seed: int = 2027,
) -> Dict[str, float]:
    """Train `ConditionalCouplingFlow` strictly on `D_fit^real` with early stopping on `D_dev^real` NLL."""
    torch.manual_seed(seed)
    flow = flow.to(device)
    opt = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    yf_d = y_fit.to(device)
    cf_d = c_fit.to(device)
    yd_d = y_dev.to(device)
    cd_d = c_dev.to(device)
    N = yf_d.shape[0]

    best_dev_nll = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
    best_ep = 0

    for ep in range(1, epochs + 1):
        flow.train()
        perm = torch.randperm(N, device=device)
        for s0 in range(0, N, batch_size):
            idx = perm[s0 : s0 + batch_size]
            yb = yf_d[idx] + jitter_std * torch.randn_like(yf_d[idx])
            cb = cf_d[idx] + 0.02 * torch.randn_like(cf_d[idx])
            loss = flow.nll_loss(yb, cb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 3.0)
            opt.step()
        sched.step()

        flow.eval()
        with torch.no_grad():
            dev_nll = float(flow.nll_loss(yd_d, cd_d).item())
        if dev_nll < best_dev_nll:
            best_dev_nll = dev_nll
            best_state = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
            best_ep = ep

    flow.load_state_dict(best_state)
    flow.eval()
    with torch.no_grad():
        fit_nll = float(flow.nll_loss(yf_d, cf_d).item())
        # Verify exact analytical invertibility!
        u_chk, _ = flow.forward_to_latent(yd_d[:32], cd_d[:32])
        y_rec = flow.inverse_from_latent(u_chk, cd_d[:32])
        inv_err = float((y_rec - yd_d[:32]).abs().max().item())
    assert inv_err < 1e-4, f"Flow invertibility check failed: max_err={inv_err}"
    return {"best_epoch": best_ep, "fit_nll": round(fit_nll, 4), "dev_nll": round(best_dev_nll, 4), "max_inv_err": inv_err}

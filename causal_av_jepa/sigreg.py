# -*- coding: utf-8 -*-
"""Sketched Isotropic Gaussian Regularization (SIGReg) in PyTorch.

Implements Cramér-Wold random 1D unit projections + Epps-Pulley univariate
normality test statistic (following LeWorldModel, arXiv:2603.19312, Eq. 2-3),
ensuring cross-modal projected latents converge to N(0, I) without collapse
and enabling calibrated Mahalanobis/Gaussian surprise scoring.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SIGRegLoss(nn.Module):
    """Epps-Pulley Sketched Isotropic Gaussian Regularizer.

    Given a batch of latent vectors Z of shape [N, D] (flattened across batch & valid
    time steps, N >= 32), projects Z onto M random unit directions U in R^{D x M}:
        H = Z @ U   ([N, M])
    and computes the integrated weighted squared deviation between the empirical
    characteristic function phi_hat(t) = (1/N) sum_j exp(i * t * h_j) and the
    standard normal characteristic function phi_0(t) = exp(-t^2 / 2).
    """

    def __init__(
        self,
        num_projections: int = 1024,
        num_quadrature_pts: int = 17,
        t_max: float = 3.0,
    ) -> None:
        super().__init__()
        self.num_projections = num_projections
        # Quadrature nodes on [0, t_max] (symmetric since |phi(t) - phi_0(t)|^2 is even)
        t_grid = torch.linspace(0.15, t_max, steps=num_quadrature_pts)
        dt = (t_max - 0.15) / max(1, num_quadrature_pts - 1)
        # Gaussian weight w(t) = exp(-t^2 / 2) * dt (Epps-Pulley weight)
        weights = torch.exp(-0.5 * t_grid.pow(2)) * dt
        phi_0 = torch.exp(-0.5 * t_grid.pow(2))
        self.register_buffer("t_grid", t_grid)        # [Q]
        self.register_buffer("weights", weights)      # [Q]
        self.register_buffer("phi_0", phi_0)          # [Q]

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute SIGReg(Z) for z of shape [..., D]."""
        orig_dtype = z.dtype
        z_flat = z.reshape(-1, z.shape[-1]).float()
        n_samples, dim = z_flat.shape
        if n_samples < 8:
            return torch.zeros((), device=z.device, dtype=orig_dtype)

        # Subsample if N is huge (e.g. > 4096 tokens) to keep O(N * M * Q) ultra-fast
        if n_samples > 4096:
            perm = torch.randperm(n_samples, device=z.device)[:4096]
            z_flat = z_flat[perm]
            n_samples = 4096

        # Sample M random unit vectors in R^D: [D, M]
        u = torch.randn(dim, self.num_projections, device=z.device, dtype=torch.float32)
        u = F.normalize(u, p=2.0, dim=0)

        # 1D projections: [N, M]
        h = z_flat @ u

        # Evaluate empirical characteristic function at quadrature nodes:
        # phase: [N, M, Q] -> mean over N -> [M, Q]
        t = self.t_grid.view(1, 1, -1)
        phase = h.unsqueeze(-1) * t
        ecf_real = torch.cos(phase).mean(dim=0)  # [M, Q]
        ecf_imag = torch.sin(phase).mean(dim=0)  # [M, Q]

        diff_sq = (ecf_real - self.phi_0.unsqueeze(0)).pow(2) + ecf_imag.pow(2)  # [M, Q]
        # Scale by N as in Epps-Pulley test statistic, average across M directions
        stat_per_proj = float(n_samples) * (diff_sq * self.weights.unsqueeze(0)).sum(dim=-1)
        return stat_per_proj.mean().to(orig_dtype)

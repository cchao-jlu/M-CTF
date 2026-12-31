#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core Mathematical & Conformal Calibration Primitives for M-CTF v5 (Pure-30).

Implements the de-engineered M-CTF v5 scoring and split-conformal calibration
operators analyzed in Sections 3-4 of the paper:
  1. Trajectory-conditional permutation-centered signed lag statistics (Eq. 3):
       c_pi = (||sum_t u_t||^2 - sum_t ||u_t||^2) / (d * T * (T - 1)),
       D_k  = (A_hat_k - c_pi) / (e + eps),   k in {1, 2}, eps = 1e-8.
  2. Closed-form ridge-whitened cross-modal Schur residuals (Eq. 5), eliminating
     neural spline heads on cross-modal Schur subspaces:
       r_m = b_m - Sigma_{ab}^T (Sigma_{aa} + lambda I)^{-1} a_m.
  3. Parameter-free upper-tail and two-sided folded softplus penalties (Eq. 6)
     and three-path {O, F, T} family-averaged log-mean-exp pooling (Eq. 7).
  4. Static 2D framing kernel localization (Eq. 8, Proposition 4.1), motion-free
     geometric face-gated positive-part Cauchy fusion (Eq. 10), and disjoint
     outer split-conformal offline and Excess Order streaming cutoffs (Eq. 11,
     Theorem 4.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Standard normal upper quartile q_{3/4} = Phi^{-1}(3/4)
Q_NORMAL_75 = 0.6744897501960817


def softplus_stable(v: np.ndarray) -> np.ndarray:
    """Numerically stable softplus sp(v) = log(1 + exp(v))."""
    x = np.asarray(v, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def tail_penalty(v: np.ndarray, mode: str = "upper") -> np.ndarray:
    """Parameter-free upper-tail and two-sided folded penalties (Eq. 6)."""
    x = np.asarray(v, dtype=np.float64)
    if mode == "upper":
        return softplus_stable(x)
    if mode == "two_sided":
        return softplus_stable(np.abs(x) - Q_NORMAL_75)
    raise ValueError(f"Unsupported tail mode: {mode!r}")


def permutation_centered_signed_lags(
    u: np.ndarray,
    lags: Sequence[int] = (1, 2),
    eps: float = 1e-8,
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Closed-form trajectory-permutation-centered signed lag statistics (Eq. 3).

    Args:
        u: Whitened innovation sequence of shape (..., T, d) with T > max(lags).
        lags: Short lag indices k (default (1, 2)).
        eps: Denominator stabilizer (default 1e-8).

    Returns:
        d_k: Dict mapping each lag k to D_k of shape (...).
        c_pi: Exact conditional permutation expectation E_pi[A_hat_k | u_{1:T}].
        e_mean: Mean per-coordinate single-step energy e = (1 / (d * T)) sum ||u_t||^2.
    """
    arr = np.asarray(u, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected u with shape (..., T, d), got {arr.shape}")
    t_steps, dim = arr.shape[-2], arr.shape[-1]
    if t_steps <= max(lags):
        raise ValueError(f"Sequence length T={t_steps} must exceed max(lags)={max(lags)}")

    sum_sq_norms = np.sum(arr * arr, axis=(-2, -1))
    sum_vec = np.sum(arr, axis=-2)
    sq_norm_sum = np.sum(sum_vec * sum_vec, axis=-1)

    e_mean = sum_sq_norms / float(dim * t_steps)
    c_pi = (sq_norm_sum - sum_sq_norms) / float(dim * t_steps * (t_steps - 1))

    d_k: dict[int, np.ndarray] = {}
    for k in lags:
        a_hat_k = np.sum(arr[..., k:, :] * arr[..., :-k, :], axis=(-2, -1)) / float(
            dim * (t_steps - k)
        )
        d_k[int(k)] = (a_hat_k - c_pi) / (e_mean + eps)
    return d_k, c_pi, e_mean


@dataclass(frozen=True)
class ClosedFormSchurModel:
    """Authentic-fitted closed-form ridge-whitened cross-modal Schur model (Eq. 5)."""

    mean_a: np.ndarray
    mean_b: np.ndarray
    weight_ab: np.ndarray
    eigvecs_r: np.ndarray
    eigvals_r: np.ndarray
    eigvals_b: np.ndarray
    rank_principal: int
    ridge: float

    @classmethod
    def fit_authentic(
        cls,
        a_fit: np.ndarray,
        b_fit: np.ndarray,
        ridge: float = 1e-2,
        rank_principal: int = 16,
    ) -> "ClosedFormSchurModel":
        """Fit cross-modal ridge predictor and residual Schur spectrum on D_fit."""
        a = np.asarray(a_fit, dtype=np.float64)
        b = np.asarray(b_fit, dtype=np.float64)
        n = a.shape[0]
        if n < 2 or b.shape[0] != n:
            raise ValueError("a_fit and b_fit must share sample count n >= 2.")

        mean_a = np.mean(a, axis=0)
        mean_b = np.mean(b, axis=0)
        ac = a - mean_a
        bc = b - mean_b

        denom = float(n - 1)
        sigma_aa = (ac.T @ ac) / denom
        sigma_ab = (ac.T @ bc) / denom
        weight_ab = np.linalg.solve(sigma_aa + ridge * np.eye(ac.shape[1]), sigma_ab)

        res = bc - ac @ weight_ab
        sigma_rr = (res.T @ res) / denom
        eigvals_r, eigvecs_r = np.linalg.eigh(sigma_rr)
        order = np.argsort(eigvals_r)[::-1]
        eigvals_r = np.maximum(eigvals_r[order], 0.0) + ridge
        eigvecs_r = eigvecs_r[:, order]

        sigma_bb = (bc.T @ bc) / denom
        eigvals_b = np.maximum(np.linalg.eigvalsh(sigma_bb)[::-1], 0.0) + ridge
        r_p = min(max(1, rank_principal), bc.shape[1] - 1) if bc.shape[1] > 1 else 1
        return cls(
            mean_a=mean_a,
            mean_b=mean_b,
            weight_ab=weight_ab,
            eigvecs_r=eigvecs_r,
            eigvals_r=eigvals_r,
            eigvals_b=eigvals_b,
            rank_principal=r_p,
            ridge=ridge,
        )

    def score(self, a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> dict[str, np.ndarray]:
        """Compute closed-form principal/orthogonal log energies, cosine error, and gap."""
        ac = np.asarray(a, dtype=np.float64) - self.mean_a
        bc = np.asarray(b, dtype=np.float64) - self.mean_b
        b_hat = ac @ self.weight_ab
        res = bc - b_hat

        proj = res @ self.eigvecs_r
        w_sq = (proj * proj) / self.eigvals_r
        r_p = self.rank_principal
        e_prin = np.log(np.mean(w_sq[..., :r_p], axis=-1) + eps)
        e_orth = (
            np.log(np.mean(w_sq[..., r_p:], axis=-1) + eps)
            if w_sq.shape[-1] > r_p
            else e_prin
        )
        e_cond = np.log(np.mean(w_sq, axis=-1) + eps)
        e_marg = np.log(np.mean((bc * bc), axis=-1) / float(np.mean(self.eigvals_b)) + eps)

        cos_sim = np.sum(bc * b_hat, axis=-1) / (
            np.linalg.norm(bc, axis=-1) * np.linalg.norm(b_hat, axis=-1) + eps
        )
        return {
            "residual": res,
            "log_energy_principal": e_prin,
            "log_energy_orthogonal": e_orth,
            "cosine_error": 1.0 - cos_sim,
            "cond_minus_marg_gap": e_cond - e_marg,
        }


def three_path_lme_pooling(family_z: np.ndarray) -> np.ndarray:
    """Log-mean-exp pooling across standardized family scores z_{b,j} (Eq. 7)."""
    z = np.asarray(family_z, dtype=np.float64)
    z_max = np.max(z, axis=-1, keepdims=True)
    return np.squeeze(z_max, axis=-1) + np.log(np.mean(np.exp(z - z_max), axis=-1))


def localized_2d_conformal_pvalues(
    ref_coords: np.ndarray,
    ref_scores: np.ndarray,
    query_coords: np.ndarray,
    query_scores: np.ndarray,
    k_nn: int = 35,
    h_min: float = 0.25,
    lambda_ctx: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive 2D framing-localized conformal ranks p_b(x) (Eq. 8, Proposition 4.1)."""
    c_ref = np.asarray(ref_coords, dtype=np.float64).copy()
    c_qry = np.asarray(query_coords, dtype=np.float64).copy()
    s_ref = np.asarray(ref_scores, dtype=np.float64)
    s_qry = np.asarray(query_scores, dtype=np.float64)

    scale_vec = np.array([1.0, float(lambda_ctx)], dtype=np.float64)
    c_ref *= scale_vec
    c_qry *= scale_vec

    diff = c_qry[:, None, :] - c_ref[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    k_eff = min(max(1, k_nn), c_ref.shape[0])
    kth_dist = np.sqrt(np.partition(dist_sq, k_eff - 1, axis=1)[:, k_eff - 1])
    bandwidth = np.maximum(kth_dist, h_min)

    weights = np.exp(-0.5 * dist_sq / (bandwidth[:, None] ** 2))
    w_tot = np.sum(weights, axis=1)
    ge_mask = (s_ref[None, :] >= s_qry[:, None]).astype(np.float64)
    u_above = np.sum(weights * ge_mask, axis=1)
    p_vals = (1.0 + u_above) / (1.0 + w_tot)
    return p_vals, w_tot


def positive_part_cauchy(p: np.ndarray, p_floor: float = 1e-12) -> np.ndarray:
    """Positive-part Cauchy transform H(p) = cot(pi * p) * I{p < 1/2}."""
    pv = np.clip(np.asarray(p, dtype=np.float64), p_floor, 1.0)
    out = np.zeros_like(pv)
    active = pv < 0.5
    out[active] = 1.0 / np.tan(math.pi * pv[active])
    return out


def gated_positive_cauchy_fusion(
    p_open: np.ndarray,
    p_face: np.ndarray,
    p_temp: np.ndarray,
    gate: np.ndarray,
) -> np.ndarray:
    """Motion-free geometric face-gated Cauchy fusion (Eq. 10)."""
    g = np.clip(np.asarray(gate, dtype=np.float64), 0.0, 1.0)
    h_o = positive_part_cauchy(p_open)
    h_f = positive_part_cauchy(p_face)
    h_t = positive_part_cauchy(p_temp)
    return (h_o + g * (h_f + h_t)) / (1.0 + 2.0 * g)


def split_conformal_upper_quantile(cal_scores: np.ndarray, alpha: float = 0.05) -> float:
    """Exact finite-sample split-conformal order-statistic cutoff."""
    s = np.sort(np.asarray(cal_scores, dtype=np.float64).ravel())
    n = s.size
    k_star = math.ceil((1.0 - alpha) * (n + 1))
    if k_star > n:
        return float("inf")
    return float(s[max(0, k_star - 1)])


def excess_order_streaming_cutoff(
    cal_prefix_scores: np.ndarray,
    cal_tau_base: np.ndarray,
    alpha: float = 0.05,
) -> float:
    """Finite-horizon Excess Order conformal offset delta_hat_M (Eq. 11, Theorem 4.2)."""
    scores = np.asarray(cal_prefix_scores, dtype=np.float64)
    base = np.asarray(cal_tau_base, dtype=np.float64)
    excess = np.max(scores - base, axis=-1)
    return split_conformal_upper_quantile(excess, alpha=alpha)

# -*- coding: utf-8 -*-
"""SP-CTF v2: Zero-Magic-Weight Stratified Pan-Free Conformal Typicality Flow.

Exact 1:1 implementation matching §3, §4, and Appendix C of the ICML 2027 manuscript:
  - 100% real-only training (zero synthetic clips, zero synthetic-tuned weights).
  - Unified 7-D coordinate-wise pan-free Monotone RQ-Spline Flow u = F_theta(y | c)
    with pan-free context c = (rho, log(rho + 1e-3), g_talk) and 2-fold OOF targets.
  - Standard softplus sp(x) = log(1 + exp(x)) (beta = 1.0) and unit-symmetry
    asymmetric dead-zone psi_kappa(u) = sp(u) + sp(-u - kappa) with ONE universal
    scalar kappa = 1.5:
      * Kinematic regularity coordinates (log r_k, log m_k, nyq_jit, d_vel): psi_kappa(u)
      * Deficit / turning-curvature coordinates (-shrp_open, c_curv, d_curv): sp(u)
  - Equal-weight L1 arithmetic means across all channels and active pillars (zero
    feature weights, zero block weights, zero pillar weights):
      * R=0 (Open Scene):    S_0(x) = (T(x) + A_open(x)) / 2
      * R=1 (Portrait):      S_1(x) = M_face(x)
      * R=2 (Tight Crop):    S_2(x) = (M_face(x) + A_face(x)) / 2
  - Exact environment-weighted Mondrian conformal p-values (Theorem 3.2) mapped to
    normal scores Z(x) = Phi^{-1}(1 - p(x)), flagging Z(x) > Phi^{-1}(1 - alpha).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from causal_av_jepa.ctf_flows import ContextStandardizer, pval_to_normal_z
from causal_av_jepa.rq_spline_ctf import MonotoneRQSplineFlow, train_rq_spline_flow


TAU_NORMAL_95: float = 1.6448536269514722


@dataclass
class SPCTFv2Config:
    """Minimal, zero-magic-weight configuration for SP-CTF v2."""
    kappa: float = 1.5
    alpha: float = 0.05
    # Pure-real routing quantiles fitted on TalkVid fit pool
    q_area: float = 0.15
    q_med: float = 0.88
    q_crop: float = 0.998
    q_vpan: float = 0.85
    q_vp99: float = 0.990
    gt_route_min: float = 0.50
    gt_fit_min: float = 0.45
    # Subspace dimensions (fixed from real PCA explained variance)
    k_hm: Tuple[int, int, int] = (128, 96, 64)
    k_op: Tuple[int, int, int] = (176, 120, 88)
    k_pa: int = 48
    k_clap: int = 160
    k_vkin: int = 96
    ridge_lam_all: float = 12.0
    ridge_lam_face: float = 8.0
    # Monotone RQ-spline flow hyperparameters
    flow_bins: int = 8
    flow_hidden: int = 64
    flow_epochs: int = 100
    flow_lr: float = 1.2e-3
    flow_wd: float = 2e-3
    flow_seed: int = 202820
    oof_seed: int = 202753
    # Disjoint Rank-Gauss standardization split (strictly independent of conformal pool)
    std_frac: float = 0.10
    std_seed: int = 202788
    # Theorem 3.2 target environment weights per stratum
    pi_r0: Tuple[float, float] = (0.40, 0.60)  # (HarmonySet, VGGSound)
    pi_r1: Tuple[float, float] = (0.08, 0.92)  # (Wild HM+VG, TalkVid)
    pi_r2: Tuple[float, float] = (0.40, 0.60)  # (LAV-DF, Multi-CRF TightCrop)


def softplus_unit(x: np.ndarray) -> np.ndarray:
    """Numerically stable standard softplus log(1 + exp(x)) (beta = 1.0)."""
    x = np.asarray(x, dtype=np.float64)
    return np.logaddexp(0.0, x)


def deadzone_unit(u: np.ndarray, kappa: float = 1.5) -> np.ndarray:
    """Unit-symmetry asymmetric dead-zone shell psi_kappa(u) = sp(u) + sp(-u - kappa)."""
    return softplus_unit(u) + softplus_unit(-u - kappa)


def rank_gauss_1s(cal: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Mid-rank Van der Waerden normal score (Conover & Iman, 1981) with unit-slope tail continuation."""
    ref_s = np.sort(np.asarray(cal, dtype=np.float64))
    qv = np.asarray(q, dtype=np.float64)
    n = len(ref_s)
    r_lo = np.searchsorted(ref_s, qv, side="left")
    r_hi = np.searchsorted(ref_s, qv, side="right")
    ranks = 0.5 * (r_lo + r_hi)
    u = np.clip((ranks + 0.5) / (n + 1.0), 1.0 / (2.0 * n + 2.0), 1.0 - 1.0 / (2.0 * n + 2.0))
    z = torch.special.ndtri(torch.from_numpy(u)).numpy()
    q50 = float(np.median(ref_s))
    q95 = float(np.quantile(ref_s, 0.95))
    scale = max((q95 - q50) / TAU_NORMAL_95, 1e-6)
    z_lin = (qv - q50) / scale
    return np.clip(np.where(z > TAU_NORMAL_95, np.maximum(TAU_NORMAL_95, z_lin), z), -4.5, 8.0)


def rank_gauss_2s(cal: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Two-sided median-centered rank-to-Gaussian transform against real calibration reference."""
    c = np.asarray(cal, dtype=np.float64)
    med = float(np.median(c))
    return rank_gauss_1s(np.abs(c - med), np.abs(np.asarray(q, dtype=np.float64) - med))


def weighted_conformal_pval_upper(s_cal: np.ndarray, w_cal: np.ndarray, s_q: np.ndarray) -> np.ndarray:
    """Exact environment-weighted conformal upper-tail p-value (Theorem 3.2)."""
    w = np.asarray(w_cal, dtype=np.float64)
    w = w / np.maximum(w.mean(), 1e-8)
    denom = float(w.sum()) + 1.0
    order = np.argsort(s_cal)
    rs = np.asarray(s_cal, dtype=np.float64)[order]
    ws = w[order]
    suff_w = np.concatenate([np.cumsum(ws[::-1])[::-1], [0.0]])
    idx = np.searchsorted(rs, np.asarray(s_q, dtype=np.float64), side="left")
    return np.clip((1.0 + suff_w[idx]) / denom, 1.0 / (denom + 1.0), 1.0 - 1.0 / (denom + 1.0))


def hoeffding_slack_pct(counts: List[int], pis: List[float], alpha: float = 0.05) -> float:
    """Theorem 3.2 closed-form Hoeffding upper bound on excess FPR (percentage points)."""
    n = sum(counts)
    sw2 = sum((p ** 2) / max(c, 1) for p, c in zip(pis, counts))
    return max(0.0, math.sqrt(math.pi / 8.0 * sw2) - (1.0 - alpha) / max(n, 1)) * 100.0


def _binom_pmf_matrix(ks: np.ndarray, n: int, ps: np.ndarray, log_comb: np.ndarray) -> np.ndarray:
    """Vectorized Binomial(n, p) PMF for ks (K,) and ps (L,) -> shape (L, K)."""
    L, K = len(ps), len(ks)
    out = np.zeros((L, K), dtype=np.float64)
    z0 = ps <= 0.0
    z1 = ps >= 1.0
    mid = (~z0) & (~z1)
    if np.any(z0):
        out[z0, 0] = 1.0
    if np.any(z1) and ks[-1] == n:
        out[z1, -1] = 1.0
    if np.any(mid):
        pm = ps[mid][:, None]
        out[mid] = np.exp(log_comb[None, :] + ks[None, :] * np.log(pm) + (n - ks[None, :]) * np.log1p(-pm))
    return out


def exact_variational_slack_pct(
    n1: int, n2: int, pi1: float, pi2: float, alpha: float = 0.05, grid_g: int = 4000, grid_l: int = 250
) -> float:
    """
    Provably valid, zero-discretization-gap upper bound on Theorem 3.2 variational
    excess-FPR slack Delta(alpha) (%) via coordinatewise binomial stochastic monotonicity:
      1. Left-endpoint Riemann upper sum over M=grid_g uniform u-intervals [u_i, u_{i+1}].
      2. Lower-left bounding corner H(q1, q2) <= H(a_l, max(0, (u_i - pi1*b_l)/pi2))
         over L=grid_l uniform q1-subintervals [a_l, b_l] covering the feasible line segment.
    """
    n = n1 + n2
    tau = alpha - (1.0 - alpha) / n
    w1, w2 = pi1 / n1, pi2 / n2
    max_k1 = min(n1, int(math.floor((tau + 1e-12) / w1)))
    max_k2 = min(n2, int(math.floor((tau + 1e-12) / w2)))
    k1 = np.arange(max_k1 + 1)
    k2 = np.arange(max_k2 + 1)
    lg1 = np.array(
        [math.lgamma(n1 + 1) - math.lgamma(int(k) + 1) - math.lgamma(n1 - int(k) + 1) for k in k1],
        dtype=np.float64,
    )
    lg2 = np.array(
        [math.lgamma(n2 + 1) - math.lgamma(int(k) + 1) - math.lgamma(n2 - int(k) + 1) for k in k2],
        dtype=np.float64,
    )
    k2_lim = np.minimum(max_k2, np.floor((tau + 1e-12 - w1 * k1) / w2).astype(np.int64))
    us = np.linspace(0.0, 1.0, grid_g + 1)
    total = 0.0
    for i in range(grid_g):
        u = float(us[i])
        lo = max(0.0, (u - pi2) / pi1)
        hi = min(1.0, u / pi1)
        if hi <= lo + 1e-15:
            q1_a = np.array([lo], dtype=np.float64)
            q2_c = np.array([max(0.0, min(1.0, (u - pi1 * lo) / pi2))], dtype=np.float64)
        else:
            edges = np.linspace(lo, hi, grid_l + 1)
            q1_a = edges[:-1]
            q1_b = edges[1:]
            q2_c = np.clip((u - pi1 * q1_b) / pi2, 0.0, 1.0)
        p1 = _binom_pmf_matrix(k1, n1, q1_a, lg1)
        p2 = _binom_pmf_matrix(k2, n2, q2_c, lg2)
        cdf2 = np.cumsum(p2, axis=1)[:, k2_lim]
        total += float(np.max(np.sum(p1 * cdf2, axis=1))) / grid_g
    return max(0.0, total - alpha) * 100.0


def _fit_pca(X: torch.Tensor, k: int, dev: torch.device) -> Dict[str, torch.Tensor]:
    Xf = X.to(dev, dtype=torch.float32)
    mu = Xf.mean(dim=0, keepdim=True)
    sd = Xf.std(dim=0, keepdim=True) + 1e-4
    Zf = (Xf - mu) / sd
    _, S, Vh = torch.linalg.svd(Zf, full_matrices=False)
    k_eff = min(k, Vh.shape[0], max(16, Xf.shape[0] // 4))
    Vk = Vh[:k_eff].T.contiguous()
    eig = (S[:k_eff] ** 2) / float(max(Zf.shape[0] - 1, 1)) + 0.05
    return {"mu": mu.cpu(), "sd": sd.cpu(), "Vk": Vk.cpu(), "eig": eig.cpu()}


@torch.no_grad()
def _eval_pca(m: Dict[str, torch.Tensor], X: torch.Tensor, dev: torch.device, bs: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    mu, sd, Vk, eig = m["mu"].to(dev), m["sd"].to(dev), m["Vk"].to(dev), m["eig"].to(dev)
    res_l, mah_l = [], []
    for i in range(0, X.shape[0], bs):
        Z = (X[i : i + bs].to(dev, dtype=torch.float32) - mu) / sd
        p = Z @ Vk
        res = (Z - p @ Vk.T).pow(2).mean(dim=-1)
        mah = ((p ** 2) / eig.unsqueeze(0)).mean(dim=-1)
        res_l.append(res.cpu().numpy())
        mah_l.append(mah.cpu().numpy())
    return np.concatenate(res_l, axis=0).astype(np.float32), np.concatenate(mah_l, axis=0).astype(np.float32)


def _fit_whitener(X: torch.Tensor, k: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Xf = X.to(dev, dtype=torch.float32)
    mu = Xf.mean(dim=0, keepdim=True)
    sd = Xf.std(dim=0, keepdim=True) + 1e-4
    Z = (Xf - mu) / sd
    _, S, Vh = torch.linalg.svd(Z, full_matrices=False)
    ke = min(k, Vh.shape[0])
    eig_sqrt = torch.sqrt((S[:ke] ** 2) / float(max(Z.shape[0] - 1, 1)) + 0.05)
    proj = (Vh[:ke].T / eig_sqrt.unsqueeze(0)).contiguous()
    return mu.squeeze(0).cpu(), sd.squeeze(0).cpu(), proj.cpu()


def _apply_whitener(X: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, proj: torch.Tensor, dev: torch.device) -> torch.Tensor:
    return (((X.to(dev, dtype=torch.float32) - mu.to(dev)) / sd.to(dev)) @ proj.to(dev)).cpu()


def _fit_ridge(X: torch.Tensor, Y: torch.Tensor, dev: torch.device, lam: float) -> torch.Tensor:
    Xn = torch.nn.functional.normalize(torch.nan_to_num(X.float()), dim=-1).to(dev)
    Yn = torch.nn.functional.normalize(torch.nan_to_num(Y.float()), dim=-1).to(dev)
    return torch.linalg.solve(Xn.T @ Xn + lam * torch.eye(Xn.shape[1], device=dev), Xn.T @ Yn).cpu()


@torch.no_grad()
def _eval_ridge_cos(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor, dev: torch.device) -> np.ndarray:
    Xn = torch.nn.functional.normalize(torch.nan_to_num(X.float()), dim=-1).to(dev)
    Yn = torch.nn.functional.normalize(torch.nan_to_num(Y.float()), dim=-1).to(dev)
    pred = torch.nn.functional.normalize(Xn @ W.to(dev, dtype=torch.float32), dim=-1)
    return (1.0 - (pred * Yn).sum(dim=-1)).cpu().numpy().astype(np.float32)


def _fit_norm_dec6(pk_st: Dict, pk_dy: Dict, dev: torch.device, k_m: int, k_w: int, k_j: int) -> Dict:
    """Fit 6 L2-normalized decoupled AV trajectory PCA subspaces (3 static + 3 dynamic)."""
    vm = torch.nn.functional.normalize(pk_st["vm"].float(), dim=-1)
    am = torch.nn.functional.normalize(pk_st["am"].float(), dim=-1)
    mv0, sv0, Pv0 = _fit_whitener(vm, k_w, dev)
    ma0, sa0, Pa0 = _fit_whitener(am, k_w, dev)
    js = torch.cat([_apply_whitener(vm, mv0, sv0, Pv0, dev), _apply_whitener(am, ma0, sa0, Pa0, dev)], dim=-1)

    vd = torch.nn.functional.normalize(pk_dy["vd"].float(), dim=-1)
    ad = torch.nn.functional.normalize(pk_dy["ad"].float(), dim=-1)
    mvd, svd, Pvd = _fit_whitener(vd, k_w, dev)
    mad, sad, Pad = _fit_whitener(ad, k_w, dev)
    jd = torch.cat([_apply_whitener(vd, mvd, svd, Pvd, dev), _apply_whitener(ad, mad, sad, Pad, dev)], dim=-1)
    return {
        "p_vm": _fit_pca(vm, k_m, dev), "p_am": _fit_pca(am, k_m, dev), "p_js": _fit_pca(js, k_j, dev),
        "w_vm": (mv0, sv0, Pv0), "w_am": (ma0, sa0, Pa0),
        "p_vd": _fit_pca(vd, k_m, dev), "p_ad": _fit_pca(ad, k_m, dev), "p_jd": _fit_pca(jd, k_j, dev),
        "w_vd": (mvd, svd, Pvd), "w_ad": (mad, sad, Pad),
    }


def _eval_norm_dec6(mod: Dict, pk: Dict, dev: torch.device) -> List[Tuple[np.ndarray, np.ndarray]]:
    vm = torch.nn.functional.normalize(pk["vm"].float(), dim=-1)
    am = torch.nn.functional.normalize(pk["am"].float(), dim=-1)
    vd = torch.nn.functional.normalize(pk["vd"].float(), dim=-1)
    ad = torch.nn.functional.normalize(pk["ad"].float(), dim=-1)
    js = torch.cat([_apply_whitener(vm, *mod["w_vm"], dev), _apply_whitener(am, *mod["w_am"], dev)], dim=-1)
    jd = torch.cat([_apply_whitener(vd, *mod["w_vd"], dev), _apply_whitener(ad, *mod["w_ad"], dev)], dim=-1)
    return [
        _eval_pca(mod["p_vm"], vm, dev), _eval_pca(mod["p_am"], am, dev), _eval_pca(mod["p_js"], js, dev),
        _eval_pca(mod["p_vd"], vd, dev), _eval_pca(mod["p_ad"], ad, dev), _eval_pca(mod["p_jd"], jd, dev),
    ]


def cat_packs(packs: List[Dict]) -> Dict:
    out = {}
    for k in ("vm", "am", "vd", "ad", "pa_av", "vkin25", "bio25", "xv_seq", "xa_seq"):
        if k in packs[0]:
            out[k] = torch.cat([p[k] for p in packs], dim=0)
    for k in ("has_face", "fdr", "far", "gt", "vp", "wf"):
        if k in packs[0]:
            out[k] = np.concatenate([p[k] for p in packs], axis=0)
    if packs[0].get("sem") is not None:
        out["sem"] = tuple(torch.cat([p["sem"][i] for p in packs], dim=0) for i in range(4))
    else:
        out["sem"] = None
    return out


def slice_pack(pk: Dict, idx) -> Dict:
    out = {}
    for k in ("vm", "am", "vd", "ad", "pa_av", "vkin25", "bio25", "xv_seq", "xa_seq", "has_face", "fdr", "far", "gt", "vp", "wf"):
        if k in pk:
            out[k] = pk[k][idx]
    out["sem"] = tuple(pk["sem"][i][idx] for i in range(4)) if pk.get("sem") is not None else None
    return out


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)))


def g_talk_panfree(pk: Dict) -> np.ndarray:
    """Strictly pan-free geometric face-visibility gate g(x) in [0, 1].

    Uses ONLY YuNet face presence (has_face), detection rate (fdr), and face area ratio (far = rho).
    Zero bg_pan, zero camera velocity vp (v), and zero still_cam damping.
    """
    hf = pk["has_face"].astype(np.float32)
    fdr = np.clip(pk["fdr"].astype(np.float32), 0.0, 1.0)
    far = np.clip(pk["far"].astype(np.float32), 0.0, 1.0)
    return (
        hf
        * _sigmoid_np(15.0 * (fdr - 0.72))
        * _sigmoid_np(80.0 * (far - 0.032))
    ).astype(np.float32)


def split_std_conf_packs(
    cal_packs: Dict[str, Dict], cfg: Optional[SPCTFv2Config] = None
) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """Deterministically partition calibration pools into disjoint Rank-Gauss standardization
    (`std_packs`) and conformal calibration (`conf_packs`) subsets so score S is 100% independent
    of conformal calibration samples {X_i}_{i=1}^n (Theorem 3.2(ii)).
    """
    cfg = cfg or SPCTFv2Config()
    rng_s = np.random.default_rng(cfg.std_seed)
    std_p: Dict[str, Dict] = {}
    conf_p: Dict[str, Dict] = {}
    for k in ("hm", "vg", "tv", "lv", "tc"):
        nk = len(cal_packs[k]["far"])
        pm = rng_s.permutation(nk)
        ns = max(25, int(round(cfg.std_frac * nk)))
        std_p[k] = slice_pack(cal_packs[k], pm[:ns])
        conf_p[k] = slice_pack(cal_packs[k], pm[ns:])
    return std_p, conf_p


def _pan_free_context(pk: Dict) -> torch.Tensor:
    """Strictly pan-free 3-D framing context c = (rho, log(rho + 1e-3), g_panfree)."""
    far = np.clip(pk["far"].astype(np.float32), 0.0, 1.0)
    gt_pf = g_talk_panfree(pk)
    return torch.from_numpy(
        np.column_stack([far, np.log(far + 1e-3), gt_pf]).astype(np.float32)
    )


def _sem_vis(pk: Dict) -> torch.Tensor:
    return torch.cat([pk["sem"][1], pk["sem"][2]], dim=-1)


class SPCTFv2Model:
    """Self-contained, zero-magic-weight SP-CTF v2 detector (fits, freezes, and scores)."""

    def __init__(self, cfg: Optional[SPCTFv2Config] = None):
        self.cfg = cfg or SPCTFv2Config()
        self.state: Dict = {}
        self.flow7: Optional[MonotoneRQSplineFlow] = None

    def route(self, pk_or_rf: Dict) -> np.ndarray:
        """Deterministic pure-real routing into R=0 (Open), R=1 (Portrait), R=2 (Tight Crop)."""
        th = self.state["thresholds"]
        far = pk_or_rf["far"]
        vp = pk_or_rf["vp"]
        hf = pk_or_rf["has_face"]
        gt = pk_or_rf["gt_pf"] if "gt_pf" in pk_or_rf else g_talk_panfree(pk_or_rf)
        ic = far > th["tau_crop"]
        ip = (~ic) & hf & (gt >= self.cfg.gt_route_min) & (
            ((far >= th["tau_area"]) & (vp <= th["tau_vpan"]))
            | ((far >= th["tau_med"]) & (vp <= th["tau_vp99"]))
        )
        return np.where(ic, 2, np.where(ip, 1, 0)).astype(np.int64)

    def _extract_raw(self, pk: Dict, dev: torch.device, override_rk_mk=None) -> Dict:
        st = self.state
        d6_hm = _eval_norm_dec6(st["mod_hm"], pk, dev)
        d6_op = _eval_norm_dec6(st["mod_op"], pk, dev)
        r_pa, m_pa = _eval_pca(st["p_pa"], pk["pa_av"], dev)
        if override_rk_mk is not None:
            rk, mk = override_rk_mk
        else:
            rk, mk = _eval_pca(st["p_vkin"], pk["vkin25"], dev)
        b25 = pk["bio25"].numpy()
        n = len(pk["far"])
        has_sem = pk.get("sem") is not None
        if has_sem:
            xv = _sem_vis(pk)
            xa = pk["sem"][0]
            cc_all = 0.5 * (
                _eval_ridge_cos(xv, xa, st["W_v2a"], dev)
                + _eval_ridge_cos(xa, xv, st["W_a2v"], dev)
            )
            cc_fc = _eval_ridge_cos(xv, xa, st["W_v2a_fc"], dev)
            r_cl, m_cl = _eval_pca(st["p_clap"], xa, dev)
            drv = pk["sem"][3].numpy()
            c_curv, d_vel, d_curv = drv[:, 2], drv[:, 3], drv[:, 4]
        else:
            cc_all = cc_fc = r_cl = m_cl = c_curv = d_vel = d_curv = np.zeros(n, dtype=np.float32)

        Y7 = torch.from_numpy(np.column_stack([
            0.5 * np.log(np.maximum(rk, 1e-6)),   # 0: log r_k    (2-sided kinematic)
            0.5 * np.log(np.maximum(mk, 1e-6)),   # 1: log m_k    (2-sided kinematic)
            b25[:, 6] + b25[:, 7],                # 2: nyq_jit    (2-sided kinematic)
            -b25[:, 4],                           # 3: -shrp_open (1-sided deficit)
            d_vel,                                # 4: d_vel      (2-sided kinematic)
            c_curv,                               # 5: c_curv     (1-sided curvature)
            d_curv,                               # 6: d_curv     (1-sided curvature)
        ]).astype(np.float32))
        c_std = ContextStandardizer(
            mean=st["c_mean"], std=st["c_std"]
        )
        gt_pf = g_talk_panfree(pk)
        return {
            "d6_hm": d6_hm, "d6_op": d6_op, "pa": (r_pa, m_pa),
            "cc_all": cc_all, "cc_fc": cc_fc, "cl": (r_cl, m_cl),
            "Y7": Y7, "C_face": c_std.transform(_pan_free_context(pk)),
            "has_sem": has_sem, "has_face": pk["has_face"],
            "far": pk["far"], "gt": gt_pf, "gt_pf": gt_pf, "vp": pk["vp"], "wf": pk["wf"],
        }

    @torch.no_grad()
    def _flow_latent(self, rf: Dict, dev: torch.device) -> np.ndarray:
        assert self.flow7 is not None
        y_std = ContextStandardizer(mean=self.state["y_mean"], std=self.state["y_std"])
        yn = y_std.transform(rf["Y7"]).to(dev)
        cn = rf["C_face"].to(dev)
        return self.flow7.to(dev).forward_to_latent(yn, cn)[0].cpu().numpy()

    def _compute_pillars(self, rf: Dict, dev: torch.device) -> Dict[str, np.ndarray]:
        ref = self.state["ref_cal"]
        kappa = self.cfg.kappa
        wf = rf["wf"]
        gs = [wf, np.ones_like(wf), wf, wf, np.ones_like(wf), wf]

        ch = [
            gs[i] * 0.5 * (
                rank_gauss_1s(ref["d6_hm_op_r"][i], rf["d6_hm"][i][0])
                + rank_gauss_2s(ref["d6_hm_hm_m"][i], rf["d6_hm"][i][1])
            )
            for i in range(6)
        ]
        co = [
            gs[i] * 0.5 * (
                rank_gauss_1s(ref["d6_op_op_r"][i], rf["d6_op"][i][0])
                + rank_gauss_2s(ref["d6_op_op_m"][i], rf["d6_op"][i][1])
            )
            for i in range(6)
        ]
        zp = 0.5 * (
            rank_gauss_1s(ref["pa_r"], rf["pa"][0])
            + rank_gauss_2s(ref["pa_m"], rf["pa"][1])
        )
        T_hm = np.mean(softplus_unit(np.column_stack(ch)), axis=-1)
        T_op = np.mean(softplus_unit(np.column_stack(co + [zp])), axis=-1)
        T_all = 0.5 * (T_hm + T_op)

        u7 = self._flow_latent(rf, dev)
        art_cols = [
            deadzone_unit(u7[:, 0], kappa),
            deadzone_unit(u7[:, 1], kappa),
            deadzone_unit(u7[:, 2], kappa),
            softplus_unit(u7[:, 3]),
        ]
        M_art = np.mean(np.column_stack(art_cols), axis=-1)

        if rf["has_sem"]:
            vis_cols = [
                deadzone_unit(u7[:, 4], kappa),
                softplus_unit(u7[:, 5]),
                softplus_unit(u7[:, 6]),
            ]
            M_vis = np.mean(np.column_stack(vis_cols), axis=-1)
            M_face = np.mean(np.column_stack(art_cols + vis_cols), axis=-1)

            z_cc_op = wf * rank_gauss_1s(ref["cc_all_op"], rf["cc_all"])
            z_cl_op = 0.5 * (
                rank_gauss_1s(ref["cl_r_op"], rf["cl"][0])
                + rank_gauss_2s(ref["cl_m_op"], rf["cl"][1])
            )
            A_open = 0.5 * (softplus_unit(z_cc_op) + softplus_unit(z_cl_op))

            z_cc_fc = 0.5 * (
                rank_gauss_1s(ref["cc_all_fc"], rf["cc_all"])
                + rank_gauss_1s(ref["cc_fc_fc"], rf["cc_fc"])
            )
            A_face = softplus_unit(z_cc_fc)
        else:
            M_vis = np.zeros_like(T_all)
            M_face = M_art
            A_open = np.zeros_like(T_all)
            A_face = np.zeros_like(M_art)

        return {
            "T_hm": T_hm, "T_op": T_op, "T_all": T_all,
            "A_open": A_open, "A_face": A_face,
            "M_art": M_art, "M_vis": M_vis, "M_face": M_face,
            "u7": u7,
            "s0_full": 0.5 * (T_all + A_open),
            "s1_full": M_face,
            "s2_full": 0.5 * (M_face + A_face),
            "s0_3b": T_all,
            "s1_3b": M_art,
            "s2_3b": M_art,
        }

    def fit(
        self,
        fit_packs: Dict[str, Dict],
        tv_dev: Dict,
        cal_packs: Dict[str, Dict],
        dev: torch.device,
    ) -> Dict:
        """Fit SP-CTF v2 strictly on real fit/dev/cal pools (zero synthetic clips)."""
        cfg = self.cfg
        hm_f, vg_f, tv_f, lv_f, tc_f = (
            fit_packs["hm"], fit_packs["vg"], fit_packs["tv"], fit_packs["lv"], fit_packs["tc"]
        )
        p2_f = cat_packs([hm_f, tv_f])
        open_f = cat_packs([hm_f, vg_f])
        all_f = cat_packs([hm_f, vg_f, tv_f, lv_f, tc_f])
        face_sem_f = cat_packs([hm_f, tv_f, lv_f, tc_f])

        thresholds = {
            "tau_area": float(np.quantile(tv_f["far"], cfg.q_area)),
            "tau_med":  float(np.quantile(tv_f["far"], cfg.q_med)),
            "tau_crop": float(np.quantile(tv_f["far"], cfg.q_crop)),
            "tau_vpan": float(np.quantile(tv_f["vp"], cfg.q_vpan)),
            "tau_vp99": float(np.quantile(tv_f["vp"], cfg.q_vp99)),
        }

        mod_hm = _fit_norm_dec6(p2_f, hm_f, dev, *cfg.k_hm)
        mod_op = _fit_norm_dec6(all_f, open_f, dev, *cfg.k_op)
        p_pa = _fit_pca(all_f["pa_av"], cfg.k_pa, dev)
        p_clap = _fit_pca(all_f["sem"][0], cfg.k_clap, dev)
        W_v2a = _fit_ridge(_sem_vis(all_f), all_f["sem"][0], dev, cfg.ridge_lam_all)
        W_a2v = _fit_ridge(all_f["sem"][0], _sem_vis(all_f), dev, cfg.ridge_lam_all)
        W_v2a_fc = _fit_ridge(_sem_vis(face_sem_f), face_sem_f["sem"][0], dev, cfg.ridge_lam_face)

        # Clean talking-portrait manifold for mouth kinematics + unified 7-D monotone flow
        port_f = cat_packs([
            slice_pack(tv_f, tv_f["has_face"] & (g_talk_panfree(tv_f) >= cfg.gt_fit_min)),
            slice_pack(hm_f, hm_f["has_face"] & (g_talk_panfree(hm_f) >= cfg.gt_fit_min) & (hm_f["vp"] <= thresholds["tau_vpan"])),
            slice_pack(tc_f, tc_f["has_face"] & (g_talk_panfree(tc_f) >= cfg.gt_fit_min)),
            slice_pack(lv_f, lv_f["has_face"] & (g_talk_panfree(lv_f) >= cfg.gt_fit_min)),
        ])
        p_vkin = _fit_pca(port_f["vkin25"], cfg.k_vkin, dev)

        # 2-Fold OOF cross-fitting of (r_k, m_k) -> unbiased flow targets!
        n_pf = len(port_f["far"])
        rng = np.random.default_rng(cfg.oof_seed)
        perm = rng.permutation(n_pf)
        half = n_pf // 2
        oof_rk = np.zeros(n_pf, dtype=np.float32)
        oof_mk = np.zeros(n_pf, dtype=np.float32)
        for tr_i, va_i in [(perm[half:], perm[:half]), (perm[:half], perm[half:])]:
            pv_f = _fit_pca(port_f["vkin25"][tr_i], cfg.k_vkin, dev)
            oof_rk[va_i], oof_mk[va_i] = _eval_pca(pv_f, port_f["vkin25"][va_i], dev)

        c_std = ContextStandardizer.fit(_pan_free_context(port_f))
        self.state = {
            "cfg": asdict(cfg),
            "thresholds": thresholds,
            "mod_hm": mod_hm, "mod_op": mod_op,
            "p_pa": p_pa, "p_clap": p_clap, "p_vkin": p_vkin,
            "W_v2a": W_v2a, "W_a2v": W_a2v, "W_v2a_fc": W_v2a_fc,
            "c_mean": c_std.mean.cpu(), "c_std": c_std.std.cpu(),
        }

        tm_dv = tv_dev["has_face"] & (g_talk_panfree(tv_dev) >= cfg.gt_fit_min)
        rf_pf = self._extract_raw(port_f, dev, override_rk_mk=(oof_rk, oof_mk))
        rf_dv = self._extract_raw(slice_pack(tv_dev, tm_dv), dev)

        y_std = ContextStandardizer.fit(rf_pf["Y7"])
        self.state["y_mean"] = y_std.mean.cpu()
        self.state["y_std"] = y_std.std.cpu()

        self.flow7 = MonotoneRQSplineFlow(
            dim=7, cond_dim=3, num_bins=cfg.flow_bins, hidden_dim=cfg.flow_hidden, use_autoregressive=False
        )
        flow_log = train_rq_spline_flow(
            self.flow7,
            y_std.transform(rf_pf["Y7"]), rf_pf["C_face"],
            y_std.transform(rf_dv["Y7"]), rf_dv["C_face"],
            device=dev, epochs=cfg.flow_epochs, lr=cfg.flow_lr,
            weight_decay=cfg.flow_wd, seed=cfg.flow_seed,
        )
        self.flow7.eval().cpu()

        # Disjoint split of cal_packs -> std_packs (Rank-Gauss ref_cal) & conf_packs (Theorem 3.2(ii) {X_i}_{i=1}^n)
        std_packs, conf_packs = split_std_conf_packs(cal_packs, cfg)
        hm_s, vg_s, tv_s, lv_s, tc_s = (
            std_packs["hm"], std_packs["vg"], std_packs["tv"], std_packs["lv"], std_packs["tc"]
        )
        all_s = cat_packs([hm_s, vg_s, tv_s, lv_s, tc_s])
        rs_hm = self._extract_raw(hm_s, dev)
        rs_op = self._extract_raw(cat_packs([hm_s, vg_s]), dev)
        rs_all = self._extract_raw(all_s, dev)
        mf_sa = rs_all["has_face"] & (rs_all["gt_pf"] >= cfg.gt_fit_min)

        self.state["ref_cal"] = {
            "d6_hm_op_r": [rs_op["d6_hm"][i][0] for i in range(6)],
            "d6_hm_hm_m": [rs_hm["d6_hm"][i][1] for i in range(6)],
            "d6_op_op_r": [rs_op["d6_op"][i][0] for i in range(6)],
            "d6_op_op_m": [rs_op["d6_op"][i][1] for i in range(6)],
            "pa_r": rs_op["pa"][0], "pa_m": rs_op["pa"][1],
            "cc_all_op": rs_op["cc_all"],
            "cl_r_op": rs_op["cl"][0], "cl_m_op": rs_op["cl"][1],
            "cc_all_fc": rs_all["cc_all"][mf_sa],
            "cc_fc_fc": rs_all["cc_fc"][mf_sa],
        }

        hm_c, vg_c, tv_c, lv_c, tc_c = (
            conf_packs["hm"], conf_packs["vg"], conf_packs["tv"], conf_packs["lv"], conf_packs["tc"]
        )
        all_c = cat_packs([hm_c, vg_c, tv_c, lv_c, tc_c])
        env_c = np.array(
            [0] * len(hm_c["far"]) + [1] * len(vg_c["far"]) + [2] * len(tv_c["far"])
            + [3] * len(lv_c["far"]) + [4] * len(tc_c["far"]),
            dtype=np.int64,
        )
        rc_all = self._extract_raw(all_c, dev)

        pc = self._compute_pillars(rc_all, dev)
        st_c = self.route(rc_all)

        n0_hm = int(((st_c == 0) & (env_c == 0)).sum())
        n0_vg = int(((st_c == 0) & (env_c == 1)).sum())
        n1_wd = int(((st_c == 1) & np.isin(env_c, [0, 1])).sum())
        n1_tv = int(((st_c == 1) & (env_c == 2)).sum())
        n2_lv = int(((st_c == 2) & (env_c == 3)).sum())
        n2_tc = int(((st_c == 2) & (env_c == 4)).sum())

        m0 = (st_c == 0) & np.isin(env_c, [0, 1])
        w0 = np.where(env_c[m0] == 0, cfg.pi_r0[0] / n0_hm, cfg.pi_r0[1] / n0_vg)
        m1 = (st_c == 1) & np.isin(env_c, [0, 1, 2])
        w1 = np.where(np.isin(env_c[m1], [0, 1]), cfg.pi_r1[0] / n1_wd, cfg.pi_r1[1] / n1_tv)
        m2 = (st_c == 2) & np.isin(env_c, [3, 4])
        w2 = np.where(env_c[m2] == 3, cfg.pi_r2[0] / n2_lv, cfg.pi_r2[1] / n2_tc)

        self.state["conformal"] = {
            "s0_full": pc["s0_full"][m0], "s0_3b": pc["s0_3b"][m0], "w0": w0,
            "s1_full": pc["s1_full"][m1], "s1_3b": pc["s1_3b"][m1], "w1": w1,
            "s2_full": pc["s2_full"][m2], "s2_3b": pc["s2_3b"][m2], "w2": w2,
        }
        bounds = {
            "R0": {
                "counts": [n0_hm, n0_vg], "pi": list(cfg.pi_r0),
                "hoeffding_pct": round(hoeffding_slack_pct([n0_hm, n0_vg], list(cfg.pi_r0), cfg.alpha), 4),
                "exact_var_slack_pct": round(exact_variational_slack_pct(n0_hm, n0_vg, *cfg.pi_r0, cfg.alpha), 4),
            },
            "R1": {
                "counts": [n1_wd, n1_tv], "pi": list(cfg.pi_r1),
                "hoeffding_pct": round(hoeffding_slack_pct([n1_wd, n1_tv], list(cfg.pi_r1), cfg.alpha), 4),
                "exact_var_slack_pct": round(exact_variational_slack_pct(n1_wd, n1_tv, *cfg.pi_r1, cfg.alpha), 4),
            },
            "R2": {
                "counts": [n2_lv, n2_tc], "pi": list(cfg.pi_r2),
                "hoeffding_pct": round(hoeffding_slack_pct([n2_lv, n2_tc], list(cfg.pi_r2), cfg.alpha), 4),
                "exact_var_slack_pct": round(exact_variational_slack_pct(n2_lv, n2_tc, *cfg.pi_r2, cfg.alpha), 4),
            },
        }
        self.state["bounds"] = bounds
        self.state["flow_log"] = flow_log
        self.state["n_fit_total"] = len(all_f["far"])
        self.state["n_fit_portrait"] = n_pf
        self.state["n_std_total"] = len(all_s["far"])
        self.state["n_cal_total"] = len(all_c["far"])
        return {"flow_log": flow_log, "bounds": bounds}

    @torch.no_grad()
    def score_pack(self, pk: Dict, dev: torch.device, full_mode: bool = True) -> Dict[str, np.ndarray]:
        """Compute calibrated Mondrian conformal p-values and normal scores Z(x) = Phi^{-1}(1 - p)."""
        rf = self._extract_raw(pk, dev)
        use_full = bool(full_mode and rf["has_sem"])
        p = self._compute_pillars(rf, dev)
        st = self.route(rf)
        conf = self.state["conformal"]
        suf = "full" if use_full else "3b"
        pvals = np.zeros(len(st), dtype=np.float64)
        for sid in (0, 1, 2):
            m = st == sid
            if m.any():
                pvals[m] = weighted_conformal_pval_upper(
                    conf[f"s{sid}_{suf}"], conf[f"w{sid}"], p[f"s{sid}_{suf}"][m]
                )
        z = pval_to_normal_z(pvals)
        return {"z": z, "pval": pvals, "strata": st, "pillars": p}

    def save(self, path: str | Path) -> None:
        assert self.flow7 is not None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "sp_ctf_v2.0",
            "state": self.state,
            "flow7_state_dict": {k: v.detach().cpu() for k, v in self.flow7.state_dict().items()},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "SPCTFv2Model":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = SPCTFv2Config(**payload["state"]["cfg"])
        m = cls(cfg)
        m.state = payload["state"]
        m.flow7 = MonotoneRQSplineFlow(
            dim=7, cond_dim=3, num_bins=cfg.flow_bins, hidden_dim=cfg.flow_hidden, use_autoregressive=False
        )
        m.flow7.load_state_dict(payload["flow7_state_dict"])
        m.flow7.eval()
        return m

# -*- coding: utf-8 -*-
"""M-CTF v3 (`m_ctf_final.py`): Production Self-Contained Martingale Conditional Typicality Flows
for ICML 2027 One-Class Audio-Visual Forgery Detection.

Strictly 3 Frozen Backbones (ZERO CLIP, ZERO Depth-Anything-V2, ZERO V-JEPA 2, ZERO Synthetic Training Data):
  1. `DINOv2-ViT-B/14` (strictly frame-wise -> exact causal filtration F_{t-1})
  2. `WavLM-Base+`     (50 Hz -> 12.5 Hz + 25 Hz HF phonetic & acoustic hierarchy)
  3. `CLAP (larger_clap_general)` (global + 4 causal 1.5s windows @ 48 kHz)

Architecture (100% Real-Only, Zero Magic Weights, Zero Discrete 3-Stratum Hard Routing):
  1. Four Regime-Matched Causal Cholesky+RQ-Spline Martingale Flows (`CausalCholeskyRQSFlow`):
       - `m_v_open` (48-D: border(12), center(24), cls(12) | CLAP_w4 + WavLM_acou, open-world reals)
       - `m_a_open` (40-D: acou(16), phon(16), hf25(4), clap_w4(4) | scene dynamics, open-world reals)
       - `m_m_face` (48-D: upper(12), mouth(30), hf25(6) | WavLM_phon + acou + rms + framing, clean face reals)
       - `m_a_face` (36-D: acou(16), phon(16), hf25(4) | mouth + upper dynamics, clean face reals)
  2. Full-Rank 768-D / 512-D Precision, Cross-Modal PCMI, Local Tangent Subspace & Appearance-Free Kinematics.
  3. Exact Dual-Physics Continuous Conformal Calibration (strictly 3-way disjoint `N_val -> N_std -> N_conf`):
       - Open-world regime: Theorem 3.2 Environment-Weighted Split-Conformal (`pi_hm=0.35, pi_vg=0.65`).
       - Talking-face regime: Guan (Biometrika 2023) Continuous Localized Conformal in 1-D `log(far)`.
       - Unified continuously via Zero-Negative-Poisoning Softplus-Z Mixing:
           S(x) = (1 - g(x)) * sp(Z_open(x)) + g(x) * sp(Z_face(x)) - sp(Phi^{-1}(1 - alpha))
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from causal_av_jepa.m_ctf import _apply_pca_projector, _fit_pca_projector
from causal_av_jepa.m_ctf_v3 import (
    CausalCholeskyRQSFlow,
    CausalFlowConfig,
    compute_scale_invariant_physics,
    eval_causal_flow_stats,
    train_causal_flow,
)

TAU_95: float = 1.6448536269514722


def _l2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)))


def _sp(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


def _dz(z: np.ndarray, kappa: float = 1.5) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return _sp(z) + _sp(-z - kappa)


def _p2z(p: np.ndarray) -> np.ndarray:
    return torch.special.ndtri(torch.from_numpy(np.clip(p, 1e-5, 1.0 - 1e-5))).numpy()


def g_face_gate(pk: Dict[str, np.ndarray], border_aware: bool = True, bd_thresh: float = 0.165) -> np.ndarray:
    """Continuous geometric face-visibility gate `g(x) in [0, 1]`."""
    hf = pk["has_face"].astype(np.float64)
    fdr = np.clip(pk["fdr"].astype(np.float64), 0.0, 1.0)
    far = np.clip(pk["far"].astype(np.float64), 0.0, 1.0)
    gf = hf * _sig(15.0 * (fdr - 0.72)) * _sig(80.0 * (far - 0.032))
    if border_aware:
        bd = _l2(pk["scene_border"])
        bd_vel = np.linalg.norm(bd[:, 1:] - bd[:, :-1], axis=-1).mean(1).astype(np.float64)
        is_tight = _sig(40.0 * (far - 0.20))
        bd_damp = _sig(-28.0 * (bd_vel - bd_thresh))
        gf = gf * (is_tight + (1.0 - is_tight) * bd_damp)
    return gf.astype(np.float64)


# =============================================================================
# 1. Regime-Matched Upgraded Causal Flow Subspaces (`48D V_open, 40D A_open, 48D M_face, 36D A_face`)
# =============================================================================

class MCTFv3RegimeSubspaces:
    """Fits strictly real-only PCA subspaces for the 4 regime-matched Causal Cholesky-RQS Flows."""

    def __init__(self):
        self.st: Dict = {}

    @staticmethod
    def _t_diff(x: np.ndarray) -> np.ndarray:
        return x[:, 1:] - x[:, :-1]

    @staticmethod
    def _upsample(x: np.ndarray, t_out: int) -> np.ndarray:
        idx = np.linspace(0, x.shape[1] - 1, t_out).round().astype(int)
        return x[:, idx]

    def fit(self, pk_fit: Dict[str, np.ndarray], gf_fit: np.ndarray, seed: int = 2027) -> "MCTFv3RegimeSubspaces":
        rng = np.random.default_rng(seed)
        op = gf_fit < 0.50
        fc = gf_fit >= 0.45

        def _sub(mask, max_n=6000):
            idx = np.where(mask)[0]
            if len(idx) > max_n:
                idx = rng.choice(idx, size=max_n, replace=False)
            return idx

        io = _sub(op, 6000)
        ifc = _sub(fc, 6000)

        # Open-world 8 Hz visual innovations: [border(12), center(24), cls(12)] = 48-D
        d_bd = self._t_diff(_l2(pk_fit["scene_border"][io])).reshape(-1, 768)
        d_ct = self._t_diff(_l2(pk_fit["scene_center"][io])).reshape(-1, 768)
        d_cl = self._t_diff(_l2(pk_fit["scene_cls"][io])).reshape(-1, 768)
        self.st["v_op_bd"] = _fit_pca_projector(d_bd, 12)
        self.st["v_op_ct"] = _fit_pca_projector(d_ct, 24)
        self.st["v_op_cl"] = _fit_pca_projector(d_cl, 12)

        # Open-world audio innovations: [acou(16), phon(16), hf25(4), clap_w4(4)] = 40-D
        d_wa_o = self._t_diff(pk_fit["wavlm_acou_12hz"][io].astype(np.float32)).reshape(-1, 768)
        d_wp_o = self._t_diff(pk_fit["wavlm_phon_12hz"][io].astype(np.float32)).reshape(-1, 768)
        cw_o = _l2(pk_fit["clap_win4"][io]).reshape(-1, 512)
        self.st["a_op_ac"] = _fit_pca_projector(d_wa_o, 16)
        self.st["a_op_ph"] = _fit_pca_projector(d_wp_o, 16)
        self.st["a_op_cw"] = _fit_pca_projector(cw_o, 16)
        self.st["a_op_hf_mu"] = pk_fit["wavlm_25hz_hf"][io].astype(np.float32).mean(axis=(0, 1))
        self.st["a_op_hf_sd"] = pk_fit["wavlm_25hz_hf"][io].astype(np.float32).std(axis=(0, 1)) + 1e-4

        # Clean-portrait 12.5 Hz + 25 Hz HF mouth innovations: [upper(12), mouth(30), hf25(6)] = 48-D
        d_u = self._t_diff(_l2(pk_fit["upper_12hz"][ifc])).reshape(-1, 768)
        d_m = self._t_diff(_l2(pk_fit["mouth_12hz"][ifc])).reshape(-1, 768)
        self.st["m_fc_u"] = _fit_pca_projector(d_u, 12)
        self.st["m_fc_m"] = _fit_pca_projector(d_m, 30)
        mhf = pk_fit["mouth_25hz_hf"][ifc].astype(np.float32)
        self.st["m_fc_hf_mu"] = mhf.mean(axis=(0, 1))
        self.st["m_fc_hf_sd"] = mhf.std(axis=(0, 1)) + 1e-4

        # Clean-portrait speech innovations: [acou(16), phon(16), hf25(4)] = 36-D (plus 24-D phon ctx for M!)
        d_wa_f = self._t_diff(pk_fit["wavlm_acou_12hz"][ifc].astype(np.float32)).reshape(-1, 768)
        d_wp_f = self._t_diff(pk_fit["wavlm_phon_12hz"][ifc].astype(np.float32)).reshape(-1, 768)
        self.st["a_fc_ac"] = _fit_pca_projector(d_wa_f, 16)
        self.st["a_fc_ph"] = _fit_pca_projector(d_wp_f, 24)
        whf = pk_fit["wavlm_25hz_hf"][ifc].astype(np.float32)
        self.st["a_fc_hf_mu"] = whf.mean(axis=(0, 1))
        self.st["a_fc_hf_sd"] = whf.std(axis=(0, 1)) + 1e-4

        # Clean pan-free context standardizer [far, log(far+1e-3), fdr, gf]
        c_all = self._raw_c(pk_fit)
        self.st["c_mu"] = c_all.mean(0).astype(np.float32)
        self.st["c_sd"] = (c_all.std(0) + 1e-4).astype(np.float32)
        return self

    @staticmethod
    def _raw_c(pk: Dict[str, np.ndarray]) -> np.ndarray:
        far = np.clip(pk["far"].astype(np.float32), 0.0, 1.0)
        fdr = np.clip(pk["fdr"].astype(np.float32), 0.0, 1.0)
        hf = pk["has_face"].astype(np.float32)
        return np.column_stack([far, np.log(far + 1e-3), fdr, hf]).astype(np.float32)

    def transform_all(self, pk: Dict[str, np.ndarray], chunk: int = 1024) -> Dict[str, torch.Tensor]:
        """Chunked memory-safe projection into the 4 causal flow tensor streams."""
        N = len(pk["has_face"])
        c_n = ((self._raw_c(pk) - self.st["c_mu"]) / self.st["c_sd"]).astype(np.float32)
        out = {
            "y_vo": np.empty((N, 31, 48), dtype=np.float32),
            "x_vo": np.empty((N, 49, 34), dtype=np.float32),
            "y_ao": np.empty((N, 49, 40), dtype=np.float32),
            "x_ao": np.empty((N, 31, 48), dtype=np.float32),
            "y_mf": np.empty((N, 49, 48), dtype=np.float32),
            "x_mf": np.empty((N, 49, 42), dtype=np.float32),
            "y_af": np.empty((N, 49, 36), dtype=np.float32),
            "x_af": np.empty((N, 49, 48), dtype=np.float32),
            "c": c_n,
        }
        st = self.st
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            B = i1 - i0
            bd = self._t_diff(_l2(pk["scene_border"][i0:i1]))
            ct = self._t_diff(_l2(pk["scene_center"][i0:i1]))
            cl = self._t_diff(_l2(pk["scene_cls"][i0:i1]))
            y_vo = np.concatenate([
                _apply_pca_projector(bd.reshape(-1, 768), st["v_op_bd"]).reshape(B, 31, 12),
                _apply_pca_projector(ct.reshape(-1, 768), st["v_op_ct"]).reshape(B, 31, 24),
                _apply_pca_projector(cl.reshape(-1, 768), st["v_op_cl"]).reshape(B, 31, 12),
            ], axis=-1)

            wa = self._t_diff(pk["wavlm_acou_12hz"][i0:i1].astype(np.float32))
            wp = self._t_diff(pk["wavlm_phon_12hz"][i0:i1].astype(np.float32))
            cw4 = _apply_pca_projector(_l2(pk["clap_win4"][i0:i1]).reshape(-1, 512), st["a_op_cw"]).reshape(B, 4, 16)
            cw49 = self._upsample(cw4, 49)
            rms = pk["aud_rms_25hz"][i0:i1].astype(np.float32).reshape(B, 50, 2).mean(-1)
            rms_n = (rms - rms.mean(1, keepdims=True)) / (rms.std(1, keepdims=True) + 1e-4)
            drms = np.diff(rms_n, axis=1)
            rms_pair = np.stack([rms_n[:, 1:], drms], axis=-1)

            wa_o = _apply_pca_projector(wa.reshape(-1, 768), st["a_op_ac"]).reshape(B, 49, 16)
            wp_o = _apply_pca_projector(wp.reshape(-1, 768), st["a_op_ph"]).reshape(B, 49, 16)
            whf_o = ((pk["wavlm_25hz_hf"][i0:i1, 1:].astype(np.float32) - st["a_op_hf_mu"]) / st["a_op_hf_sd"])
            out["y_vo"][i0:i1] = y_vo
            out["x_vo"][i0:i1] = np.concatenate([wa_o, cw49, rms_pair], axis=-1)
            out["y_ao"][i0:i1] = np.concatenate([wa_o, wp_o, whf_o, cw49[:, :, :4]], axis=-1)
            out["x_ao"][i0:i1] = y_vo

            du = self._t_diff(_l2(pk["upper_12hz"][i0:i1]))
            dm = self._t_diff(_l2(pk["mouth_12hz"][i0:i1]))
            mhf_f = ((pk["mouth_25hz_hf"][i0:i1, 1:].astype(np.float32) - st["m_fc_hf_mu"]) / st["m_fc_hf_sd"])
            y_mf = np.concatenate([
                _apply_pca_projector(du.reshape(-1, 768), st["m_fc_u"]).reshape(B, 49, 12),
                _apply_pca_projector(dm.reshape(-1, 768), st["m_fc_m"]).reshape(B, 49, 30),
                mhf_f,
            ], axis=-1)
            wa_f = _apply_pca_projector(wa.reshape(-1, 768), st["a_fc_ac"]).reshape(B, 49, 16)
            wp_f = _apply_pca_projector(wp.reshape(-1, 768), st["a_fc_ph"]).reshape(B, 49, 24)
            whf_f = ((pk["wavlm_25hz_hf"][i0:i1, 1:].astype(np.float32) - st["a_fc_hf_mu"]) / st["a_fc_hf_sd"])
            out["y_mf"][i0:i1] = y_mf
            out["x_mf"][i0:i1] = np.concatenate([wp_f, wa_f, rms_pair], axis=-1)
            out["y_af"][i0:i1] = np.concatenate([wa_f, wp_f[:, :, :16], whf_f], axis=-1)
            out["x_af"][i0:i1] = y_mf

        return {k: torch.from_numpy(v) for k, v in out.items()}


# =============================================================================
# 2. Full-Rank GPU Precision + Local Tangent + Cross-Modal PCMI + Kinematics
# =============================================================================

@torch.no_grad()
def _gpu_fit_prec(X_np: np.ndarray, dev: torch.device, reg_rel: float = 0.015, k_eig: int = 32) -> Dict[str, torch.Tensor]:
    X = torch.from_numpy(X_np).to(dev, dtype=torch.float32)
    mu = X.mean(dim=0)
    Xc = X - mu
    C = (Xc.T @ Xc) / max(len(X) - 1, 1)
    eigv, eigu = torch.linalg.eigh(C.double())
    eigv = eigv.clamp_min(0.0)
    lam = max(float(eigv.mean()) * reg_rel, 1e-6)
    inv_s = 1.0 / (eigv + lam)
    P_full = ((eigu * inv_s) @ eigu.T).float()
    P_ortho = ((eigu[:, :-k_eig] * inv_s[:-k_eig]) @ eigu[:, :-k_eig].T).float()
    return {"mu": mu.cpu(), "P_full": P_full.cpu(), "P_ortho": P_ortho.cpu()}


@torch.no_grad()
def _gpu_eval_prec(X_np: np.ndarray, st: Dict[str, torch.Tensor], dev: torch.device, key: str = "P_full", bs: int = 2048) -> np.ndarray:
    mu, P = st["mu"].to(dev), st[key].to(dev)
    out = []
    for i in range(0, len(X_np), bs):
        Xc = torch.from_numpy(X_np[i : i + bs]).to(dev, dtype=torch.float32) - mu
        out.append(torch.log1p(((Xc @ P) * Xc).sum(dim=-1).clamp_min(0.0)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def _gpu_fit_ridge_prec(X_np: np.ndarray, Y_np: np.ndarray, dev: torch.device, reg_rel: float = 0.02) -> Dict[str, torch.Tensor]:
    X = torch.from_numpy(X_np).to(dev, dtype=torch.float32)
    Y = torch.from_numpy(Y_np).to(dev, dtype=torch.float32)
    mx, my = X.mean(dim=0), Y.mean(dim=0)
    Xc, Yc = (X - mx).double(), (Y - my).double()
    n = max(len(X) - 1, 1)
    G = (Xc.T @ Xc) / n
    lam = max(float(torch.trace(G) / G.shape[0]) * reg_rel, 1e-5)
    W = torch.linalg.solve(G + lam * torch.eye(G.shape[0], device=dev, dtype=torch.float64), (Xc.T @ Yc) / n)
    R = Yc - Xc @ W
    Cr = (R.T @ R) / n
    eigv, eigu = torch.linalg.eigh(Cr)
    eigv = eigv.clamp_min(0.0)
    lam_r = max(float(eigv.mean()) * 0.02, 1e-6)
    Pr = ((eigu * (1.0 / (eigv + lam_r))) @ eigu.T).float()
    return {"mx": mx.cpu(), "my": my.cpu(), "W": W.float().cpu(), "Pr": Pr.cpu()}


@torch.no_grad()
def _gpu_eval_ridge_prec(X_np: np.ndarray, Y_np: np.ndarray, st: Dict[str, torch.Tensor], dev: torch.device, bs: int = 2048) -> np.ndarray:
    mx, my, W, Pr = st["mx"].to(dev), st["my"].to(dev), st["W"].to(dev), st["Pr"].to(dev)
    out = []
    for i in range(0, len(X_np), bs):
        Xc = torch.from_numpy(X_np[i : i + bs]).to(dev, dtype=torch.float32) - mx
        Yc = torch.from_numpy(Y_np[i : i + bs]).to(dev, dtype=torch.float32) - my
        R = Yc - Xc @ W
        out.append(torch.log1p(((R @ Pr) * R).sum(dim=-1).clamp_min(0.0)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def _gpu_fit_pca(X_np: np.ndarray, k: int, dev: torch.device, max_rows: int = 16000) -> Dict[str, torch.Tensor]:
    if len(X_np) > max_rows:
        idx = np.random.default_rng(2027).choice(len(X_np), size=max_rows, replace=False)
        X_np = X_np[idx]
    Xf = torch.from_numpy(X_np).to(dev, dtype=torch.float32)
    mu = Xf.mean(0, keepdim=True)
    sd = Xf.std(0, keepdim=True) + 1e-4
    Z = (Xf - mu) / sd
    N, D = Z.shape
    if N >= D:
        C = (Z.T @ Z) / max(N - 1, 1)
        eigv, eigu = torch.linalg.eigh(C)
        eigv = eigv.flip(0).clamp_min(0.0)
        eigu = eigu.flip(1)
        ke = min(k, D - 1, max(16, N // 5))
        Vk = eigu[:, :ke].contiguous()
        eig = eigv[:ke] + 0.05
    else:
        _, S, Vh = torch.linalg.svd(Z, full_matrices=False)
        ke = min(k, Vh.shape[0] - 1, max(16, N // 5))
        Vk = Vh[:ke].T.contiguous()
        eig = (S[:ke] ** 2) / max(N - 1, 1) + 0.05
    return {"mu": mu.cpu(), "sd": sd.cpu(), "Vk": Vk.cpu(), "eig": eig.cpu()}


@torch.no_grad()
def _gpu_eval_pca(m: Dict[str, torch.Tensor], X_np: np.ndarray, dev: torch.device, bs: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
    mu, sd, Vk, eig = m["mu"].to(dev), m["sd"].to(dev), m["Vk"].to(dev), m["eig"].to(dev)
    rl, ml = [], []
    for i in range(0, len(X_np), bs):
        Z = (torch.from_numpy(X_np[i : i + bs]).to(dev, dtype=torch.float32) - mu) / sd
        p = Z @ Vk
        rl.append((Z - p @ Vk.T).pow(2).mean(-1).cpu().numpy())
        ml.append(((p ** 2) / eig.unsqueeze(0)).mean(-1).cpu().numpy())
    return np.concatenate(rl).astype(np.float64), np.concatenate(ml).astype(np.float64)


@torch.no_grad()
def _gpu_fit_ridge_cos(X_np: np.ndarray, Y_np: np.ndarray, dev: torch.device, lam: float = 12.0) -> torch.Tensor:
    X = F.normalize(torch.from_numpy(X_np).to(dev, dtype=torch.float32), dim=-1)
    Y = F.normalize(torch.from_numpy(Y_np).to(dev, dtype=torch.float32), dim=-1)
    return torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], device=dev), X.T @ Y).cpu()


@torch.no_grad()
def _gpu_eval_ridge_cos(X_np: np.ndarray, Y_np: np.ndarray, W: torch.Tensor, dev: torch.device, bs: int = 2048) -> np.ndarray:
    Wd = W.to(dev, dtype=torch.float32)
    out = []
    for i in range(0, len(X_np), bs):
        X = F.normalize(torch.from_numpy(X_np[i : i + bs]).to(dev, dtype=torch.float32), dim=-1)
        Y = F.normalize(torch.from_numpy(Y_np[i : i + bs]).to(dev, dtype=torch.float32), dim=-1)
        P = F.normalize(X @ Wd, dim=-1)
        out.append((1.0 - (P * Y).sum(dim=-1)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def _gpu_knn_tan(Q: np.ndarray, Bank: torch.Tensor, k_knn: int = 15, k_tan: int = 32, bs: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    N = Q.shape[0]
    knn_o, tan_o = np.empty(N, dtype=np.float64), np.empty(N, dtype=np.float64)
    kf = max(k_knn, k_tan)
    eye_k = 1e-2 * torch.eye(k_tan, device=Bank.device, dtype=torch.float32).unsqueeze(0)
    for i0 in range(0, N, bs):
        qb = F.normalize(torch.from_numpy(Q[i0 : i0 + bs]).to(Bank.device, dtype=torch.float32), dim=-1)
        tv, ti = torch.topk(qb @ Bank.T, k=kf, dim=-1, largest=True, sorted=True)
        knn_o[i0 : i0 + len(qb)] = (1.0 - tv[:, :k_knn]).mean(-1).cpu().numpy()
        Bk = Bank[ti[:, :k_tan]]
        G = torch.bmm(Bk, Bk.transpose(1, 2)) + eye_k
        w = torch.linalg.solve(G, tv[:, :k_tan].unsqueeze(-1)).squeeze(-1)
        qh = torch.bmm(w.unsqueeze(1), Bk).squeeze(1)
        tan_o[i0 : i0 + len(qb)] = (qb - qh).pow(2).sum(-1).clamp_min(1e-8).sqrt().cpu().numpy()
    return knn_o, tan_o


@torch.no_grad()
def _gpu_loc_cm(Qs: np.ndarray, Qt: np.ndarray, Bs: torch.Tensor, Bt: torch.Tensor, k: int = 32, temp: float = 0.07, bs: int = 512) -> np.ndarray:
    N = Qs.shape[0]
    out = np.empty(N, dtype=np.float64)
    for i0 in range(0, N, bs):
        qs = F.normalize(torch.from_numpy(Qs[i0 : i0 + bs]).to(Bs.device, dtype=torch.float32), dim=-1)
        qt = F.normalize(torch.from_numpy(Qt[i0 : i0 + bs]).to(Bs.device, dtype=torch.float32), dim=-1)
        tv, ti = torch.topk(qs @ Bs.T, k=k, dim=-1, largest=True, sorted=True)
        w = torch.softmax(tv / temp, dim=-1)
        th = F.normalize(torch.bmm(w.unsqueeze(1), Bt[ti]).squeeze(1), dim=-1)
        out[i0 : i0 + len(qs)] = (1.0 - (qt * th).sum(-1)).cpu().numpy()
    return out


def extract_manifold_reps(pk: Dict[str, np.ndarray], chunk: int = 1024) -> Dict[str, np.ndarray]:
    N = len(pk["has_face"])
    out = {
        "v_cls": np.empty((N, 768), dtype=np.float32),
        "v_ctr": np.empty((N, 768), dtype=np.float32),
        "v_brd": np.empty((N, 768), dtype=np.float32),
        "v_cb": np.empty((N, 768), dtype=np.float32),
        "v_kin": np.empty((N, 3072), dtype=np.float32),
        "cg": np.empty((N, 512), dtype=np.float32),
        "wa_m": np.empty((N, 768), dtype=np.float32),
        "wa_sd": np.empty((N, 768), dtype=np.float32),
        "m_m": np.empty((N, 768), dtype=np.float32),
        "u_m": np.empty((N, 768), dtype=np.float32),
        "m_su": np.empty((N, 768), dtype=np.float32),
        "m_kin": np.empty((N, 3840), dtype=np.float32),
        "s4": np.empty((N, 4, 768), dtype=np.float32),
        "cw": np.empty((N, 4, 512), dtype=np.float32),
        "sc": np.empty((N, 4), dtype=np.float32),
    }
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        sc = _l2(pk["scene_cls"][i0:i1])
        sct = _l2(pk["scene_center"][i0:i1])
        sbd = _l2(pk["scene_border"][i0:i1])
        wa = pk["wavlm_acou_12hz"][i0:i1].astype(np.float32)
        m12 = _l2(pk["mouth_12hz"][i0:i1])
        u12 = _l2(pk["upper_12hz"][i0:i1])
        mhf = pk["mouth_25hz_hf"][i0:i1].astype(np.float32)

        vc, vct, vbd = _l2(sc.mean(1)), _l2(sct.mean(1)), _l2(sbd.mean(1))
        mm, um = _l2(m12.mean(1)), _l2(u12.mean(1))
        out["v_cls"][i0:i1], out["v_ctr"][i0:i1], out["v_brd"][i0:i1] = vc, vct, vbd
        out["v_cb"][i0:i1] = _l2(vct - vbd)
        out["cg"][i0:i1] = _l2(pk["clap_global"][i0:i1])
        out["wa_m"][i0:i1], out["wa_sd"][i0:i1] = wa.mean(1), wa.std(1)
        out["m_m"][i0:i1], out["u_m"][i0:i1], out["m_su"][i0:i1] = mm, um, _l2(mm - um)

        dsc = sc[:, 1:] - sc[:, :-1]
        d2sc = dsc[:, 1:] - dsc[:, :-1]
        dsct = sct[:, 1:] - sct[:, :-1]
        out["v_kin"][i0:i1] = np.concatenate([sc.std(1), dsc.std(1), d2sc.std(1), dsct.std(1)], axis=-1)

        dm = m12[:, 1:] - m12[:, :-1]
        d2m = dm[:, 1:] - dm[:, :-1]
        du = u12[:, 1:] - u12[:, :-1]
        out["m_kin"][i0:i1] = np.concatenate([m12.std(1), dm.std(1), d2m.std(1), du.std(1), (dm - du).std(1)], axis=-1)

        out["s4"][i0:i1] = np.stack([
            _l2(sc[:, 0:12].mean(1)), _l2(sc[:, 6:18].mean(1)),
            _l2(sc[:, 13:25].mean(1)), _l2(sc[:, 20:32].mean(1)),
        ], axis=1)
        out["cw"][i0:i1] = _l2(pk["clap_win4"][i0:i1])
        ct_vel = np.log(np.linalg.norm(dsct, axis=-1).mean(1) + 1e-5)
        bd_vel = np.linalg.norm(sbd[:, 1:] - sbd[:, :-1], axis=-1).mean(1)
        out["sc"][i0:i1] = np.column_stack([ct_vel, bd_vel, mhf[:, :, 3].mean(1), mhf[:, :, 4].mean(1)])
    return out


# =============================================================================
# 3. Complete Self-Contained M-CTF v3 Model (Fits, Scores, Saves, Loads!)
# =============================================================================

@dataclass
class MCTFv3FinalConfig:
    alpha: float = 0.05
    kappa: float = 1.5
    pi_op_hm: float = 0.35
    w_wild_in_face: float = 0.07
    face_bw: float = 0.30
    bd_thresh: float = 0.165
    flow_epochs: int = 35
    flow_lr: float = 7e-4
    flow_bs: int = 128
    seed: int = 2027


class MCTFv3FinalModel:
    """Self-contained ICML 2027 M-CTF v3 detector (strictly 3 frozen backbones, 100% real-only)."""

    def __init__(self, cfg: Optional[MCTFv3FinalConfig] = None):
        self.cfg = cfg or MCTFv3FinalConfig()
        self.sub = MCTFv3RegimeSubspaces()
        self.flows: Dict[str, CausalCholeskyRQSFlow] = {}
        self.flow_cfgs: Dict[str, CausalFlowConfig] = {}
        self.phys: Dict = {}
        self.cal: Dict = {}
        self.cal_panfree: Dict = {}

    def _fit_physics(self, R: Dict[str, np.ndarray], gf: np.ndarray, dev: torch.device) -> None:
        fm = gf >= 0.45
        vj = np.concatenate([R["v_cls"], R["v_ctr"]], axis=-1)
        aj = np.concatenate([R["cg"], _l2(R["wa_m"])], axis=-1)
        N = R["s4"].shape[0]

        p = {
            "p_vcls": _gpu_fit_prec(R["v_cls"], dev, 0.015, 32),
            "p_vctr": _gpu_fit_prec(R["v_ctr"], dev, 0.015, 32),
            "p_vcb": _gpu_fit_prec(R["v_cb"], dev, 0.015, 24),
            "p_cg": _gpu_fit_prec(R["cg"], dev, 0.015, 24),
            "p_wa": _gpu_fit_prec(R["wa_m"], dev, 0.015, 24),
            "p_wasd": _gpu_fit_prec(R["wa_sd"], dev, 0.02, 16),
            "r_agv": _gpu_fit_ridge_prec(vj, R["cg"], dev, 0.02),
            "r_vga": _gpu_fit_ridge_prec(aj, R["v_cls"], dev, 0.02),
            "r_wagv": _gpu_fit_ridge_prec(vj, R["wa_m"], dev, 0.02),
            "r_w4": _gpu_fit_ridge_prec(R["s4"].reshape(N * 4, 768), R["cw"].reshape(N * 4, 512), dev, 0.02),
            "W_v2cg": _gpu_fit_ridge_cos(vj, R["cg"], dev, 12.0),
            "W_cg2v": _gpu_fit_ridge_cos(R["cg"], vj, dev, 12.0),
            "W_v2a": _gpu_fit_ridge_cos(vj, aj, dev, 12.0),
            "W_a2v": _gpu_fit_ridge_cos(aj, vj, dev, 12.0),
            "W_v2a_fc": _gpu_fit_ridge_cos(vj[fm], aj[fm], dev, 8.0),
            "W_a2v_fc": _gpu_fit_ridge_cos(aj[fm], vj[fm], dev, 8.0),
            "p_vkin": _gpu_fit_pca(R["v_kin"], 160, dev),
            "p_mkin": _gpu_fit_pca(R["m_kin"][fm], 128, dev),
            "p_msu": _gpu_fit_prec(R["m_su"][fm], dev, 0.015, 24),
            "r_m_u": _gpu_fit_ridge_prec(R["u_m"][fm], R["m_m"][fm], dev, 0.02),
        }
        # Whitened static joint subspace `p_js`
        w_vm = _gpu_fit_pca(vj, 120, dev)
        w_am = _gpu_fit_pca(aj, 120, dev)
        pv_w = (w_vm["Vk"] / torch.sqrt(w_vm["eig"]).unsqueeze(0)).to(dev)
        pa_w = (w_am["Vk"] / torch.sqrt(w_am["eig"]).unsqueeze(0)).to(dev)
        js_l = []
        for i in range(0, N, 2048):
            zv = (torch.from_numpy(vj[i : i + 2048]).to(dev) - w_vm["mu"].to(dev)) / w_vm["sd"].to(dev)
            za = (torch.from_numpy(aj[i : i + 2048]).to(dev) - w_am["mu"].to(dev)) / w_am["sd"].to(dev)
            js_l.append(torch.cat([zv @ pv_w, za @ pa_w], dim=-1).cpu().numpy())
        p["w_vm"] = {"mu": w_vm["mu"], "sd": w_vm["sd"], "proj": pv_w.cpu()}
        p["w_am"] = {"mu": w_am["mu"], "sd": w_am["sd"], "proj": pa_w.cpu()}
        p["p_js"] = _gpu_fit_pca(np.concatenate(js_l, axis=0).astype(np.float32), 88, dev)

        # Compact fp16 banks for Local Tangent Subspace (~95 MB total!)
        p["bank_vcls"] = torch.from_numpy(_l2(R["v_cls"])).to(torch.float16)
        p["bank_cg"] = torch.from_numpy(_l2(R["cg"])).to(torch.float16)
        p["bank_mm"] = torch.from_numpy(_l2(R["m_m"][fm])).to(torch.float16)
        p["bank_um"] = torch.from_numpy(_l2(R["u_m"][fm])).to(torch.float16)
        self.phys = p

    @torch.no_grad()
    def extract_all_stats(self, pk: Dict[str, np.ndarray], dev: torch.device) -> Dict[str, np.ndarray]:
        R = extract_manifold_reps(pk)
        p = self.phys
        vj = np.concatenate([R["v_cls"], R["v_ctr"]], axis=-1)
        aj = np.concatenate([R["cg"], _l2(R["wa_m"])], axis=-1)
        N = len(R["v_cls"])

        st: Dict[str, np.ndarray] = {}
        st["V_maha_cls"] = _gpu_eval_prec(R["v_cls"], p["p_vcls"], dev, "P_full")
        st["V_ortho_cls"] = _gpu_eval_prec(R["v_cls"], p["p_vcls"], dev, "P_ortho")
        st["V_maha_ctr"] = _gpu_eval_prec(R["v_ctr"], p["p_vctr"], dev, "P_full")
        st["V_maha_cb"] = _gpu_eval_prec(R["v_cb"], p["p_vcb"], dev, "P_full")
        st["V_knn_cls"], st["V_tan_cls"] = _gpu_knn_tan(R["v_cls"], p["bank_vcls"].to(dev, dtype=torch.float32))
        st["V_kin_r"], st["V_kin_m"] = _gpu_eval_pca(p["p_vkin"], R["v_kin"], dev)
        st["V_ct_vel"] = R["sc"][:, 0].astype(np.float64)

        st["A_maha_clap"] = _gpu_eval_prec(R["cg"], p["p_cg"], dev, "P_full")
        st["A_maha_wa"] = _gpu_eval_prec(R["wa_m"], p["p_wa"], dev, "P_full")
        st["A_maha_wasd"] = _gpu_eval_prec(R["wa_sd"], p["p_wasd"], dev, "P_full")
        st["A_knn_clap"], st["A_tan_clap"] = _gpu_knn_tan(R["cg"], p["bank_cg"].to(dev, dtype=torch.float32))

        st["S_maha_agv"] = _gpu_eval_ridge_prec(vj, R["cg"], p["r_agv"], dev)
        st["S_maha_vga"] = _gpu_eval_ridge_prec(aj, R["v_cls"], p["r_vga"], dev)
        st["S_maha_wagv"] = _gpu_eval_ridge_prec(vj, R["wa_m"], p["r_wagv"], dev)
        st["S_pcmi_av"] = st["S_maha_agv"] - st["A_maha_clap"]
        st["S_pcmi_va"] = st["S_maha_vga"] - st["V_maha_cls"]
        st["S_pcmi_wav"] = st["S_maha_wagv"] - st["A_maha_wa"]
        st["S_w4_sync"] = _gpu_eval_ridge_prec(R["s4"].reshape(N * 4, 768), R["cw"].reshape(N * 4, 512), p["r_w4"], dev).reshape(N, 4).mean(1)
        st["S_cc_cg"] = 0.5 * (_gpu_eval_ridge_cos(vj, R["cg"], p["W_v2cg"], dev) + _gpu_eval_ridge_cos(R["cg"], vj, p["W_cg2v"], dev))
        st["S_cc_all"] = 0.5 * (_gpu_eval_ridge_cos(vj, aj, p["W_v2a"], dev) + _gpu_eval_ridge_cos(aj, vj, p["W_a2v"], dev))
        st["S_cc_fc"] = 0.5 * (_gpu_eval_ridge_cos(vj, aj, p["W_v2a_fc"], dev) + _gpu_eval_ridge_cos(aj, vj, p["W_a2v_fc"], dev))

        js_l = []
        wvm, wam = p["w_vm"], p["w_am"]
        for i in range(0, N, 2048):
            zv = (torch.from_numpy(vj[i : i + 2048]).to(dev) - wvm["mu"].to(dev)) / wvm["sd"].to(dev)
            za = (torch.from_numpy(aj[i : i + 2048]).to(dev) - wam["mu"].to(dev)) / wam["sd"].to(dev)
            js_l.append(torch.cat([zv @ wvm["proj"].to(dev), za @ wam["proj"].to(dev)], dim=-1).cpu().numpy())
        st["S_js_r"], _ = _gpu_eval_pca(p["p_js"], np.concatenate(js_l, axis=0).astype(np.float32), dev)

        st["M_kin_r"], st["M_kin_m"] = _gpu_eval_pca(p["p_mkin"], R["m_kin"], dev)
        st["M_maha_msu"] = _gpu_eval_prec(R["m_su"], p["p_msu"], dev, "P_full")
        st["M_cond_m_u"] = _gpu_eval_ridge_prec(R["u_m"], R["m_m"], p["r_m_u"], dev)
        b_mm = p["bank_mm"].to(dev, dtype=torch.float32)
        b_um = p["bank_um"].to(dev, dtype=torch.float32)
        _, st["M_tan_m"] = _gpu_knn_tan(R["m_m"], b_mm)
        st["M_loc_m_u"] = _gpu_loc_cm(R["u_m"], R["m_m"], b_um, b_mm, k=32)
        st["M_nyq"] = R["sc"][:, 2].astype(np.float64)
        st["M_cos50"] = R["sc"][:, 3].astype(np.float64)

        # Evaluate all 4 Regime-Matched Causal Cholesky-RQS Martingale Flows!
        td = self.sub.transform_all(pk)
        st.update(eval_causal_flow_stats(self.flows["vo"].to(dev), td["y_vo"], td["x_vo"], td["c"], dev, "VO"))
        st.update(eval_causal_flow_stats(self.flows["ao"].to(dev), td["y_ao"], td["x_ao"], td["c"], dev, "AO"))
        st.update(eval_causal_flow_stats(self.flows["mf"].to(dev), td["y_mf"], td["x_mf"], td["c"], dev, "MF"))
        st.update(eval_causal_flow_stats(self.flows["af"].to(dev), td["y_af"], td["x_af"], td["c"], dev, "AF"))
        st.update(compute_scale_invariant_physics(pk))
        return st

    # ---- Calibration Helpers ----

    @staticmethod
    def _rg1_g(cal: np.ndarray, q: np.ndarray) -> np.ndarray:
        rs = np.sort(np.asarray(cal, dtype=np.float64))
        qv = np.asarray(q, dtype=np.float64)
        n = len(rs)
        r = 0.5 * (np.searchsorted(rs, qv, "left") + np.searchsorted(rs, qv, "right"))
        u = np.clip((r + 0.5) / (n + 1.0), 1.0 / (2 * n + 2), 1.0 - 1.0 / (2 * n + 2))
        z = _p2z(u)
        q50, q95 = float(np.median(rs)), float(np.quantile(rs, 0.95))
        sc = max((q95 - q50) / TAU_95, 1e-4)
        return np.clip(np.where(z > TAU_95, np.maximum(TAU_95, (qv - q50) / sc), z), -4.5, 10.0)

    @staticmethod
    def _rgs_g(cal: np.ndarray, q: np.ndarray) -> np.ndarray:
        rs = np.sort(np.asarray(cal, dtype=np.float64))
        qv = np.asarray(q, dtype=np.float64)
        n = len(rs)
        r = 0.5 * (np.searchsorted(rs, qv, "left") + np.searchsorted(rs, qv, "right"))
        u = np.clip((r + 0.5) / (n + 1.0), 1.0 / (2 * n + 2), 1.0 - 1.0 / (2 * n + 2))
        z = _p2z(u)
        q50, q95, q05 = float(np.median(rs)), float(np.quantile(rs, 0.95)), float(np.quantile(rs, 0.05))
        shi, slo = max((q95 - q50) / TAU_95, 1e-4), max((q50 - q05) / TAU_95, 1e-4)
        z = np.where(z > TAU_95, np.maximum(TAU_95, (qv - q50) / shi), z)
        z = np.where(z < -TAU_95, np.minimum(-TAU_95, (qv - q50) / slo), z)
        return np.clip(z, -10.0, 10.0)

    @staticmethod
    def _wq(vals: np.ndarray, W: np.ndarray, q: float) -> np.ndarray:
        o = np.argsort(vals)
        vs, Ws = vals[o], W[:, o]
        return vs[np.clip(np.argmax(np.cumsum(Ws, axis=1) >= q, axis=1), 0, len(vs) - 1)]

    @classmethod
    def _rg1_l(cls, rv: np.ndarray, W: np.ndarray, qv: np.ndarray) -> np.ndarray:
        u = np.sum(W * ((rv[None, :] < qv[:, None]) + 0.5 * (rv[None, :] == qv[:, None])), axis=1)
        ess = 1.0 / np.sum(W ** 2, axis=1)
        eps = 0.5 / np.maximum(ess, 10.0)
        z = _p2z(np.clip(u, eps, 1.0 - eps))
        q50, q95 = cls._wq(rv, W, 0.50), cls._wq(rv, W, 0.95)
        sc = np.maximum((q95 - q50) / TAU_95, 1e-4)
        return np.clip(np.where(z > TAU_95, np.maximum(TAU_95, (qv - q50) / sc), z), -4.5, 10.0)

    @classmethod
    def _rgs_l(cls, rv: np.ndarray, W: np.ndarray, qv: np.ndarray) -> np.ndarray:
        u = np.sum(W * ((rv[None, :] < qv[:, None]) + 0.5 * (rv[None, :] == qv[:, None])), axis=1)
        ess = 1.0 / np.sum(W ** 2, axis=1)
        eps = 0.5 / np.maximum(ess, 10.0)
        z = _p2z(np.clip(u, eps, 1.0 - eps))
        q50, q95, q05 = cls._wq(rv, W, 0.50), cls._wq(rv, W, 0.95), cls._wq(rv, W, 0.05)
        shi, slo = np.maximum((q95 - q50) / TAU_95, 1e-4), np.maximum((q50 - q05) / TAU_95, 1e-4)
        z = np.where(z > TAU_95, np.maximum(TAU_95, (qv - q50) / shi), z)
        z = np.where(z < -TAU_95, np.minimum(-TAU_95, (qv - q50) / slo), z)
        return np.clip(z, -10.0, 10.0)

    @staticmethod
    def _wpval_upper(s_cal: np.ndarray, w_cal: np.ndarray, s_q: np.ndarray) -> np.ndarray:
        w = np.asarray(w_cal, dtype=np.float64)
        w = w / max(float(w.mean()), 1e-8)
        denom = float(w.sum()) + 1.0
        o = np.argsort(s_cal)
        rs, ws = np.asarray(s_cal, dtype=np.float64)[o], w[o]
        suff = np.concatenate([np.cumsum(ws[::-1])[::-1], [0.0]])
        idx = np.searchsorted(rs, np.asarray(s_q, dtype=np.float64), side="left")
        return np.clip((1.0 + suff[idx]) / denom, 1.0 / (denom + 1.0), 1.0 - 1.0 / (denom + 1.0))

    @staticmethod
    def _loc_pval(rs: np.ndarray, Wr: np.ndarray, qs: np.ndarray) -> np.ndarray:
        return np.clip((1.0 + np.sum(Wr * (rs[None, :] >= qs[:, None]), axis=1)) / (1.0 + np.sum(Wr, axis=1)), 1e-4, 1.0 - 1e-4)

    def _k_face(self, lf_ref_n: np.ndarray, w_ref: np.ndarray, lf_q_n: np.ndarray, norm: bool = True, min_k: int = 28) -> np.ndarray:
        d2 = (lf_q_n[:, None] - lf_ref_n[None, :]) ** 2
        kk = min(min_k, len(lf_ref_n) - 1)
        dk = np.sqrt(np.partition(d2, kk, axis=1)[:, kk])
        h = np.maximum(self.cfg.face_bw, dk / 1.35)[:, None]
        W = np.exp(-0.5 * d2 / (h ** 2)) * w_ref[None, :]
        if norm:
            W = W + 1e-15
            return W / W.sum(axis=1, keepdims=True)
        return W

    def _raw_open_streams(self, st: Dict[str, np.ndarray], mode: str = "full") -> Dict[str, np.ndarray]:
        ref = self.cal["ref_op"]
        v_flow = [
            _sp(np.abs(self._rgs_g(ref["VO_nll_ar"], st["VO_nll_ar"])) - 0.6745),
            _sp(np.abs(self._rgs_g(ref["MF_wh_ar_b2"], st["MF_wh_ar_b2"])) - 0.6745),
            _sp(self._rg1_g(ref["MF_white_ar_b2"], st["MF_white_ar_b2"])),
        ]
        a_flow = [
            _sp(np.abs(self._rgs_g(ref["AO_nll_ar"], st["AO_nll_ar"])) - 0.6745),
            _sp(np.abs(self._rgs_g(ref["AO_white_ar_all"], st["AO_white_ar_all"])) - 0.6745),
            _sp(np.abs(self._rgs_g(ref["AF_white_ar_b2"], st["AF_white_ar_b2"])) - 0.6745),
        ]
        s_flow = [
            _sp(np.abs(self._rgs_g(ref["AO_wh_cr_b1"], st["AO_wh_cr_b1"])) - 0.6745),
            _sp(self._rg1_g(ref["VO_pcmi_all"], st["VO_pcmi_all"])),
        ]
        if mode == "flow_only":
            v_c, a_c, s_c = v_flow, a_flow, s_flow
        else:
            v_c = [_sp(self._rg1_g(ref[k], st[k])) for k in ("V_maha_cls", "V_ortho_cls", "V_maha_ctr", "V_maha_cb")]
            if mode != "no_knn":
                v_c += [_sp(self._rg1_g(ref["V_tan_cls"], st["V_tan_cls"])), _sp(self._rg1_g(ref["V_knn_cls"], st["V_knn_cls"]))]
            if mode != "no_flow":
                v_c += v_flow
            a_c = [_sp(self._rg1_g(ref[k], st[k])) for k in ("A_maha_clap", "A_maha_wa", "A_maha_wasd")]
            if mode != "no_knn":
                a_c += [_sp(self._rg1_g(ref["A_knn_clap"], st["A_knn_clap"])), _sp(self._rg1_g(ref["A_tan_clap"], st["A_tan_clap"]))]
            if mode != "no_flow":
                a_c += a_flow
            s_c = [_sp(self._rg1_g(ref[k], st[k])) for k in ("S_maha_agv", "S_maha_vga", "S_w4_sync", "S_cc_cg", "S_cc_all", "S_js_r")]
            if mode != "no_flow":
                s_c += s_flow
        return {"V": np.mean(np.column_stack(v_c), 1), "A": np.mean(np.column_stack(a_c), 1), "S": np.mean(np.column_stack(s_c), 1)}

    def _raw_face_streams(self, st: Dict[str, np.ndarray], lfn: np.ndarray, mode: str = "full") -> Dict[str, np.ndarray]:
        ref = self.cal["ref_fc"]
        Wf = self._k_face(self.cal["lfn0_fc"], self.cal["wfc0"], lfn, norm=True, min_k=28)
        kp = self.cfg.kappa

        m_flow = [
            _sp(np.abs(self._rgs_l(ref["VO_nll_ar"], Wf, st["VO_nll_ar"])) - 0.6745),
            _sp(np.abs(self._rgs_l(ref["VO_wh_ar_all"], Wf, st["VO_wh_ar_all"])) - 0.6745),
            _sp(np.abs(self._rgs_l(ref["MF_wh_ar_b2"], Wf, st["MF_wh_ar_b2"])) - 0.6745),
            _sp(self._rg1_l(ref["MF_white_ar_all"], Wf, st["MF_white_ar_all"])),
            _sp(self._rg1_l(ref["M_rad_mu_ratio"], Wf, st["M_rad_mu_ratio"])),
            _sp(self._rg1_l(ref["M_hurst_3_1"], Wf, st["M_hurst_3_1"])),
        ]
        sf_flow = [
            _sp(self._rg1_l(ref["MF_pcmi_all"], Wf, st["MF_pcmi_all"])),
            _sp(self._rg1_l(ref["MF_pcmi_b2"], Wf, st["MF_pcmi_b2"])),
            _sp(self._rg1_l(ref["AF_pcmi_all"], Wf, st["AF_pcmi_all"])),
            _sp(self._rg1_l(ref["AF_pcmi_b2"], Wf, st["AF_pcmi_b2"])),
            _sp(self._rg1_l(ref["AF_white_ar_all"], Wf, st["AF_white_ar_all"])),
            _sp(self._rg1_l(ref["AF_wh_ar_b2"], Wf, st["AF_wh_ar_b2"])),
        ]
        if mode == "flow_only":
            m_c, sf_c = m_flow, sf_flow
        else:
            m_c = [
                _dz(self._rgs_l(ref["M_kin_r"], Wf, st["M_kin_r"]), kp),
                _dz(self._rgs_l(ref["M_kin_m"], Wf, st["M_kin_m"]), kp),
                _dz(self._rgs_l(ref["V_kin_r"], Wf, st["V_kin_r"]), kp),
                _dz(self._rgs_l(ref["V_kin_m"], Wf, st["V_kin_m"]), kp),
                _dz(self._rgs_l(ref["V_ct_vel"], Wf, st["V_ct_vel"]), kp),
                _sp(self._rg1_l(ref["M_maha_msu"], Wf, st["M_maha_msu"])),
                _sp(self._rg1_l(ref["M_cond_m_u"], Wf, st["M_cond_m_u"])),
                _dz(self._rgs_l(ref["M_nyq"], Wf, st["M_nyq"]), kp),
                _dz(self._rgs_l(ref["M_cos50"], Wf, st["M_cos50"]), kp),
            ]
            if mode != "no_knn":
                m_c += [_sp(self._rg1_l(ref["M_tan_m"], Wf, st["M_tan_m"])), _sp(self._rg1_l(ref["M_loc_m_u"], Wf, st["M_loc_m_u"]))]
            if mode != "no_flow":
                m_c += m_flow
            sf_c = [_sp(self._rg1_l(ref[k], Wf, st[k])) for k in ("S_maha_agv", "S_maha_vga", "S_pcmi_av", "S_pcmi_va", "S_pcmi_wav", "S_w4_sync", "S_cc_cg", "S_cc_all", "S_cc_fc")]
            if mode != "no_flow":
                sf_c += sf_flow
        return {"M": np.mean(np.column_stack(m_c), 1), "S": np.mean(np.column_stack(sf_c), 1)}

    def _fit_calibration_for_mode(
        self,
        st0: Dict[str, np.ndarray], pk0: Dict[str, np.ndarray], src0: np.ndarray,
        st1: Dict[str, np.ndarray], pk1: Dict[str, np.ndarray], src1: np.ndarray,
        st2: Dict[str, np.ndarray], pk2: Dict[str, np.ndarray], src2: np.ndarray,
        border_aware: bool = True,
        mode: str = "full",
    ) -> Dict:
        """Fit strictly 3-way disjoint calibration (`N_val -> N_std -> N_conf`) for one variant."""
        gf0 = g_face_gate(pk0, border_aware=border_aware, bd_thresh=self.cfg.bd_thresh)
        gf1 = g_face_gate(pk1, border_aware=border_aware, bd_thresh=self.cfg.bd_thresh)
        gf2 = g_face_gate(pk2, border_aware=border_aware, bd_thresh=self.cfg.bd_thresh)

        def _omw(src, gf):
            is_op = (gf < 0.50) & np.isin(src, ["HarmonySet", "VGGSound", "GreatestHits"])
            ss = src[is_op]
            w = np.zeros(len(ss), dtype=np.float64)
            mh = ss == "HarmonySet"
            w[mh] = self.cfg.pi_op_hm / max(mh.sum(), 1)
            w[~mh] = (1.0 - self.cfg.pi_op_hm) / max((~mh).sum(), 1)
            return is_op, w / (w.mean() + 1e-12)

        def _fmw(src, gf):
            is_fc = gf >= 0.50
            ss = src[is_fc]
            w = np.zeros(len(ss), dtype=np.float64)
            mt, mc, ml = ss == "TalkVid", ss == "TalkVid_TightCrop", ss == "LAVDF_Real"
            mw = (ss == "HarmonySet") | (ss == "VGGSound")
            w[mt] = 1.0
            w[mc] = 1.0
            w[ml] = max(mc.sum(), 1) / max(ml.sum(), 1)
            ww = self.cfg.w_wild_in_face
            if ww > 0 and mw.any():
                w[mw] = (ww / max(1.0 - ww, 1e-4)) * (w[mt].sum() / max(mw.sum(), 1))
            pos = w > 0
            m_out = np.zeros(len(src), dtype=bool)
            m_out[np.where(is_fc)[0][pos]] = True
            wp = w[pos]
            return m_out, wp / (np.median(wp) + 1e-12)

        op0, _ = _omw(src0, gf0)
        op1, wop1 = _omw(src1, gf1)
        op2, wop2 = _omw(src2, gf2)
        fc0, wfc0 = _fmw(src0, gf0)
        fc1, wfc1 = _fmw(src1, gf1)
        fc2, wfc2 = _fmw(src2, gf2)

        lf0 = np.log(np.clip(pk0["far"].astype(np.float64), 1e-3, 1.0))
        lf_mu, lf_sd = float(lf0[fc0].mean()), float(lf0[fc0].std() + 1e-4)
        lfn0_fc = (lf0[fc0] - lf_mu) / lf_sd
        lfn1_fc = (np.log(np.clip(pk1["far"].astype(np.float64), 1e-3, 1.0))[fc1] - lf_mu) / lf_sd
        lfn2_fc = (np.log(np.clip(pk2["far"].astype(np.float64), 1e-3, 1.0))[fc2] - lf_mu) / lf_sd

        cal_d = {
            "ref_op": {k: v[op0].astype(np.float64) for k, v in st0.items()},
            "ref_fc": {k: v[fc0].astype(np.float64) for k, v in st0.items()},
            "lf_mu": lf_mu, "lf_sd": lf_sd,
            "lfn0_fc": lfn0_fc, "wfc0": wfc0,
            "lfn1_fc": lfn1_fc, "wfc1": wfc1, "wop1": wop1,
            "lfn2_fc": lfn2_fc, "wfc2": wfc2, "wop2": wop2,
            "border_aware": border_aware, "mode": mode,
        }
        self.cal = cal_d

        # Stage 1 stream references on disjoint `N_std`
        os1 = self._raw_open_streams(st1, mode=mode)
        lfn1_all = (np.log(np.clip(pk1["far"].astype(np.float64), 1e-3, 1.0)) - lf_mu) / lf_sd
        fs1 = self._raw_face_streams(st1, lfn1_all, mode=mode)
        cal_d["os1"] = {k: os1[k][op1] for k in ("V", "A", "S")}
        cal_d["fs1"] = {k: fs1[k][fc1] for k in ("M", "S")}

        # Stage 2 final conformal references on untouched `N_conf`
        oc2, fc2_all, _ = self._raw_regime_scores(st2, pk2, cal_d)
        cal_d["oc2"] = oc2[op2]
        cal_d["fc2"] = fc2_all[fc2]
        return cal_d

    def _raw_regime_scores(self, st: Dict[str, np.ndarray], pk: Dict[str, np.ndarray], cal_d: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.cal = cal_d
        mode = cal_d["mode"]
        def _lse(zl):
            M = np.column_stack(zl)
            mx = M.max(1)
            return mx + np.log(np.mean(np.exp(M - mx[:, None]), axis=1))

        os_q = self._raw_open_streams(st, mode=mode)
        oc_q = _lse([_p2z(1.0 - self._wpval_upper(cal_d["os1"][k], cal_d["wop1"], os_q[k])) for k in ("V", "A", "S")])

        lfn = (np.log(np.clip(pk["far"].astype(np.float64), 1e-3, 1.0)) - cal_d["lf_mu"]) / cal_d["lf_sd"]
        fs_q = self._raw_face_streams(st, lfn, mode=mode)
        W1 = self._k_face(cal_d["lfn1_fc"], cal_d["wfc1"], lfn, norm=False, min_k=25)
        fc_q = _lse([_p2z(1.0 - self._loc_pval(cal_d["fs1"][k], W1, fs_q[k])) for k in ("M", "S")])
        return oc_q, fc_q, lfn

    def score_from_stats(self, st: Dict[str, np.ndarray], pk: Dict[str, np.ndarray], cal_d: Optional[Dict] = None) -> Dict[str, np.ndarray]:
        cd = cal_d or self.cal
        g = g_face_gate(pk, border_aware=cd["border_aware"], bd_thresh=self.cfg.bd_thresh)
        oc_q, fc_q, lfn = self._raw_regime_scores(st, pk, cd)
        po = self._wpval_upper(cd["oc2"], cd["wop2"], oc_q)
        W2 = self._k_face(cd["lfn2_fc"], cd["wfc2"], lfn, norm=False, min_k=25)
        pf = self._loc_pval(cd["fc2"], W2, fc_q)
        zo, zf = _p2z(1.0 - po), _p2z(1.0 - pf)
        score = (1.0 - g) * _sp(zo) + g * _sp(zf) - float(_sp(TAU_95))
        return {"score": score, "z_open": zo, "z_face": zf, "g_face": g, "nll_mf": st["MF_nll_ar"]}

    def fit(
        self,
        pk_fit: Dict[str, np.ndarray],
        pk_val: Dict[str, np.ndarray], src_val: np.ndarray,
        pk_std: Dict[str, np.ndarray], src_std: np.ndarray,
        pk_cnf: Dict[str, np.ndarray], src_cnf: np.ndarray,
        dev: torch.device,
        tag: str = "Full",
    ) -> Tuple[Dict, Dict, Dict, Dict]:
        """Train all 4 upgraded Causal Flows + Full-Rank Physics + Disjoint 3-Way Calibration."""
        t0 = time.time()
        gf_fit = g_face_gate(pk_fit, border_aware=True, bd_thresh=self.cfg.bd_thresh)
        gf_val = g_face_gate(pk_val, border_aware=True, bd_thresh=self.cfg.bd_thresh)

        print(f"\n>>> [M-CTF v3 `{tag}`] Fitting Subspaces & 4 Regime-Matched Causal Cholesky-RQS Flows (N_fit={len(gf_fit)})...", flush=True)
        self.sub.fit(pk_fit, gf_fit, seed=self.cfg.seed)
        td_tr = self.sub.transform_all(pk_fit)
        td_va = self.sub.transform_all(pk_val)

        op_tr, fc_tr = gf_fit < 0.50, gf_fit >= 0.45
        op_va, fc_va = gf_val < 0.50, gf_val >= 0.45

        flow_specs = [
            ("vo", "V_open(48D)", CausalFlowConfig(d_target=48, d_split1=12, d_cross=34, d_cond=4, t_target=31, t_cross=49, cross_window=4, d_model=144, n_layers=3, n_heads=4, epochs=self.cfg.flow_epochs, batch_size=self.cfg.flow_bs, lr=self.cfg.flow_lr, seed=self.cfg.seed + 1), op_tr, op_va),
            ("ao", "A_open(40D)", CausalFlowConfig(d_target=40, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=31, cross_window=4, d_model=144, n_layers=3, n_heads=4, epochs=self.cfg.flow_epochs, batch_size=self.cfg.flow_bs, lr=self.cfg.flow_lr, seed=self.cfg.seed + 2), op_tr, op_va),
            ("mf", "M_face(48D)", CausalFlowConfig(d_target=48, d_split1=12, d_cross=42, d_cond=4, t_target=49, t_cross=49, cross_window=4, d_model=160, n_layers=3, n_heads=4, epochs=self.cfg.flow_epochs, batch_size=self.cfg.flow_bs, lr=self.cfg.flow_lr, seed=self.cfg.seed + 3), fc_tr, fc_va),
            ("af", "A_face(36D)", CausalFlowConfig(d_target=36, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=49, cross_window=4, d_model=144, n_layers=3, n_heads=4, epochs=self.cfg.flow_epochs, batch_size=self.cfg.flow_bs, lr=self.cfg.flow_lr, seed=self.cfg.seed + 4), fc_tr, fc_va),
        ]
        flow_logs = {}
        for key, lbl, fcfg, mtr, mva in flow_specs:
            mdl, lg = train_causal_flow(
                td_tr[f"y_{key}"][mtr], td_tr[f"x_{key}"][mtr], td_tr["c"][mtr],
                td_va[f"y_{key}"][mva], td_va[f"x_{key}"][mva], td_va["c"][mva],
                fcfg, dev, label=f"{tag}:{lbl}",
            )
            self.flows[key] = mdl.cpu()
            self.flow_cfgs[key] = fcfg
            flow_logs[key] = lg
        del td_tr, td_va
        gc.collect()

        print(f">>> [M-CTF v3 `{tag}`] Fitting Full-Rank GPU Precision + Local Tangent + Kinematics...", flush=True)
        R_fit = extract_manifold_reps(pk_fit)
        self._fit_physics(R_fit, gf_fit, dev)
        del R_fit
        gc.collect()

        print(f">>> [M-CTF v3 `{tag}`] Extracting OOS calibration stats (val/std/conf)...", flush=True)
        st_val = self.extract_all_stats(pk_val, dev)
        st_std = self.extract_all_stats(pk_std, dev)
        st_cnf = self.extract_all_stats(pk_cnf, dev)

        # Primary locked calibration (`Border-Aware Full`)
        cal_pf = self._fit_calibration_for_mode(st_val, pk_val, src_val, st_std, pk_std, src_std, st_cnf, pk_cnf, src_cnf, border_aware=False, mode="full")
        cal_bd_full = self._fit_calibration_for_mode(st_val, pk_val, src_val, st_std, pk_std, src_std, st_cnf, pk_cnf, src_cnf, border_aware=True, mode="full")
        self.cal_panfree = cal_pf
        self.cal = cal_bd_full
        print(f"  [M-CTF v3 `{tag}`] Complete fit in {time.time() - t0:.1f}s!", flush=True)
        return flow_logs, st_val, st_std, st_cnf

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "m_ctf_v3.1_aep_stage1_locked",
            "cfg": asdict(self.cfg),
            "subspace": self.sub.st,
            "flow_cfgs": {k: asdict(v) for k, v in self.flow_cfgs.items()},
            "flow_sds": {k: v.cpu().state_dict() for k, v in self.flows.items()},
            "phys": self.phys,
            "cal": self.cal,
            "cal_panfree": self.cal_panfree,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "MCTFv3FinalModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(MCTFv3FinalConfig(**payload["cfg"]))
        m.sub.st = payload["subspace"]
        for k, cd in payload["flow_cfgs"].items():
            fc = CausalFlowConfig(**cd)
            fl = CausalCholeskyRQSFlow(fc)
            fl.load_state_dict(payload["flow_sds"][k])
            fl.eval()
            m.flow_cfgs[k] = fc
            m.flows[k] = fl
        m.phys = payload["phys"]
        m.cal = payload["cal"]
        m.cal_panfree = payload.get("cal_panfree", {})
        return m

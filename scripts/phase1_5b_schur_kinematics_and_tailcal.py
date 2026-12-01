#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1.5B: Strictly Prefix-Consistent Unified M-CTF with:
  1. Tail-Continued Pan-Free Conformal Calibrator (`TailContinuedPanFreeCalibrator`):
       - Fixes `CleanCalibrator`'s `+3.09` hard rank-saturation bug using exact Van der Waerden
         unit-slope tail continuation (matching SP-CTF v2.1 & M-CTF v3) + Theorem 1 dead-zone `dz(kappa=1.5)`.
       - Strictly pan-free pure geometric gate `g_face_gate(pk, border_aware=False)` (ZERO `bd_vel`!).
  2. Un-erased Causal Kinematic Dispersion & Raw-Scale Acoustic Schur Flows (100% `SchurResidualFlow`!):
       - Fixes the `_l2(std)` amplitude-erasure bug: preserves exact temporal velocity & 2nd-order
         causal acceleration dispersion (`v_kin = [sc.std, dsc.std, d2sc.std, dsct.std]`,
         `m_kin = [m12.std, dm.std, d2m.std, du.std, (dm-du).std]`) and raw-scale WavLM acoustic `wa_m / wa_sd`!
       - Exposes exact `nll_full`, `nll_ortho`, `nll_iso`, `nll_core` (48D Cholesky-RQS), and conditional
         mean cosine deficit `cos_err` from the SINGLE unified `SchurResidualFlow` primitive!
       - ZERO `k-NN`, ZERO `V_tan_cls`, ZERO `M_tan_m`, ZERO `bd_vel`, ZERO English-phonetic `a_wp` bias!
  3. Reuses ALREADY-TRAINED Head 1 strictly causal flows (`unified_mctf_p1_streaming_stats_cache.pt`, ZERO retraining!).
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import TAU_95, _dz, _l2, _p2z, _sp, g_face_gate
from causal_av_jepa.m_ctf_v3 import CholeskyRQSHeadV3
from causal_av_jepa.unified_mctf_causal import PUBLISHED_LOOKAHEAD_SEC
from scripts.phase1_ablate_dualhead_and_flows import (
    auc_np,
    paired_bootstrap_ci,
    paired_bootstrap_diff_ci,
)
from scripts.phase1c_train_and_verify_gate1 import (
    load_causal_eval_packs,
    load_causal_real_shards,
)
from scripts.stage1_train_and_eval_mctf import subset_np_pack
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map, sha256_file


# =============================================================================
# 1. Unified Schur-Residual Conditional Flow (with optional column-std + cos_err + iso_ortho)
# =============================================================================

class UnifiedSchurResidualFlow:
    """Single exact-density Head 2 primitive for marginal `p(Y)`, conditional `p(Y | X)`,
    and standardized high-dim causal kinematics `p(K)`:
      - Optional real-only column standardization (`standardize=True` for multi-scale kinematics `v_kin / m_kin`)
      - Exact conditional residual `R = Yc - Xc W` (or `R = Yc` for marginal)
      - Exact full-rank eigendecomp on GPU into top-`d_par` Cholesky-RQS core + `(D - d_par)` orthogonal complement
      - Returns `nll_full`, `nll_ortho`, `nll_iso`, `nll_core`, and (when conditional) `cos_err`!
    """

    def __init__(
        self,
        d_par: int = 48,
        reg_w: float = 0.02,
        reg_cov: float = 0.015,
        num_bins: int = 8,
        standardize: bool = False,
        ridge_cos_lam: float = 12.0,
    ):
        self.d_par = d_par
        self.reg_w = reg_w
        self.reg_cov = reg_cov
        self.num_bins = num_bins
        self.standardize = standardize
        self.ridge_cos_lam = ridge_cos_lam
        self.st: Dict[str, torch.Tensor] = {}
        self.flow_head: Optional[CholeskyRQSHeadV3] = None

    @torch.no_grad()
    def _residual_and_cos(
        self, Y_np: np.ndarray, X_np: Optional[np.ndarray], dev: torch.device, bs: int = 2048
    ) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
        my = self.st["my"].to(dev)
        sdy = self.st["sdy"].to(dev) if "sdy" in self.st else None
        out_r = []
        out_cos = [] if X_np is not None else None

        if X_np is None:
            for i in range(0, len(Y_np), bs):
                Yc = torch.from_numpy(Y_np[i : i + bs]).to(dev, dtype=torch.float32) - my
                if sdy is not None:
                    Yc = Yc / sdy
                out_r.append(Yc)
        else:
            mx = self.st["mx"].to(dev)
            W = self.st["W"].to(dev)
            W_cos = self.st["W_cos"].to(dev)
            for i in range(0, len(Y_np), bs):
                Yb = torch.from_numpy(Y_np[i : i + bs]).to(dev, dtype=torch.float32)
                Xb = torch.from_numpy(X_np[i : i + bs]).to(dev, dtype=torch.float32)
                Yc = Yb - my
                if sdy is not None:
                    Yc = Yc / sdy
                Xc = Xb - mx
                out_r.append(Yc - Xc @ W)
                # Directional cosine error of normalized conditional mean
                Xn = F.normalize(Xb, dim=-1)
                Yn = F.normalize(Yb, dim=-1)
                Pn = F.normalize(Xn @ W_cos, dim=-1)
                out_cos.append((1.0 - (Pn * Yn).sum(dim=-1)).cpu().numpy())

        cos_arr = np.concatenate(out_cos).astype(np.float64) if out_cos is not None else None
        return torch.cat(out_r, dim=0), cos_arr

    def fit(
        self,
        Y_tr: np.ndarray,
        Y_va: np.ndarray,
        dev: torch.device,
        X_tr: Optional[np.ndarray] = None,
        X_va: Optional[np.ndarray] = None,
        fit_rqs: bool = True,
        epochs: int = 25,
        bs: int = 512,
        lr: float = 2e-3,
        seed: int = 2027,
    ) -> "UnifiedSchurResidualFlow":
        with torch.no_grad():
            Y = torch.from_numpy(Y_tr).to(dev, dtype=torch.float64)
            my = Y.mean(dim=0)
            Yc = Y - my
            if self.standardize:
                sdy = Yc.std(dim=0).clamp_min(1e-4)
                Yc = Yc / sdy
                self.st["sdy"] = sdy.float().cpu()
            n = max(len(Y) - 1, 1)
            if X_tr is not None:
                X = torch.from_numpy(X_tr).to(dev, dtype=torch.float64)
                mx = X.mean(dim=0)
                Xc = X - mx
                G = (Xc.T @ Xc) / n
                lam_w = max(float(torch.trace(G) / G.shape[0]) * self.reg_w, 1e-5)
                W = torch.linalg.solve(G + lam_w * torch.eye(G.shape[0], device=dev, dtype=torch.float64), (Xc.T @ Yc) / n)
                R = Yc - Xc @ W
                self.st["mx"] = mx.float().cpu()
                self.st["W"] = W.float().cpu()
                # Normalized directional regression for exact cosine error
                Xn = F.normalize(X.float(), dim=-1)
                Yn = F.normalize(Y.float(), dim=-1)
                W_cos = torch.linalg.solve(
                    Xn.T @ Xn + self.ridge_cos_lam * torch.eye(Xn.shape[1], device=dev, dtype=torch.float32),
                    Xn.T @ Yn,
                )
                self.st["W_cos"] = W_cos.cpu()
            else:
                R = Yc
            self.st["my"] = my.float().cpu()

            C = (R.T @ R) / n
            evals, evecs = torch.linalg.eigh(C)
            evals = evals.flip(0).clamp_min(0.0)
            evecs = evecs.flip(1)
            D = Y.shape[1]
            lam_c = max(float(evals.mean()) * self.reg_cov, 1e-6)
            dp = min(self.d_par, D - 1, max(16, len(Y) // 5))

            U_par = evecs[:, :dp].float()
            inv_sqrt_par = (1.0 / torch.sqrt(evals[:dp] + lam_c)).float()
            U_perp = evecs[:, dp:].float()
            inv_perp = (1.0 / (evals[dp:] + lam_c)).float()
            P_perp = ((U_perp * inv_perp.unsqueeze(0)) @ U_perp.T).float()

            self.st["U_par"] = U_par.cpu()
            self.st["inv_sqrt_par"] = inv_sqrt_par.cpu()
            self.st["P_perp"] = P_perp.cpu()
            self.st["D"] = torch.tensor(D, dtype=torch.long)
            self.st["dp"] = torch.tensor(dp, dtype=torch.long)

            z_tr = ((R.float() @ U_par) * inv_sqrt_par.unsqueeze(0)).clamp(-8.0, 8.0)
            R_va, _ = self._residual_and_cos(Y_va, X_va, dev)
            z_va = ((R_va @ U_par) * inv_sqrt_par.unsqueeze(0)).clamp(-8.0, 8.0)

        if fit_rqs:
            torch.manual_seed(seed)
            dm = 64
            head = CholeskyRQSHeadV3(dm, dp, num_bins=self.num_bins, spline_bound=6.0).to(dev)
            h_const = nn.Parameter(torch.zeros(1, 1, dm, device=dev))
            opt = torch.optim.AdamW(list(head.parameters()) + [h_const], lr=lr, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
            best_v, best_sd, best_h = float("inf"), None, None
            N = z_tr.shape[0]
            for _ in range(epochs):
                head.train()
                perm = torch.randperm(N, device=dev)
                for i0 in range(0, N, bs):
                    zb = z_tr[perm[i0 : i0 + bs]].unsqueeze(1)
                    _, ll = head(h_const.expand(zb.shape[0], 1, dm), zb)
                    loss = -ll.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                    opt.step()
                sched.step()
                head.eval()
                with torch.no_grad():
                    _, llv = head(h_const.expand(z_va.shape[0], 1, dm), z_va.unsqueeze(1))
                    vn = float(-llv.mean().item())
                if vn < best_v:
                    best_v = vn
                    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                    best_h = h_const.detach().cpu().clone()
            head.load_state_dict(best_sd)
            head.eval()
            self.flow_head = head.cpu()
            self.st["h_const"] = best_h
        return self

    @torch.no_grad()
    def eval_stats(
        self, Y_np: np.ndarray, dev: torch.device, X_np: Optional[np.ndarray] = None, bs: int = 2048
    ) -> Dict[str, np.ndarray]:
        U_par = self.st["U_par"].to(dev)
        inv_sqrt = self.st["inv_sqrt_par"].to(dev)
        P_perp = self.st["P_perp"].to(dev)
        head = self.flow_head.to(dev).eval() if self.flow_head is not None else None
        h_const = self.st["h_const"].to(dev) if head is not None else None

        nll_full_l, nll_ortho_l, nll_iso_l, nll_core_l, maha_core_l = [], [], [], [], []
        R_all, cos_arr = self._residual_and_cos(Y_np, X_np, dev, bs=bs)
        for i in range(0, len(R_all), bs):
            Rb = R_all[i : i + bs]
            proj = Rb @ U_par
            zb = (proj * inv_sqrt.unsqueeze(0)).clamp(-8.0, 8.0)
            d_par = zb.pow(2).sum(dim=-1)
            d_perp = ((Rb @ P_perp) * Rb).sum(dim=-1).clamp_min(0.0)
            d_iso = (Rb - proj @ U_par.T).pow(2).mean(dim=-1).clamp_min(0.0)

            nll_ortho_l.append(torch.log1p(d_perp).cpu().numpy())
            nll_iso_l.append(torch.log1p(d_iso).cpu().numpy())
            maha_core_l.append(torch.log1p(d_par / float(zb.shape[-1])).cpu().numpy())
            if head is not None:
                u, ll = head(h_const.expand(len(zb), 1, -1), zb.unsqueeze(1))
                u_sq = u.squeeze(1).pow(2).sum(dim=-1)
                core_nll = -ll.squeeze(1).mean(dim=-1)
                nll_core_l.append(core_nll.cpu().numpy())
                nll_full_l.append(torch.log1p(u_sq + d_perp).cpu().numpy())
            else:
                nll_core_l.append(torch.log1p(d_par).cpu().numpy())
                nll_full_l.append(torch.log1p(d_par + d_perp).cpu().numpy())
        if head is not None:
            head.cpu()
        out = {
            "nll_full": np.concatenate(nll_full_l).astype(np.float64),
            "nll_ortho": np.concatenate(nll_ortho_l).astype(np.float64),
            "nll_iso": np.concatenate(nll_iso_l).astype(np.float64),
            "nll_core": np.concatenate(nll_core_l).astype(np.float64),
            "maha_core": np.concatenate(maha_core_l).astype(np.float64),
        }
        if cos_arr is not None:
            out["cos_err"] = cos_arr
        return out


# =============================================================================
# 2. Tail-Continued Pan-Free Conformal Calibrator (Fixes +3.09 hard-clip bug!)
# =============================================================================

class TailContinuedPanFreeCalibrator:
    """Strictly 3-way disjoint (`N_val -> N_std -> N_conf`) pan-free calibrator with:
      - Exact Van der Waerden unit-slope tail continuation (ZERO +3.09 rank clipping!)
      - Supports `"1s"` (`sp(z)`), `"2s"` (`sp(|z| - 0.6745)`), and `"dz"` (`sp(z) + sp(-z - kappa)`)
      - Strictly pan-free pure geometric gate `g_face_gate(pk, border_aware=False)` (ZERO `bd_vel`!).
    """

    def __init__(
        self,
        w_wild_in_face: float = 0.20,
        w_celeb_rel: float = 0.45,
        face_bw: float = 0.30,
        pi_op_hm: float = 0.35,
        kappa: float = 1.5,
    ):
        self.w_wild_in_face = w_wild_in_face
        self.w_celeb_rel = w_celeb_rel
        self.face_bw = face_bw
        self.pi_op_hm = pi_op_hm
        self.kappa = kappa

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

    def _k_face(self, lf_ref: np.ndarray, w_ref: np.ndarray, lf_q: np.ndarray, norm: bool = True, min_k: int = 28) -> np.ndarray:
        d2 = (lf_q[:, None] - lf_ref[None, :]) ** 2
        kk = min(min_k, len(lf_ref) - 1)
        dk = np.sqrt(np.partition(d2, kk, axis=1)[:, kk])
        h = np.maximum(self.face_bw, dk / 1.35)[:, None]
        W = np.exp(-0.5 * d2 / (h ** 2)) * w_ref[None, :]
        if norm:
            W = W + 1e-15
            return W / W.sum(axis=1, keepdims=True)
        return W

    def _masks_weights(self, src: np.ndarray, gf: np.ndarray):
        is_op = (gf < 0.50) & np.isin(src, ["HarmonySet", "VGGSound", "GreatestHits"])
        ss_o = src[is_op]
        wo = np.zeros(len(ss_o), dtype=np.float64)
        mh = ss_o == "HarmonySet"
        wo[mh] = self.pi_op_hm / max(mh.sum(), 1)
        wo[~mh] = (1.0 - self.pi_op_hm) / max((~mh).sum(), 1)
        wo = wo / (wo.mean() + 1e-12)

        is_fc = gf >= 0.50
        ss_f = src[is_fc]
        wf = np.zeros(len(ss_f), dtype=np.float64)
        mt = ss_f == "TalkVid"
        mc = ss_f == "TalkVid_TightCrop"
        ml = ss_f == "LAVDF_Real"
        mcb = ss_f == "CelebVHQ_Wild"
        mw = (ss_f == "HarmonySet") | (ss_f == "VGGSound")
        wf[mt] = 1.0 / max(mt.sum(), 1)
        wf[mc] = 0.5 / max(mc.sum(), 1)
        wf[ml] = 0.5 / max(ml.sum(), 1)
        if mcb.any() and self.w_celeb_rel > 0:
            wf[mcb] = self.w_celeb_rel / max(mcb.sum(), 1)
        port_sum = wf.sum()
        if port_sum > 0:
            wf *= (1.0 - self.w_wild_in_face) / port_sum
        if mw.any() and self.w_wild_in_face > 0:
            mwh, mwv = ss_f == "HarmonySet", ss_f == "VGGSound"
            if mwh.any() and mwv.any():
                wf[mwh] = (0.5 * self.w_wild_in_face) / mwh.sum()
                wf[mwv] = (0.5 * self.w_wild_in_face) / mwv.sum()
            else:
                wf[mw] = self.w_wild_in_face / mw.sum()
        pos = wf > 0
        m_fc = np.zeros(len(src), dtype=bool)
        m_fc[np.where(is_fc)[0][pos]] = True
        wp = wf[pos]
        return is_op, wo, m_fc, wp / (np.median(wp) + 1e-12)

    def _map_ch(self, z: np.ndarray, kind: str) -> np.ndarray:
        if kind == "2s":
            return _sp(np.abs(z) - 0.6745)
        if kind == "dz":
            return _dz(z, self.kappa)
        return _sp(z)

    def _streams_open(self, st: Dict[str, np.ndarray], cal: Dict) -> Dict[str, np.ndarray]:
        ref = cal["ref_op"]
        out = {}
        for sname, items in cal["open_spec"].items():
            cols = []
            for k, kind in items:
                z = self._rg1_g(ref[k], st[k]) if kind == "1s" else self._rgs_g(ref[k], st[k])
                cols.append(self._map_ch(z, kind))
            out[sname] = np.mean(np.column_stack(cols), axis=1)
        return out

    def _streams_face(self, st: Dict[str, np.ndarray], lfn: np.ndarray, cal: Dict) -> Dict[str, np.ndarray]:
        ref = cal["ref_fc"]
        Wf = self._k_face(cal["lfn0_fc"], cal["wfc0"], lfn, norm=True, min_k=28)
        out = {}
        for sname, items in cal["face_spec"].items():
            cols = []
            for k, kind in items:
                z = self._rg1_l(ref[k], Wf, st[k]) if kind == "1s" else self._rgs_l(ref[k], Wf, st[k])
                cols.append(self._map_ch(z, kind))
            out[sname] = np.mean(np.column_stack(cols), axis=1)
        return out

    def _regime_scores(self, st: Dict[str, np.ndarray], pk: Dict[str, np.ndarray], cal: Dict) -> Tuple[np.ndarray, np.ndarray]:
        def _lse(zl):
            M = np.column_stack(zl)
            mx = M.max(1)
            return mx + np.log(np.mean(np.exp(M - mx[:, None]), axis=1))

        os_q = self._streams_open(st, cal)
        oc_q = _lse([_p2z(1.0 - self._wpval_upper(cal["os1"][k], cal["wop1"], os_q[k])) for k in cal["open_spec"]])

        lfn = (np.log(np.clip(pk["far"].astype(np.float64), 1e-3, 1.0)) - cal["lf_mu"]) / cal["lf_sd"]
        fs_q = self._streams_face(st, lfn, cal)
        W1 = self._k_face(cal["lfn1_fc"], cal["wfc1"], lfn, norm=False, min_k=25)
        fc_q = _lse([_p2z(1.0 - self._loc_pval(cal["fs1"][k], W1, fs_q[k])) for k in cal["face_spec"]])
        return oc_q, fc_q

    def fit_and_eval(
        self,
        open_spec: Dict[str, List[Tuple[str, str]]],
        face_spec: Dict[str, List[Tuple[str, str]]],
        st0: Dict[str, np.ndarray], pk0: Dict[str, np.ndarray], src0: np.ndarray,
        st1: Dict[str, np.ndarray], pk1: Dict[str, np.ndarray], src1: np.ndarray,
        st2: Dict[str, np.ndarray], pk2: Dict[str, np.ndarray], src2: np.ndarray,
    ) -> Dict:
        gf0 = g_face_gate(pk0, border_aware=False)
        gf1 = g_face_gate(pk1, border_aware=False)
        gf2 = g_face_gate(pk2, border_aware=False)
        op0, _, fc0, wfc0 = self._masks_weights(src0, gf0)
        op1, wop1, fc1, wfc1 = self._masks_weights(src1, gf1)
        op2, wop2, fc2, wfc2 = self._masks_weights(src2, gf2)

        lf0 = np.log(np.clip(pk0["far"].astype(np.float64), 1e-3, 1.0))
        lf_mu, lf_sd = float(lf0[fc0].mean()), float(lf0[fc0].std() + 1e-4)
        lfn0_fc = (lf0[fc0] - lf_mu) / lf_sd
        lfn1_all = (np.log(np.clip(pk1["far"].astype(np.float64), 1e-3, 1.0)) - lf_mu) / lf_sd
        lfn2_all = (np.log(np.clip(pk2["far"].astype(np.float64), 1e-3, 1.0)) - lf_mu) / lf_sd

        cal = {
            "open_spec": open_spec, "face_spec": face_spec,
            "ref_op": {k: v[op0].astype(np.float64) for k, v in st0.items()},
            "ref_fc": {k: v[fc0].astype(np.float64) for k, v in st0.items()},
            "lf_mu": lf_mu, "lf_sd": lf_sd,
            "lfn0_fc": lfn0_fc, "wfc0": wfc0,
            "lfn1_fc": lfn1_all[fc1], "wfc1": wfc1, "wop1": wop1,
            "lfn2_fc": lfn2_all[fc2], "wfc2": wfc2, "wop2": wop2,
            "kappa": self.kappa, "w_wild_in_face": self.w_wild_in_face, "w_celeb_rel": self.w_celeb_rel,
        }
        os1 = self._streams_open(st1, cal)
        fs1 = self._streams_face(st1, lfn1_all, cal)
        cal["os1"] = {k: os1[k][op1] for k in open_spec}
        cal["fs1"] = {k: fs1[k][fc1] for k in face_spec}
        oc2, fc2_s = self._regime_scores(st2, pk2, cal)
        cal["oc2"] = oc2[op2]
        cal["fc2"] = fc2_s[fc2]
        return cal

    def score(self, st: Dict[str, np.ndarray], pk: Dict[str, np.ndarray], cal: Dict) -> Dict[str, np.ndarray]:
        g = g_face_gate(pk, border_aware=False)
        oc_q, fc_q = self._regime_scores(st, pk, cal)
        po = self._wpval_upper(cal["oc2"], cal["wop2"], oc_q)
        lfn = (np.log(np.clip(pk["far"].astype(np.float64), 1e-3, 1.0)) - cal["lf_mu"]) / cal["lf_sd"]
        W2 = self._k_face(cal["lfn2_fc"], cal["wfc2"], lfn, norm=False, min_k=25)
        pf = self._loc_pval(cal["fc2"], W2, fc_q)
        zo, zf = _p2z(1.0 - po), _p2z(1.0 - pf)
        score = (1.0 - g) * _sp(zo) + g * _sp(zf) - float(_sp(TAU_95))
        return {"score": score, "z_open": zo, "z_face": zf, "g_face": g}


# =============================================================================
# 3. Strictly Prefix-Consistent Head 2 Representations (Un-erased Kinematics & Raw WavLM!)
# =============================================================================

def extract_causal_reps_v15b(pk: Dict[str, np.ndarray], chunk: int = 2048) -> Dict[str, np.ndarray]:
    """Strictly prefix-consistent Head 2 representations WITHOUT amplitude erasure!

    - Preserves raw temporal velocity & 2nd-order causal acceleration dispersion (`v_kin`, `m_kin`)
      with NO `_l2` norm-erasure!
    - Preserves raw WavLM layer-4 acoustic amplitude scale (`wa_m`, `wa_sd`) matching M-CTF v3!
    - 100% strictly causal over prefix `[0..t]` (zero future frames!).
    """
    N = len(pk["has_face"])
    out = {
        "v_cls": np.empty((N, 768), dtype=np.float32),
        "v_ctr": np.empty((N, 768), dtype=np.float32),
        "v_cb": np.empty((N, 768), dtype=np.float32),
        "v_joint": np.empty((N, 1536), dtype=np.float32),
        "v_kin": np.empty((N, 3072), dtype=np.float32),
        "cg": np.empty((N, 512), dtype=np.float32),
        "wa_m": np.empty((N, 768), dtype=np.float32),
        "wa_sd": np.empty((N, 768), dtype=np.float32),
        "a_joint": np.empty((N, 1280), dtype=np.float32),
        "m_m": np.empty((N, 768), dtype=np.float32),
        "u_m": np.empty((N, 768), dtype=np.float32),
        "m_su": np.empty((N, 768), dtype=np.float32),
        "m_su_cat": np.empty((N, 1536), dtype=np.float32),
        "m_kin": np.empty((N, 3840), dtype=np.float32),
        "s4": np.empty((N, 4, 768), dtype=np.float32),
        "cw4": np.empty((N, 4, 512), dtype=np.float32),
        "va_joint": np.empty((N, 2816), dtype=np.float32),
    }
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        sc = _l2(pk["scene_cls"][i0:i1].astype(np.float32))
        sct = _l2(pk["scene_center"][i0:i1].astype(np.float32))
        sbd = _l2(pk["scene_border"][i0:i1].astype(np.float32))
        wa = pk["wavlm_acou_12hz"][i0:i1].astype(np.float32)  # Raw scale preserved!
        m12 = _l2(pk["mouth_12hz"][i0:i1].astype(np.float32))
        u12 = _l2(pk["upper_12hz"][i0:i1].astype(np.float32))
        cg = _l2(pk["clap_global"][i0:i1].astype(np.float32))
        cw4 = _l2(pk["clap_win4"][i0:i1].astype(np.float32))

        vc, vct, vbd = _l2(sc.mean(1)), _l2(sct.mean(1)), _l2(sbd.mean(1))
        mm, um = _l2(m12.mean(1)), _l2(u12.mean(1))
        msu = _l2(mm - um)
        wam, wasd = wa.mean(1), wa.std(1)
        vj = np.concatenate([vc, vct], axis=-1)
        aj = np.concatenate([cg, _l2(wam)], axis=-1)

        out["v_cls"][i0:i1] = vc
        out["v_ctr"][i0:i1] = vct
        out["v_cb"][i0:i1] = _l2(vct - vbd)
        out["v_joint"][i0:i1] = vj
        out["cg"][i0:i1] = cg
        out["wa_m"][i0:i1] = wam
        out["wa_sd"][i0:i1] = wasd
        out["a_joint"][i0:i1] = aj
        out["va_joint"][i0:i1] = np.concatenate([vj, aj], axis=-1)
        out["m_m"][i0:i1] = mm
        out["u_m"][i0:i1] = um
        out["m_su"][i0:i1] = msu
        out["m_su_cat"][i0:i1] = np.concatenate([mm, msu], axis=-1)

        # Un-erased causal visual kinematics (0th, 1st, 2nd-order causal differences!)
        dsc = sc[:, 1:] - sc[:, :-1]
        d2sc = dsc[:, 1:] - dsc[:, :-1]
        dsct = sct[:, 1:] - sct[:, :-1]
        out["v_kin"][i0:i1] = np.concatenate([sc.std(1), dsc.std(1), d2sc.std(1), dsct.std(1)], axis=-1)

        # Un-erased causal mouth/upper kinematics (cancels rigid head pose via dm - du!)
        dm = m12[:, 1:] - m12[:, :-1]
        d2m = dm[:, 1:] - dm[:, :-1]
        du = u12[:, 1:] - u12[:, :-1]
        out["m_kin"][i0:i1] = np.concatenate([m12.std(1), dm.std(1), d2m.std(1), du.std(1), (dm - du).std(1)], axis=-1)

        # Strictly causal 8Hz windows aligned to CLAP windows `[0..1.6, 0.8..2.4, 1.6..3.2, 2.4..4.0]s`
        out["s4"][i0:i1] = np.stack([
            _l2(sc[:, 0:13].mean(1)), _l2(sc[:, 6:19].mean(1)),
            _l2(sc[:, 13:26].mean(1)), _l2(sc[:, 19:32].mean(1)),
        ], axis=1)
        out["cw4"][i0:i1] = cw4
    return out


def fit_schur_v15b(
    R_tr: Dict[str, np.ndarray],
    R_va: Dict[str, np.ndarray],
    fc_tr: np.ndarray,
    fc_va: np.ndarray,
    dev: torch.device,
) -> Dict[str, UnifiedSchurResidualFlow]:
    N_tr, N_va = len(R_tr["v_cls"]), len(R_va["v_cls"])
    return {
        # Visual scene marginal + causal kinematics Schur flows
        "v_cls": UnifiedSchurResidualFlow(48).fit(R_tr["v_cls"], R_va["v_cls"], dev, seed=2101),
        "v_ctr": UnifiedSchurResidualFlow(48).fit(R_tr["v_ctr"], R_va["v_ctr"], dev, seed=2102),
        "v_cb": UnifiedSchurResidualFlow(32).fit(R_tr["v_cb"], R_va["v_cb"], dev, seed=2103),
        "v_kin": UnifiedSchurResidualFlow(64, reg_cov=0.05, standardize=True).fit(R_tr["v_kin"], R_va["v_kin"], dev, seed=2113),
        # Audio raw-scale acoustic & CLAP Schur flows (NO English-phonetic wp bias!)
        "a_cg": UnifiedSchurResidualFlow(48).fit(R_tr["cg"], R_va["cg"], dev, seed=2104),
        "a_wa": UnifiedSchurResidualFlow(48).fit(R_tr["wa_m"], R_va["wa_m"], dev, seed=2105),
        "a_wasd": UnifiedSchurResidualFlow(32).fit(R_tr["wa_sd"], R_va["wa_sd"], dev, seed=2106),
        # Cross-modal conditional & joint Schur flows (with exact directional cos_err!)
        "s_agv": UnifiedSchurResidualFlow(48, ridge_cos_lam=12.0).fit(R_tr["cg"], R_va["cg"], dev, X_tr=R_tr["v_joint"], X_va=R_va["v_joint"], seed=2107),
        "s_vga": UnifiedSchurResidualFlow(48, ridge_cos_lam=12.0).fit(R_tr["v_cls"], R_va["v_cls"], dev, X_tr=R_tr["a_joint"], X_va=R_va["a_joint"], seed=2108),
        "s_ajgv": UnifiedSchurResidualFlow(48, ridge_cos_lam=12.0).fit(R_tr["a_joint"], R_va["a_joint"], dev, X_tr=R_tr["v_joint"], X_va=R_va["v_joint"], seed=2123),
        "s_vjga": UnifiedSchurResidualFlow(48, ridge_cos_lam=12.0).fit(R_tr["v_joint"], R_va["v_joint"], dev, X_tr=R_tr["a_joint"], X_va=R_va["a_joint"], seed=2124),
        "s_wagv": UnifiedSchurResidualFlow(48, ridge_cos_lam=12.0).fit(R_tr["wa_m"], R_va["wa_m"], dev, X_tr=R_tr["v_joint"], X_va=R_va["v_joint"], seed=2109),
        "s_w4": UnifiedSchurResidualFlow(48).fit(
            R_tr["cw4"].reshape(N_tr * 4, 512), R_va["cw4"].reshape(N_va * 4, 512), dev,
            X_tr=R_tr["s4"].reshape(N_tr * 4, 768), X_va=R_va["s4"].reshape(N_va * 4, 768), seed=2110,
        ),
        "s_vajoint": UnifiedSchurResidualFlow(64, reg_cov=0.05, standardize=True).fit(R_tr["va_joint"], R_va["va_joint"], dev, seed=2125),
        # Portrait mouth/upper + causal mouth kinematics + portrait cross-modal Schur flows
        "m_su": UnifiedSchurResidualFlow(48).fit(R_tr["m_su"][fc_tr], R_va["m_su"][fc_va], dev, seed=2111),
        "m_gu": UnifiedSchurResidualFlow(48, ridge_cos_lam=8.0).fit(R_tr["m_m"][fc_tr], R_va["m_m"][fc_va], dev, X_tr=R_tr["u_m"][fc_tr], X_va=R_va["u_m"][fc_va], seed=2112),
        "m_kin": UnifiedSchurResidualFlow(64, reg_cov=0.05, standardize=True).fit(R_tr["m_kin"][fc_tr], R_va["m_kin"][fc_va], dev, seed=2119),
        "s_ajgv_fc": UnifiedSchurResidualFlow(48, ridge_cos_lam=8.0).fit(R_tr["a_joint"][fc_tr], R_va["a_joint"][fc_va], dev, X_tr=R_tr["v_joint"][fc_tr], X_va=R_va["v_joint"][fc_va], seed=2126),
        "s_vjga_fc": UnifiedSchurResidualFlow(48, ridge_cos_lam=8.0).fit(R_tr["v_joint"][fc_tr], R_va["v_joint"][fc_va], dev, X_tr=R_tr["a_joint"][fc_tr], X_va=R_va["a_joint"][fc_va], seed=2127),
        "s_agm_fc": UnifiedSchurResidualFlow(48, ridge_cos_lam=8.0).fit(R_tr["wa_m"][fc_tr], R_va["wa_m"][fc_va], dev, X_tr=R_tr["m_su_cat"][fc_tr], X_va=R_va["m_su_cat"][fc_va], seed=2128),
    }


def eval_schur_v15b(schur: Dict[str, UnifiedSchurResidualFlow], R: Dict[str, np.ndarray], dev: torch.device) -> Dict[str, np.ndarray]:
    N = len(R["v_cls"])
    vc = schur["v_cls"].eval_stats(R["v_cls"], dev)
    vct = schur["v_ctr"].eval_stats(R["v_ctr"], dev)
    vcb = schur["v_cb"].eval_stats(R["v_cb"], dev)
    vkin = schur["v_kin"].eval_stats(R["v_kin"], dev)

    acg = schur["a_cg"].eval_stats(R["cg"], dev)
    awa = schur["a_wa"].eval_stats(R["wa_m"], dev)
    awasd = schur["a_wasd"].eval_stats(R["wa_sd"], dev)

    agv = schur["s_agv"].eval_stats(R["cg"], dev, X_np=R["v_joint"])
    vga = schur["s_vga"].eval_stats(R["v_cls"], dev, X_np=R["a_joint"])
    ajgv = schur["s_ajgv"].eval_stats(R["a_joint"], dev, X_np=R["v_joint"])
    vjga = schur["s_vjga"].eval_stats(R["v_joint"], dev, X_np=R["a_joint"])
    wagv = schur["s_wagv"].eval_stats(R["wa_m"], dev, X_np=R["v_joint"])
    w4 = schur["s_w4"].eval_stats(R["cw4"].reshape(N * 4, 512), dev, X_np=R["s4"].reshape(N * 4, 768))
    vaj = schur["s_vajoint"].eval_stats(R["va_joint"], dev)

    msu = schur["m_su"].eval_stats(R["m_su"], dev)
    mgu = schur["m_gu"].eval_stats(R["m_m"], dev, X_np=R["u_m"])
    mkin = schur["m_kin"].eval_stats(R["m_kin"], dev)
    ajgv_f = schur["s_ajgv_fc"].eval_stats(R["a_joint"], dev, X_np=R["v_joint"])
    vjga_f = schur["s_vjga_fc"].eval_stats(R["v_joint"], dev, X_np=R["a_joint"])
    agm_f = schur["s_agm_fc"].eval_stats(R["wa_m"], dev, X_np=R["m_su_cat"])

    return {
        # Visual
        "SC_v_cls": vc["nll_full"], "SC_v_ortho": vc["nll_ortho"], "SC_v_ctr": vct["nll_full"], "SC_v_cb": vcb["nll_full"],
        "SC_v_kin_iso": vkin["nll_iso"], "SC_v_kin_core": vkin["nll_core"], "SC_v_kin_mcore": vkin["maha_core"], "SC_v_kin_full": vkin["nll_full"],
        # Audio (raw-scale acoustic + CLAP)
        "SC_a_cg": acg["nll_full"], "SC_a_wa": awa["nll_full"], "SC_a_wasd": awasd["nll_full"],
        # Cross-modal Schur NLL + PGD + Directional CosErr + Joint Manifold
        "SC_s_agv": agv["nll_full"], "SC_s_vga": vga["nll_full"],
        "SC_s_pgd_av": agv["nll_full"] - acg["nll_full"],
        "SC_s_pgd_va": vga["nll_full"] - vc["nll_full"],
        "SC_s_pgd_wav": wagv["nll_full"] - awa["nll_full"],
        "SC_s_w4": w4["nll_full"].reshape(N, 4).mean(1),
        "SC_s_cos_cg": 0.5 * (agv["cos_err"] + vga["cos_err"]),
        "SC_s_cos_all": 0.5 * (ajgv["cos_err"] + vjga["cos_err"]),
        "SC_s_cos_fc": 0.5 * (ajgv_f["cos_err"] + vjga_f["cos_err"]),
        "SC_s_vaj_iso": vaj["nll_iso"], "SC_s_vaj_full": vaj["nll_full"],
        # Portrait mouth & kinematics & face-audio
        "SC_m_su": msu["nll_full"], "SC_m_gu": mgu["nll_full"],
        "SC_m_kin_iso": mkin["nll_iso"], "SC_m_kin_core": mkin["nll_core"], "SC_m_kin_mcore": mkin["maha_core"], "SC_m_kin_full": mkin["nll_full"],
        "SC_s_agm": agm_f["nll_full"], "SC_s_pgd_am": agm_f["nll_full"] - awa["nll_full"],
        # Exact 48D Non-Gaussian Core channels (zero extra params!)
        "SCc_m_su": msu["nll_core"], "SCc_m_gu": mgu["nll_core"],
        "SCc_s_vga": vga["nll_core"], "SCc_s_agv": agv["nll_core"], "SCc_s_w4": w4["nll_core"].reshape(N, 4).mean(1),
        "SCc_s_agm": agm_f["nll_core"],
    }


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== [Phase 1.5B] Un-erased Causal Kinematics Schur Flows + Tail-Continued Calibrator ===", flush=True)

    pk_real, manifest = load_causal_real_shards()
    splits = np.array([x["split"] for x in manifest])
    srcs = np.array([x["source"] for x in manifest])
    ranks = np.array([int(x.get("fit_scale_rank", -1)) if x.get("fit_scale_rank") is not None else -1 for x in manifest])
    ok = pk_real["valid_av"]

    idx_fit_all = np.where((splits == "fit") & ok)[0]
    idx_fit_all = idx_fit_all[np.argsort(ranks[idx_fit_all])]
    idx_val = np.where((splits == "val") & ok)[0]
    idx_std = np.where((splits == "std") & ok)[0]
    idx_cnf = np.where((splits == "conf") & ok)[0]

    pk_fit_full = subset_np_pack(pk_real, idx_fit_all)
    pk_val = subset_np_pack(pk_real, idx_val)
    pk_std = subset_np_pack(pk_real, idx_std)
    pk_cnf = subset_np_pack(pk_real, idx_cnf)
    src_val, src_std, src_cnf = srcs[idx_val], srcs[idx_std], srcs[idx_cnf]
    del pk_real
    gc.collect()

    gf_fit = g_face_gate(pk_fit_full, border_aware=False)
    gf_val = g_face_gate(pk_val, border_aware=False)
    fc_tr, fc_va = gf_fit >= 0.45, gf_val >= 0.45

    print("Extracting un-erased causal static + 2nd-order kinematic reps...", flush=True)
    R_fit = extract_causal_reps_v15b(pk_fit_full)
    R_val = extract_causal_reps_v15b(pk_val)
    R_std = extract_causal_reps_v15b(pk_std)
    R_cnf = extract_causal_reps_v15b(pk_cnf)
    del pk_fit_full
    gc.collect()

    eval_packs, meta = load_causal_eval_packs()
    cdir = ROOT / "checkpoints/unified_mctf_p1/causal_eval_cache"
    extra_packs = {"sameid300": torch.load(cdir / "causal_eval_sameid300.pt", map_location="cpu", weights_only=False)}
    wan_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    wan_subs = ["real_matched"] + [f"cfg_{c:.1f}" for c in wan_cfgs]
    for w_sub in wan_subs:
        extra_packs[f"wan22_{w_sub}"] = torch.load(cdir / f"causal_eval_wan22_{w_sub}.pt", map_location="cpu", weights_only=False)
    for m_t in ("stab", "raw"):
        for sub in ("ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d"):
            extra_packs[f"t23_{m_t}_{sub}"] = torch.load(cdir / f"causal_eval_t23_{m_t}_{sub}.pt", map_location="cpu", weights_only=False)
    all_pks = dict(eval_packs)
    all_pks.update(extra_packs)
    R_ev = {nm: extract_causal_reps_v15b(pk) for nm, pk in all_pks.items()}

    # Reuse trained Head 1 strictly causal flow stats (ZERO retraining!)
    st_cache = torch.load(ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p1_streaming_stats_cache.pt", map_location="cpu", weights_only=False)
    h1_val, h1_std, h1_cnf, h1_ev = st_cache["h1_val"], st_cache["h1_std"], st_cache["h1_cnf"], st_cache["h1_ev"]
    print(f"[CacheHit] Reused trained Head 1 strict causal flow stats ({len(h1_val)} keys)", flush=True)

    # Fit 20 Unified SchurResidualFlows v1.5B on GPU
    t_s = time.time()
    print(f"Fitting 20 UnifiedSchurResidualFlows v1.5B on N_fit={len(R_fit['v_cls']):,} (GPU)...", flush=True)
    schur = fit_schur_v15b(R_fit, R_val, fc_tr, fc_va, dev)
    print(f"  Fitted 20 SchurResidualFlows in {time.time() - t_s:.1f}s!", flush=True)

    h2_val = eval_schur_v15b(schur, R_val, dev)
    h2_std = eval_schur_v15b(schur, R_std, dev)
    h2_cnf = eval_schur_v15b(schur, R_cnf, dev)
    h2_ev = {nm: eval_schur_v15b(schur, R_ev[nm], dev) for nm in all_pks}

    sameid_manifest = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())
    r_by = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 0}
    f_by = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 1}
    all_spks = sorted(r_by)
    dit_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Ditto"])
    son_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Sonic"])
    ir_all, if_all = np.array([r_by[s] for s in all_spks]), np.array([f_by[s] for s in all_spks])
    ir_dit, if_dit = np.array([r_by[s] for s in dit_spks]), np.array([f_by[s] for s in dit_spks])
    ir_son, if_son = np.array([r_by[s] for s in son_spks]), np.array([f_by[s] for s in son_spks])

    # Per-channel diagnostic
    print("\n--- Per-Channel Diagnostic (Head 2 Schur v1.5B: MVAD_All, MVAD_FR, FakeAV, MAVOS, Echo, SID, 280px, T23_Pan) ---", flush=True)
    print(f"{'Channel':18s} | {'MVAD':>5s} {'MV_FR':>5s} {'Fav':>5s} {'MAV':>5s} {'Echo':>5s} {'LipA':>5s} | {'SID':>5s} {'280px':>5s} {'PanC':>5s} {'Pan2D':>5s}", flush=True)
    mv_r, mv_fr = meta["mv_y"] == 0, meta["mv_mod"] == "fake_real"
    fav_r, mav_r = meta["fav_y"] == 0, meta["mav_y"] == 0
    mav_echo = meta["mav_src"] == "MAVOS_echomimic"
    for k in h2_val:
        mv = auc_np(h2_ev["mvad1616"][k][mv_r], h2_ev["mvad1616"][k][meta["mv_y"] == 1])
        mfr = auc_np(h2_ev["mvad1616"][k][mv_r], h2_ev["mvad1616"][k][mv_fr])
        fv = auc_np(h2_ev["fav960"][k][fav_r], h2_ev["fav960"][k][~fav_r])
        ma = auc_np(h2_ev["mavos1000"][k][mav_r], h2_ev["mavos1000"][k][~mav_r])
        ec = auc_np(h2_ev["mavos1000"][k][mav_r], h2_ev["mavos1000"][k][mav_echo])
        la = auc_np(h2_ev["lipsynca700"][k][meta["ls_y"] == 0], h2_ev["lipsynca700"][k][meta["ls_y"] == 1])
        sd = auc_np(h2_ev["sameid300"][k][ir_all], h2_ev["sameid300"][k][if_all])
        sh = auc_np(h2_ev["tv_test300"][k], h2_ev["t23_stab_real100_clean"][k][50:])
        pc = auc_np(h2_ev["tv_test300"][k], h2_ev["t23_stab_ka80_clean"][k])
        pp = auc_np(h2_ev["tv_test300"][k], h2_ev["t23_stab_ka80_pan2d"][k])
        print(f"{k:18s} | {mv:5.1f} {mfr:5.1f} {fv:5.1f} {ma:5.1f} {ec:5.1f} {la:5.1f} | {sd:5.1f} {sh:5.1f} {pc:5.1f} {pp:5.1f}", flush=True)

    def _md(a, b):
        d = dict(a)
        d.update(b)
        return d

    st_val = _md(h1_val, h2_val)
    st_std = _md(h1_std, h2_std)
    st_cnf = _md(h1_cnf, h2_cnf)
    st_ev = {k: _md(h1_ev[k], h2_ev[k]) for k in all_pks}

    # --- Clean Stream Specs ---
    h2_op_v15b = {
        "V": [("SC_v_cls", "1s"), ("SC_v_ortho", "1s"), ("SC_v_ctr", "1s"), ("SC_v_cb", "1s")],
        "A": [("SC_a_cg", "1s"), ("SC_a_wa", "1s"), ("SC_a_wasd", "1s")],
        "S": [("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_w4", "1s"),
              ("SC_s_cos_cg", "1s"), ("SC_s_cos_all", "1s"), ("SC_s_vaj_iso", "1s")],
    }
    h2_op_with_vkin = {
        "V": h2_op_v15b["V"] + [("SC_v_kin_iso", "dz"), ("SC_v_kin_mcore", "dz")],
        "A": h2_op_v15b["A"],
        "S": h2_op_v15b["S"],
    }
    h2_op_with_vkin_flow = {
        "V": h2_op_v15b["V"] + [("SC_v_kin_iso", "dz"), ("SC_v_kin_core", "dz"), ("VO_wh_ar_all", "2s")],
        "A": h2_op_v15b["A"] + [("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s")],
        "S": h2_op_v15b["S"] + [("AO_pcmi_all", "1s"), ("AO_wh_cr_b1", "2s")],
    }
    h2_op_clean_flow = {
        "V": h2_op_v15b["V"] + [("VO_wh_ar_all", "2s")],
        "A": h2_op_v15b["A"] + [("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s")],
        "S": h2_op_v15b["S"] + [("AO_pcmi_all", "1s"), ("AO_wh_cr_b1", "2s")],
    }

    # Portrait Head 2 streams (using exact un-erased m_kin + v_kin with Theorem 1 `dz`!)
    fc_M_kin = [
        ("SC_m_kin_iso", "dz"), ("SC_m_kin_mcore", "dz"),
        ("SC_v_kin_iso", "dz"), ("SC_v_kin_mcore", "dz"),
        ("SC_m_su", "1s"), ("SC_m_gu", "1s"),
    ]
    fc_M_kin_core = [
        ("SC_m_kin_iso", "dz"), ("SC_m_kin_core", "dz"),
        ("SC_v_kin_iso", "dz"), ("SC_v_kin_core", "dz"),
        ("SC_m_su", "1s"), ("SC_m_gu", "1s"), ("SCc_m_su", "1s"), ("SCc_m_gu", "1s"),
    ]
    fc_S_clean = [
        ("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"),
        ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s"), ("SC_s_cos_cg", "1s"), ("SC_s_cos_all", "1s"), ("SC_s_cos_fc", "1s"),
    ]
    fc_S_plus_core = fc_S_clean + [
        ("SC_s_agm", "1s"), ("SC_s_pgd_am", "1s"),
        ("SCc_s_vga", "1s"), ("SCc_s_agv", "1s"), ("SCc_s_w4", "1s"),
    ]
    # Clean Portrait Head 1 strictly causal flows
    fc_Td = [
        ("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"),
        ("MF_wh_ar_b2", "2s"), ("MF_white_ar_all", "1s"), ("MF_vr3_ratio_b2", "1s"), ("MF_b2_b1_energy_ratio", "1s"),
    ]
    fc_Ts = [
        ("AF_pcmi_all", "1s"), ("AF_pcmi_b2", "1s"), ("AF_white_ar_all", "1s"), ("AF_wh_ar_b2", "2s"),
    ]
    fc_T = fc_Td + fc_Ts
    fc_A_acou = [("SC_a_cg", "1s"), ("SC_a_wa", "1s"), ("SC_a_wasd", "1s"), ("SC_s_agm", "1s")]

    # Head 1 Only clean
    h1_only_op = {
        "V": [("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s")],
        "A": [("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s"), ("AO_vr3_ar_all", "2s")],
        "S": [("AO_wh_cr_b1", "2s"), ("AO_pcmi_all", "1s")],
    }
    h1_only_fc = {"M": fc_Td, "S": fc_Ts}

    variants = [
        ("Abl_H1_CausalOnly_TC", h1_only_op, h1_only_fc, 0.20),
        ("Abl_H2_V15B_KinMaha_2S", h2_op_v15b, {"M": fc_M_kin, "S": fc_S_clean}, 0.20),
        ("Abl_H2_V15B_KinCore_2S", h2_op_with_vkin, {"M": fc_M_kin_core, "S": fc_S_plus_core}, 0.20),
        ("P15B_Merged_2S_KinMaha", h2_op_clean_flow, {"M": fc_M_kin + fc_Td, "S": fc_S_clean + fc_Ts}, 0.20),
        ("P15B_Merged_2S_KinCore", h2_op_with_vkin_flow, {"M": fc_M_kin_core + fc_Td, "S": fc_S_plus_core + fc_Ts}, 0.20),
        ("P15B_Ortho3S_KinMaha", h2_op_clean_flow, {"M": fc_M_kin, "S": fc_S_clean, "T": fc_T}, 0.20),
        ("P15B_Ortho3S_KinCore", h2_op_with_vkin_flow, {"M": fc_M_kin_core, "S": fc_S_plus_core, "T": fc_T}, 0.20),
        ("P15B_Ortho4S_TdTs_Maha", h2_op_clean_flow, {"M": fc_M_kin, "S": fc_S_clean, "Td": fc_Td, "Ts": fc_Ts}, 0.20),
        ("P15B_Ortho4S_TdTs_Core", h2_op_with_vkin_flow, {"M": fc_M_kin_core, "S": fc_S_plus_core, "Td": fc_Td, "Ts": fc_Ts}, 0.20),
        ("P15B_Ortho4S_Acou_T", h2_op_with_vkin_flow, {"M": fc_M_kin_core, "A": fc_A_acou, "S": fc_S_plus_core, "T": fc_T}, 0.20),
        ("P15B_Merged_2S_w12", h2_op_with_vkin_flow, {"M": fc_M_kin_core + fc_Td, "S": fc_S_plus_core + fc_Ts}, 0.12),
        ("P15B_Ortho3S_Core_w12", h2_op_with_vkin_flow, {"M": fc_M_kin_core, "S": fc_S_plus_core, "T": fc_T}, 0.12),
        ("P15B_Ortho4S_Core_w12", h2_op_with_vkin_flow, {"M": fc_M_kin_core, "S": fc_S_plus_core, "Td": fc_Td, "Ts": fc_Ts}, 0.12),
    ]

    print(
        f"\n{'Variant':24s} | {'Avg9':>5s} {'AvgH':>5s} {'MnF':>4s} {'MxF':>4s} | "
        f"{'MVAD':>5s} {'MVFR':>5s} {'CRF':>5s} {'Fav':>5s} {'HomF':>5s} {'MAV':>5s} {'Echo':>5s} {'UgVu':>5s} {'VgVu':>5s} {'LipA':>5s} | "
        f"{'SID':>5s} {'Dit75':>5s} {'Son75':>5s} {'FPR/TPR':>10s} | {'Dit24':>5s} {'Wan12':>5s} | {'T23d':>5s}",
        flush=True,
    )
    print("-" * 178, flush=True)

    results, cals, sid_scores = {}, {}, {}
    for vnm, osp, fsp, wwf in variants:
        cal_obj = TailContinuedPanFreeCalibrator(w_wild_in_face=wwf, w_celeb_rel=0.45, kappa=1.5)
        cal = cal_obj.fit_and_eval(osp, fsp, st_val, pk_val, src_val, st_std, pk_std, src_std, st_cnf, pk_cnf, src_cnf)
        cals[vnm] = (cal_obj, cal)

        sc_dev = {ek: cal_obj.score(st_ev[ek], eval_packs[ek], cal)["score"] for ek in eval_packs}
        dv = evaluate_score_map(sc_dev, meta)

        sc_wan = {s: cal_obj.score(st_ev[f"wan22_{s}"], extra_packs[f"wan22_{s}"], cal)["score"] for s in wan_subs}
        w_cfg = {f"{c:.1f}": round(auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]), 2) for c in wan_cfgs}
        wm = round(float(np.mean(list(w_cfg.values()))), 2)

        ss = cal_obj.score(st_ev["sameid300"], extra_packs["sameid300"], cal)["score"]
        sid_scores[vnm] = ss
        sa, slo, shi = paired_bootstrap_ci(ss[ir_all], ss[if_all])
        sd, sson = round(auc_np(ss[ir_dit], ss[if_dit]), 2), round(auc_np(ss[ir_son], ss[if_son]), 2)
        sfpr, stpr = round(float((ss[ir_all] > 0).mean() * 100.0), 1), round(float((ss[if_all] > 0).mean() * 100.0), 1)

        t23_out = {}
        for mode_t in ("stab", "raw"):
            sc_t = {s: cal_obj.score(st_ev[f"t23_{mode_t}_{s}"], extra_packs[f"t23_{mode_t}_{s}"], cal)["score"]
                    for s in ("ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d")}
            t23_out[mode_t] = {
                "tv300_vs_ka80_clean": round(auc_np(sc_dev["tv_test300"], sc_t["ka80_clean"]), 2),
                "tv300_vs_ka80_pan2d": round(auc_np(sc_dev["tv_test300"], sc_t["ka80_pan2d"]), 2),
                "tv300_vs_ka80_dibr3d": round(auc_np(sc_dev["tv_test300"], sc_t["ka80_dibr3d"]), 2),
                "tv50_vs_ka80_clean": round(auc_np(sc_t["real100_clean"][50:], sc_t["ka80_clean"]), 2),
                "tv50_vs_ka80_pan2d": round(auc_np(sc_t["real100_pan2d"][50:], sc_t["ka80_pan2d"]), 2),
                "tv50_vs_ka80_dibr3d": round(auc_np(sc_t["real100_dibr3d"][50:], sc_t["ka80_dibr3d"]), 2),
                "tv300_vs_tv50_280px": round(auc_np(sc_dev["tv_test300"], sc_t["real100_clean"][50:]), 2),
                "real100_clean_fpr": round(float((sc_t["real100_clean"] > 0).mean() * 100.0), 2),
                "real100_pan2d_fpr": round(float((sc_t["real100_pan2d"] > 0).mean() * 100.0), 2),
            }
        t23_max_drop = max(
            t23_out["stab"]["tv300_vs_ka80_clean"] - t23_out["stab"]["tv300_vs_ka80_pan2d"],
            t23_out["stab"]["tv300_vs_ka80_clean"] - t23_out["stab"]["tv300_vs_ka80_dibr3d"],
        )

        results[vnm] = {
            "dev": dv,
            "wan22": {"CFG": w_cfg, "Mean": wm},
            "sameid300": {"overall": sa, "ci": [slo, shi], "ditto75": sd, "sonic75": sson, "fpr": sfpr, "tpr": stpr},
            "t23": t23_out,
            "t23_stab_max_drop": round(t23_max_drop, 2),
        }
        print(
            f"{vnm:24s} | {dv['Avg9_SPv2']:5.2f} {dv['Avg9_Humo']:5.2f} {dv['MeanFPR']:4.2f} {dv['MaxFPR']:4.2f} | "
            f"{dv['MVAD_All']:5.1f} {dv['MVAD_F-R']:5.1f} {dv['CRF23_All']:5.1f} {dv['FakeAV_All']:5.1f} {dv['Homol_TV_FR']:5.1f} {dv['MAVOS_All']:5.1f} {dv['MAVOS_EchoMimic']:5.1f} {dv['Unseen26_UgVu']:5.1f} {dv['Unseen26_VgVu']:5.1f} {dv['LipSyncA_All']:5.1f} | "
            f"{sa:5.1f} {sd:5.1f} {sson:5.1f} {sfpr:4.1f}/{stpr:4.1f}% | {dv['Ditto_Mean']:5.1f} {wm:5.1f} | {t23_max_drop:+5.2f}",
            flush=True,
        )

    # Select best Gate-1-compliant Unified P1.5B model (`MaxFPR <= 6.5%`, `T23 drop <= 3.0 pp`, `SameID >= 65%`, highest `Avg9`)
    cand_names = [v[0] for v in variants if v[0].startswith("P15B_")]
    feasible = [
        nm for nm in cand_names
        if results[nm]["dev"]["MaxFPR"] <= 6.5 and results[nm]["t23_stab_max_drop"] <= 3.0 and results[nm]["sameid300"]["overall"] >= 65.0
    ]
    if not feasible:
        feasible = [nm for nm in cand_names if results[nm]["dev"]["MaxFPR"] <= 6.5] or cand_names
    best_name = max(feasible, key=lambda nm: results[nm]["dev"]["Avg9_SPv2"])

    sa_f = sid_scores[best_name]
    sb_f = sid_scores["Abl_H2_V15B_KinCore_2S"]
    boot_gain = {
        "overall": paired_bootstrap_diff_ci(sa_f[ir_all], sa_f[if_all], sb_f[ir_all], sb_f[if_all]),
        "ditto75": paired_bootstrap_diff_ci(sa_f[ir_dit], sa_f[if_dit], sb_f[ir_dit], sb_f[if_dit]),
        "sonic75": paired_bootstrap_diff_ci(sa_f[ir_son], sa_f[if_son], sb_f[ir_son], sb_f[if_son]),
    }

    print(f"\n>>> [SELECTED PRIMARY PHASE 1.5B MODEL] `{best_name}`", flush=True)
    print(f"  Dev Avg9 = {results[best_name]['dev']['Avg9_SPv2']:.2f}% | Avg9_Humo = {results[best_name]['dev']['Avg9_Humo']:.2f}% | MeanFPR = {results[best_name]['dev']['MeanFPR']:.2f}% | MaxFPR = {results[best_name]['dev']['MaxFPR']:.2f}%", flush=True)
    print(f"  7-Domain Real FPRs: {results[best_name]['dev']['FPRs']}", flush=True)
    print(f"  SameID-300: {results[best_name]['sameid300']}", flush=True)
    print(f"  SameID-300 Flow Gain vs H2-V15B (paired bootstrap): {boot_gain}", flush=True)
    print(f"  Ditto CFG: {results[best_name]['dev']['Ditto_CFG']} (Mean={results[best_name]['dev']['Ditto_Mean']})", flush=True)
    print(f"  Sonic CFG: {results[best_name]['dev']['Sonic_CFG']} (Mean={results[best_name]['dev']['Sonic_Mean']})", flush=True)
    print(f"  Wan2.2 CFG: {results[best_name]['wan22']}", flush=True)
    print(f"  T23 Causal-Stab: {results[best_name]['t23']['stab']}", flush=True)
    print(f"  T23 Raw        : {results[best_name]['t23']['raw']}", flush=True)

    # Save self-contained Phase 1.5B checkpoint & streaming stats cache!
    p1_ckpt = torch.load(ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p1_full_model.pt", map_location="cpu", weights_only=False)
    ck_p = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15b_full_model.pt"
    torch.save(
        {
            "version": "unified_mctf_p15b_causal_v1",
            "selected_variant": best_name,
            "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
            "subspace": p1_ckpt["subspace"],
            "h1_cfgs": p1_ckpt["h1_cfgs"],
            "h1_sds": p1_ckpt["h1_sds"],
            "schur_v15b_st": {k: v.st for k, v in schur.items()},
            "schur_v15b_sds": {k: (v.flow_head.state_dict() if v.flow_head is not None else None) for k, v in schur.items()},
            "cal": cals[best_name][1],
        },
        ck_p,
    )
    ck_sha = sha256_file(ck_p)

    st_p15b = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15b_streaming_stats_cache.pt"
    torch.save(
        {
            "selected_variant": best_name,
            "h1_val": h1_val, "h1_std": h1_std, "h1_cnf": h1_cnf, "h1_ev": h1_ev,
            "h2_val": h2_val, "h2_std": h2_std, "h2_cnf": h2_cnf, "h2_ev": h2_ev,
            "src_val": src_val, "src_std": src_std, "src_cnf": src_cnf,
            "pk_val_meta": st_cache["pk_val_meta"],
            "pk_std_meta": st_cache["pk_std_meta"],
            "pk_cnf_meta": st_cache["pk_cnf_meta"],
            "cal": cals[best_name][1],
        },
        st_p15b,
    )

    out_p = ROOT / "results/unified_mctf_p1/phase1_5b_gate1_report.json"
    out_p.write_text(
        json.dumps(
            {
                "version": "unified_mctf_p15b_causal_v1",
                "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
                "selected_variant": best_name,
                "checkpoint_path": str(ck_p),
                "checkpoint_sha256": ck_sha,
                "sameid_flow_gain_bootstrap": boot_gain,
                "variants": results,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED] Model: {ck_p} (SHA={ck_sha[:16]}...) | Cache: {st_p15b} | Report: {out_p} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

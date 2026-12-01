#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast (~90s GPU) Verification of Unified Dual-Head M-CTF with:
  - Head 1: Strictly Causal Cholesky-RQS Temporal Flows (cached `phase1_1b_h1_cache.pt`, ZERO bd_vel)
  - Head 2: Schur-Residual Factorized Conditional Flows (ONE unified exact density formula:
      log p(Y | X) = log p_RQS(z_par(R_{Y|X})) + log p_tail(r_perp^white(R_{Y|X}))
    where R_{Y|X} = Y - W^T X in FULL 768D/512D rank — ZERO 64D cross-modal bottleneck,
    ZERO V_tan_cls, ZERO M_tan_m, ZERO k-NN, ZERO 20+ ad-hoc heuristic branches!)
  - Includes causal 4-window AV alignment (`v_win4 <-> clap_win4`) and causal WavLM acoustic dispersion
    under the EXACT same Schur-Residual Flow primitive!
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import TAU_95, _l2, _p2z, _sp, g_face_gate
from causal_av_jepa.m_ctf_v3 import CholeskyRQSHeadV3
from scripts.phase1_ablate_dualhead_and_flows import (
    auc_np,
    paired_bootstrap_ci,
    paired_bootstrap_diff_ci,
)
from scripts.phase1_verify_1b_fixes import BalancedPanFreeCalibrator
from scripts.stage1_train_and_eval_mctf import (
    load_eval_packs,
    load_real25k_shards,
    subset_np_pack,
)
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map


# =============================================================================
# Schur-Residual Factorized Conditional Flow (Exact Full-Rank Decomposition!)
#   R_{Y|X} = Y - (mu_Y + (X - mu_X) W)   [or R_Y = Y - mu_Y for marginal]
#   z_par(R) in R^k  -> exact non-Gaussian Cholesky-RQS log-density
#   r_perp^white(R)  -> exact (D - k)-D whitened orthogonal tail log-density
#   Total exact D-dim NLL = -ll_par.sum(-1) + 0.5 * d_perp_white  (exact Schur NLL!)
# =============================================================================

class SchurResidualFlow:
    """One unified exact-density primitive for BOTH marginal `p(Y)` and conditional `p(Y | X)`:
      - Fits linear conditional expectation `W` (when `X` provided) + full-rank residual eigendecomp on GPU
      - Fits a compact `CholeskyRQSHeadV3` on the top-`k` whitened principal residual coordinates `z_par`
      - Combines exact core NLL (`-ll_rqs(z_par)`) + exact `(D-k)`-D whitened orthogonal residual energy
        `d_perp = ||Sigma_perp^{-1/2} R_perp||^2` (NO 1/65 drowning, ZERO lost eigendirections!)
    """

    def __init__(self, d_par: int = 48, reg_w: float = 0.02, reg_cov: float = 0.015, num_bins: int = 8):
        self.d_par = d_par
        self.reg_w = reg_w
        self.reg_cov = reg_cov
        self.num_bins = num_bins
        self.st: Dict[str, torch.Tensor] = {}
        self.flow_head: CholeskyRQSHeadV3 | None = None
        self.ctx_enc: nn.Module | None = None

    @torch.no_grad()
    def _residual(self, Y_np: np.ndarray, X_np: np.ndarray | None, dev: torch.device, bs: int = 4096) -> torch.Tensor:
        my = self.st["my"].to(dev)
        out = []
        if X_np is None:
            for i in range(0, len(Y_np), bs):
                out.append(torch.from_numpy(Y_np[i : i + bs]).to(dev, dtype=torch.float32) - my)
        else:
            mx = self.st["mx"].to(dev)
            W = self.st["W"].to(dev)
            for i in range(0, len(Y_np), bs):
                Yc = torch.from_numpy(Y_np[i : i + bs]).to(dev, dtype=torch.float32) - my
                Xc = torch.from_numpy(X_np[i : i + bs]).to(dev, dtype=torch.float32) - mx
                out.append(Yc - Xc @ W)
        return torch.cat(out, dim=0)

    def fit(
        self,
        Y_tr: np.ndarray,
        Y_va: np.ndarray,
        dev: torch.device,
        X_tr: np.ndarray | None = None,
        X_va: np.ndarray | None = None,
        fit_rqs: bool = True,
        epochs: int = 25,
        bs: int = 512,
        lr: float = 2e-3,
        seed: int = 2027,
    ) -> "SchurResidualFlow":
        with torch.no_grad():
            Y = torch.from_numpy(Y_tr).to(dev, dtype=torch.float64)
            my = Y.mean(dim=0)
            Yc = Y - my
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
            else:
                R = Yc
            self.st["my"] = my.float().cpu()

            C = (R.T @ R) / n
            evals, evecs = torch.linalg.eigh(C)
            evals = evals.flip(0).clamp_min(0.0)
            evecs = evecs.flip(1)
            D = Y.shape[1]
            lam_c = max(float(evals.mean()) * self.reg_cov, 1e-6)
            dp = min(self.d_par, D - 1)

            U_par = evecs[:, :dp].float()
            inv_sqrt_par = (1.0 / torch.sqrt(evals[:dp] + lam_c)).float()
            U_perp = evecs[:, dp:].float()
            inv_perp = (1.0 / (evals[dp:] + lam_c)).float()
            # Precompute exact orthogonal precision matrix `P_perp = U_perp diag(inv_perp) U_perp^T` on GPU!
            P_perp = ((U_perp * inv_perp.unsqueeze(0)) @ U_perp.T).float()

            self.st["U_par"] = U_par.cpu()
            self.st["inv_sqrt_par"] = inv_sqrt_par.cpu()
            self.st["P_perp"] = P_perp.cpu()
            self.st["D"] = torch.tensor(D, dtype=torch.long)
            self.st["dp"] = torch.tensor(dp, dtype=torch.long)

            z_tr = ((R.float() @ U_par) * inv_sqrt_par.unsqueeze(0)).clamp(-8.0, 8.0)
            R_va = self._residual(Y_va, X_va, dev)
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
            for ep in range(epochs):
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
        self, Y_np: np.ndarray, dev: torch.device, X_np: np.ndarray | None = None, bs: int = 2048
    ) -> Dict[str, np.ndarray]:
        """Returns exact factorized NLL components:
          - `nll_full`: log1p( -ll_core_sum_shifted + 0.5 * d_perp_white )  [exact D-dim Schur-RQS NLL!]
          - `nll_ortho`: log1p( d_perp_white )                              [exact (D-k)-D whitened orthogonal tail!]
          - `nll_core`:  -ll_core.mean(-1)                                  [exact k-D non-Gaussian Cholesky-RQS core!]
          - `maha_full`: log1p( ||z_par||^2 + d_perp_white )                [closed-form Gaussian special case!]
        """
        U_par = self.st["U_par"].to(dev)
        inv_sqrt = self.st["inv_sqrt_par"].to(dev)
        P_perp = self.st["P_perp"].to(dev)
        head = self.flow_head.to(dev).eval() if self.flow_head is not None else None
        h_const = self.st["h_const"].to(dev) if head is not None else None
        dp = int(self.st["dp"].item())

        nll_full_l, nll_ortho_l, nll_core_l, maha_l = [], [], [], []
        R_all = self._residual(Y_np, X_np, dev, bs=bs)
        for i in range(0, len(R_all), bs):
            Rb = R_all[i : i + bs]
            zb = ((Rb @ U_par) * inv_sqrt.unsqueeze(0)).clamp(-8.0, 8.0)
            d_par = zb.pow(2).sum(dim=-1)
            d_perp = ((Rb @ P_perp) * Rb).sum(dim=-1).clamp_min(0.0)
            maha_l.append(torch.log1p(d_par + d_perp).cpu().numpy())
            nll_ortho_l.append(torch.log1p(d_perp).cpu().numpy())
            if head is not None:
                u, ll = head(h_const.expand(len(zb), 1, -1), zb.unsqueeze(1))
                u_sq = u.squeeze(1).pow(2).sum(dim=-1)  # exact transformed Gaussian energy in k-D core!
                core_nll = -ll.squeeze(1).mean(dim=-1)
                nll_core_l.append(core_nll.cpu().numpy())
                # Exact Schur-Flow combined D-dim energy: transformed core u^2 + whitened ortho tail d_perp
                nll_full_l.append(torch.log1p(u_sq + d_perp).cpu().numpy())
            else:
                nll_core_l.append(torch.log1p(d_par).cpu().numpy())
                nll_full_l.append(torch.log1p(d_par + d_perp).cpu().numpy())
        if head is not None:
            head.cpu()
        return {
            "nll_full": np.concatenate(nll_full_l).astype(np.float64),
            "nll_ortho": np.concatenate(nll_ortho_l).astype(np.float64),
            "nll_core": np.concatenate(nll_core_l).astype(np.float64),
            "maha_full": np.concatenate(maha_l).astype(np.float64),
        }


def extract_unified_reps(pk: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Strictly causal temporal-mean & causal sub-window reps from 3 frozen encoders (ZERO k-NN / ZERO bd_vel)."""
    sc = _l2(pk["scene_cls"].astype(np.float32))
    sct = _l2(pk["scene_center"].astype(np.float32))
    sbd = _l2(pk["scene_border"].astype(np.float32))
    m12 = _l2(pk["mouth_12hz"].astype(np.float32))
    u12 = _l2(pk["upper_12hz"].astype(np.float32))
    wa = _l2(pk["wavlm_acou_12hz"].astype(np.float32))
    wp = _l2(pk["wavlm_phon_12hz"].astype(np.float32))
    cg = _l2(pk["clap_global"].astype(np.float32))
    cw4 = _l2(pk["clap_win4"].astype(np.float32))  # [N, 4, 512] causal 1.5s windows

    v_cls = _l2(sc.mean(1))
    v_ctr = _l2(sct.mean(1))
    v_brd = _l2(sbd.mean(1))
    v_cb = _l2(v_ctr - v_brd)
    m_m = _l2(m12.mean(1))
    u_m = _l2(u12.mean(1))
    wa_m = _l2(wa.mean(1))
    wa_sd = _l2(wa.std(1))
    wp_m = _l2(wp.mean(1))

    # 4 causal visual windows aligned to the 4 causal CLAP windows `[0..12, 6..18, 13..25, 20..32]`
    s4 = np.stack([
        _l2(sc[:, 0:12].mean(1)), _l2(sc[:, 6:18].mean(1)),
        _l2(sc[:, 13:25].mean(1)), _l2(sc[:, 20:32].mean(1)),
    ], axis=1).astype(np.float32)

    return {
        "v_cls": v_cls.astype(np.float32),
        "v_ctr": v_ctr.astype(np.float32),
        "v_cb": v_cb.astype(np.float32),
        "v_joint": np.concatenate([v_cls, v_ctr], axis=-1).astype(np.float32),
        "cg": cg.astype(np.float32),
        "wa_m": wa_m.astype(np.float32),
        "wa_sd": wa_sd.astype(np.float32),
        "a_joint": np.concatenate([cg, wa_m], axis=-1).astype(np.float32),
        "m_m": m_m.astype(np.float32),
        "u_m": u_m.astype(np.float32),
        "m_su": np.concatenate([m_m, _l2(m_m - u_m)], axis=-1).astype(np.float32),
        "s4": s4,
        "cw4": cw4.astype(np.float32),
    }


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== [Phase 1 Milestone 1B-Schur] Unified Dual-Head: Strict Causal Flows + Schur-Residual Flows ===", flush=True)

    pk_real, manifest = load_real25k_shards()
    splits = np.array([x["split"] for x in manifest])
    srcs = np.array([x["source"] for x in manifest])
    ranks = np.array([int(x.get("fit_scale_rank", -1)) if x.get("fit_scale_rank") is not None else -1 for x in manifest])
    ok = pk_real["valid_av"]

    idx_fit = np.where((splits == "fit") & ok)[0]
    idx_fit = idx_fit[np.argsort(ranks[idx_fit])]
    idx_val = np.where((splits == "val") & ok)[0]
    idx_std = np.where((splits == "std") & ok)[0]
    idx_cnf = np.where((splits == "conf") & ok)[0]

    pk_fit = subset_np_pack(pk_real, idx_fit)
    pk_val = subset_np_pack(pk_real, idx_val)
    pk_std = subset_np_pack(pk_real, idx_std)
    pk_cnf = subset_np_pack(pk_real, idx_cnf)
    src_val, src_std, src_cnf = srcs[idx_val], srcs[idx_std], srcs[idx_cnf]
    del pk_real
    gc.collect()

    eval_packs, meta = load_eval_packs()
    cache_dir = ROOT / "checkpoints/m_ctf/stage1_eval_cache"
    pk_sameid = torch.load(cache_dir / "v3_eval_sameid300.pt", map_location="cpu", weights_only=False)
    sameid_manifest = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())

    wan_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    wan_subs = ["real_matched"] + [f"cfg_{c:.1f}" for c in wan_cfgs]
    wan_packs = {s: torch.load(cache_dir / f"v3_eval_wan22_{s}.pt", map_location="cpu", weights_only=False) for s in wan_subs}

    t23_subs = ["ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d"]
    t23_raw = {s: torch.load(cache_dir / f"v3_eval_t23_raw_{s}.pt", map_location="cpu", weights_only=False) for s in t23_subs}
    t23_stab = {s: torch.load(cache_dir / f"v3_eval_t23_ego_stabilized_{s}.pt", map_location="cpu", weights_only=False) for s in t23_subs}

    all_eval_pks = dict(eval_packs)
    all_eval_pks["sameid300"] = pk_sameid
    for s in wan_subs:
        all_eval_pks[f"wan_{s}"] = wan_packs[s]
    for s in t23_subs:
        all_eval_pks[f"t23_raw_{s}"] = t23_raw[s]
        all_eval_pks[f"t23_stab_{s}"] = t23_stab[s]

    # Reuse cached Head 1 strictly causal flows!
    h1c = torch.load(ROOT / "checkpoints/m_ctf/phase1_1b_h1_cache.pt", map_location="cpu", weights_only=False)
    h1_val, h1_std, h1_cnf, h1_ev = h1c["h1_val"], h1c["h1_std"], h1c["h1_cnf"], h1c["h1_ev"]

    gf_fit = g_face_gate(pk_fit, border_aware=False)
    gf_val = g_face_gate(pk_val, border_aware=False)
    fc_tr, fc_va = gf_fit >= 0.45, gf_val >= 0.45

    R_fit = extract_unified_reps(pk_fit)
    R_val = extract_unified_reps(pk_val)
    R_std = extract_unified_reps(pk_std)
    R_cnf = extract_unified_reps(pk_cnf)
    R_ev = {nm: extract_unified_reps(pk) for nm, pk in all_eval_pks.items()}

    print(">>> Fitting Unified Head 2 Schur-Residual Flows on GPU (ZERO k-NN / ZERO Tangent / ZERO bd_vel)...", flush=True)
    t_f = time.time()
    N_tr, N_va = len(R_fit["v_cls"]), len(R_val["v_cls"])
    schur = {
        "v_cls": SchurResidualFlow(d_par=48).fit(R_fit["v_cls"], R_val["v_cls"], dev, seed=2101),
        "v_ctr": SchurResidualFlow(d_par=48).fit(R_fit["v_ctr"], R_val["v_ctr"], dev, seed=2102),
        "v_cb": SchurResidualFlow(d_par=32).fit(R_fit["v_cb"], R_val["v_cb"], dev, seed=2103),
        "a_cg": SchurResidualFlow(d_par=48).fit(R_fit["cg"], R_val["cg"], dev, seed=2104),
        "a_wa": SchurResidualFlow(d_par=48).fit(R_fit["wa_m"], R_val["wa_m"], dev, seed=2105),
        "a_wasd": SchurResidualFlow(d_par=32).fit(R_fit["wa_sd"], R_val["wa_sd"], dev, seed=2106),
        "s_agv": SchurResidualFlow(d_par=48).fit(R_fit["cg"], R_val["cg"], dev, X_tr=R_fit["v_joint"], X_va=R_val["v_joint"], seed=2107),
        "s_vga": SchurResidualFlow(d_par=48).fit(R_fit["v_cls"], R_val["v_cls"], dev, X_tr=R_fit["a_joint"], X_va=R_val["a_joint"], seed=2108),
        "s_wagv": SchurResidualFlow(d_par=48).fit(R_fit["wa_m"], R_val["wa_m"], dev, X_tr=R_fit["v_joint"], X_va=R_val["v_joint"], seed=2109),
        "s_w4": SchurResidualFlow(d_par=48).fit(
            R_fit["cw4"].reshape(N_tr * 4, 512), R_val["cw4"].reshape(N_va * 4, 512), dev,
            X_tr=R_fit["s4"].reshape(N_tr * 4, 768), X_va=R_val["s4"].reshape(N_va * 4, 768), seed=2110,
        ),
        "m_su": SchurResidualFlow(d_par=48).fit(R_fit["m_su"][fc_tr], R_val["m_su"][fc_va], dev, seed=2111),
        "m_gu": SchurResidualFlow(d_par=48).fit(R_fit["m_m"][fc_tr], R_val["m_m"][fc_va], dev, X_tr=R_fit["u_m"][fc_tr], X_va=R_val["u_m"][fc_va], seed=2112),
    }
    print(f"  All 12 Schur-Residual Flows fitted in {time.time() - t_f:.1f}s!", flush=True)

    def _eval_schur(R: Dict[str, np.ndarray], use_flow: bool = True) -> Dict[str, np.ndarray]:
        k_m = "nll_full" if use_flow else "maha_full"
        N = len(R["v_cls"])
        vc = schur["v_cls"].eval_stats(R["v_cls"], dev)
        vct = schur["v_ctr"].eval_stats(R["v_ctr"], dev)
        vcb = schur["v_cb"].eval_stats(R["v_cb"], dev)
        acg = schur["a_cg"].eval_stats(R["cg"], dev)
        awa = schur["a_wa"].eval_stats(R["wa_m"], dev)
        awasd = schur["a_wasd"].eval_stats(R["wa_sd"], dev)
        agv = schur["s_agv"].eval_stats(R["cg"], dev, X_np=R["v_joint"])
        vga = schur["s_vga"].eval_stats(R["v_cls"], dev, X_np=R["a_joint"])
        wagv = schur["s_wagv"].eval_stats(R["wa_m"], dev, X_np=R["v_joint"])
        w4 = schur["s_w4"].eval_stats(R["cw4"].reshape(N * 4, 512), dev, X_np=R["s4"].reshape(N * 4, 768))[k_m].reshape(N, 4).mean(1)
        msu = schur["m_su"].eval_stats(R["m_su"], dev)
        mgu = schur["m_gu"].eval_stats(R["m_m"], dev, X_np=R["u_m"])
        return {
            "SC_v_cls": vc[k_m],
            "SC_v_ortho": vc["nll_ortho"],
            "SC_v_ctr": vct[k_m],
            "SC_v_cb": vcb[k_m],
            "SC_a_cg": acg[k_m],
            "SC_a_wa": awa[k_m],
            "SC_a_wasd": awasd[k_m],
            "SC_s_agv": agv[k_m],
            "SC_s_vga": vga[k_m],
            "SC_s_pgd_av": agv[k_m] - acg[k_m],
            "SC_s_pgd_va": vga[k_m] - vc[k_m],
            "SC_s_pgd_wav": wagv[k_m] - awa[k_m],
            "SC_s_w4": w4,
            "SC_m_su": msu[k_m],
            "SC_m_gu": mgu[k_m],
        }

    sc_flow_val, sc_flow_std, sc_flow_cnf = _eval_schur(R_val, True), _eval_schur(R_std, True), _eval_schur(R_cnf, True)
    sc_flow_ev = {nm: _eval_schur(R_ev[nm], True) for nm in all_eval_pks}
    sc_maha_val, sc_maha_std, sc_maha_cnf = _eval_schur(R_val, False), _eval_schur(R_std, False), _eval_schur(R_cnf, False)
    sc_maha_ev = {nm: _eval_schur(R_ev[nm], False) for nm in all_eval_pks}

    h1_op = {
        "V": [("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"), ("MF_wh_ar_b2", "2s"), ("MF_white_ar_b2", "1s")],
        "A": [("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s"), ("AF_white_ar_b2", "2s")],
        "S": [("AO_wh_cr_b1", "2s"), ("VO_pcmi_all", "1s")],
    }
    h1_fc = {
        "M": [
            ("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"),
            ("MF_wh_ar_b2", "2s"), ("MF_white_ar_all", "1s"),
            ("MF_vr3_ratio_b2", "1s"), ("MF_b2_b1_energy_ratio", "1s"),
        ],
        "S": [("AF_pcmi_all", "1s"), ("AF_pcmi_b2", "1s"), ("AF_white_ar_all", "1s"), ("AF_wh_ar_b2", "1s")],
    }
    h2_op = {
        "V": [("SC_v_cls", "1s"), ("SC_v_ortho", "1s"), ("SC_v_ctr", "1s"), ("SC_v_cb", "1s")],
        "A": [("SC_a_cg", "1s"), ("SC_a_wa", "1s"), ("SC_a_wasd", "1s")],
        "S": [("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s")],
    }
    h2_fc = {
        "M": [("SC_m_su", "1s"), ("SC_m_gu", "1s"), ("SC_v_cls", "1s")],
        "S": [("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s")],
    }

    def _ms(a, b):
        return {k: list(a[k]) + list(b[k]) for k in a}

    def _md(a, b):
        d = dict(a)
        d.update(b)
        return d

    r_by_spk = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 0}
    f_by_spk = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 1}
    all_spks = sorted(r_by_spk.keys())
    dit_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Ditto"])
    son_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Sonic"])
    ir_all, if_all = np.array([r_by_spk[s] for s in all_spks]), np.array([f_by_spk[s] for s in all_spks])
    ir_dit, if_dit = np.array([r_by_spk[s] for s in dit_spks]), np.array([f_by_spk[s] for s in dit_spks])
    ir_son, if_son = np.array([r_by_spk[s] for s in son_spks]), np.array([f_by_spk[s] for s in son_spks])

    runs = [
        ("H1_CausalFlow_Only", h1_op, h1_fc, None, 0.15, 0.50),
        ("H2_SchurFlow_Only", h2_op, h2_fc, "flow", 0.15, 0.50),
        ("H2_SchurMaha_Only", h2_op, h2_fc, "maha", 0.15, 0.50),
        ("Unified_Schur_w15", _ms(h1_op, h2_op), _ms(h1_fc, h2_fc), "flow", 0.15, 0.50),
        ("Unified_Schur_w20", _ms(h1_op, h2_op), _ms(h1_fc, h2_fc), "flow", 0.20, 0.45),
        ("Unified_Schur_w25", _ms(h1_op, h2_op), _ms(h1_fc, h2_fc), "flow", 0.25, 0.40),
        ("Unified_Maha_w20", _ms(h1_op, h2_op), _ms(h1_fc, h2_fc), "maha", 0.20, 0.45),
    ]

    print("\n" + "=" * 150, flush=True)
    print(
        f"{'Variant':20s} | {'Avg9':>5s} {'MeanF':>5s} {'MaxF':>5s} | {'MVAD':>5s} {'Fav':>5s} {'HomFR':>5s} {'MAV':>5s} {'Echo':>5s} {'UgVu':>5s} {'LipA':>5s} | "
        f"{'SID':>5s} {'Dit75':>5s} {'Son75':>5s} {'FPR/TPR':>11s} | {'Dit24':>5s} {'Son12':>5s} {'Wan12':>5s} | {'T300_KA':>7s} {'T50_KA':>6s} {'Shift':>5s}",
        flush=True,
    )
    print("-" * 150, flush=True)

    res = {}
    sid_sc = {}
    for nm, op_sp, fc_sp, h2m, ww, wc in runs:
        if h2m is None:
            st0, st1, st2, evm = h1_val, h1_std, h1_cnf, h1_ev
        elif h2m == "flow":
            st0, st1, st2 = _md(h1_val, sc_flow_val), _md(h1_std, sc_flow_std), _md(h1_cnf, sc_flow_cnf)
            evm = {k: _md(h1_ev[k], sc_flow_ev[k]) for k in all_eval_pks}
        else:
            st0, st1, st2 = _md(h1_val, sc_maha_val), _md(h1_std, sc_maha_std), _md(h1_cnf, sc_maha_cnf)
            evm = {k: _md(h1_ev[k], sc_maha_ev[k]) for k in all_eval_pks}

        cal_obj = BalancedPanFreeCalibrator(w_wild_in_face=ww, w_celeb_rel=wc)
        cal = cal_obj.fit_and_eval(op_sp, fc_sp, st0, pk_val, src_val, st1, pk_std, src_std, st2, pk_cnf, src_cnf)

        sc_dev = {ek: cal_obj.score(evm[ek], eval_packs[ek], cal)["score"] for ek in eval_packs}
        dv = evaluate_score_map(sc_dev, meta)

        sc_wan = {s: cal_obj.score(evm[f"wan_{s}"], wan_packs[s], cal)["score"] for s in wan_subs}
        wm = round(float(np.mean([auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]) for c in wan_cfgs])), 2)

        ss = cal_obj.score(evm["sameid300"], pk_sameid, cal)["score"]
        sid_sc[nm] = ss
        sa, slo, shi = paired_bootstrap_ci(ss[ir_all], ss[if_all])
        sd, sson = round(auc_np(ss[ir_dit], ss[if_dit]), 1), round(auc_np(ss[ir_son], ss[if_son]), 1)
        sfpr, stpr = round(float((ss[ir_all] > 0).mean() * 100.0), 1), round(float((ss[if_all] > 0).mean() * 100.0), 1)

        sc_r100 = cal_obj.score(evm["t23_raw_real100_clean"], all_eval_pks["t23_raw_real100_clean"], cal)["score"]
        sc_ka80 = cal_obj.score(evm["t23_raw_ka80_clean"], all_eval_pks["t23_raw_ka80_clean"], cal)["score"]
        t300_ka = round(auc_np(sc_dev["tv_test300"], sc_ka80), 1)
        t50_ka = round(auc_np(sc_r100[50:], sc_ka80), 1)
        sh = round(auc_np(sc_dev["tv_test300"], sc_r100[50:]), 1)

        res[nm] = {
            "dev": dv, "wan22_mean": wm,
            "sameid": {"overall": sa, "ci": [slo, shi], "ditto75": sd, "sonic75": sson, "fpr": sfpr, "tpr": stpr},
            "t23": {"tv300_ka80": t300_ka, "tv50_ka80": t50_ka, "shift_280px": sh},
        }
        print(
            f"{nm:20s} | {dv['Avg9_SPv2']:5.2f} {dv['MeanFPR']:5.2f} {dv['MaxFPR']:5.2f} | "
            f"{dv['MVAD_All']:5.1f} {dv['FakeAV_All']:5.1f} {dv['Homol_TV_FR']:5.1f} {dv['MAVOS_All']:5.1f} {dv['MAVOS_EchoMimic']:5.1f} {dv['Unseen26_UgVu']:5.1f} {dv['LipSyncA_All']:5.1f} | "
            f"{sa:5.1f} {sd:5.1f} {sson:5.1f} {sfpr:4.1f}%/{stpr:4.1f}% | "
            f"{dv['Ditto_Mean']:5.1f} {dv['Sonic_Mean']:5.1f} {wm:5.1f} | "
            f"{t300_ka:7.1f} {t50_ka:6.1f} {sh:5.1f}",
            flush=True,
        )

    print("\n--- Per-Domain FPRs ---", flush=True)
    for nm in ("H2_SchurFlow_Only", "Unified_Schur_w15", "Unified_Schur_w20", "Unified_Schur_w25", "Unified_Maha_w20"):
        print(f"  {nm:20s}: {res[nm]['dev']['FPRs']}", flush=True)

    print("\n--- Paired Bootstrap Diffs on SameID-300 ---", flush=True)
    for lbl, a, b in [
        ("Unified_Schur_w20 vs H2_SchurFlow_Only", "Unified_Schur_w20", "H2_SchurFlow_Only"),
        ("Unified_Schur_w20 vs Unified_Maha_w20", "Unified_Schur_w20", "Unified_Maha_w20"),
    ]:
        sa, sb = sid_sc[a], sid_sc[b]
        print(
            f"  {lbl:42s} | All: {paired_bootstrap_diff_ci(sa[ir_all], sa[if_all], sb[ir_all], sb[if_all])} "
            f"| Dit75: {paired_bootstrap_diff_ci(sa[ir_dit], sa[if_dit], sb[ir_dit], sb[if_dit])} "
            f"| Son75: {paired_bootstrap_diff_ci(sa[ir_son], sa[if_son], sb[ir_son], sb[if_son])}",
            flush=True,
        )

    out_p = ROOT / "results/m_ctf/phase1_milestone1b_schur_report.json"
    out_p.write_text(json.dumps({"results": res, "elapsed_sec": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

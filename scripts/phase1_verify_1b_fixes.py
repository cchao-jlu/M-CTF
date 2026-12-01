#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast (~2 min) Surgical Verification of the 3 Milestone 1B Fixes (reusing cached Head 1):
  Fix 1: Split Head 2 FactorizedSubspaceResidualFlow output into principal 64-D flow + explicit
         conditional orthogonal-complement channel (`ll[..., -1]`, fixing the 1/65 drowning bug!)
         + foreground-background `v_cb` subspace-residual flow.
  Fix 2: Fix Head 1 Multi-Horizon channel directions (`VO_vr3_ar_all` 2-sided, `MF_vr3_ratio_b2` &
         `MF_b2_b1_energy_ratio` 1-sided, drop reversed 0-lookahead `MF_pcmi`, keep causal `AF_pcmi`).
  Fix 3: Fix pan-free portrait calibration mixture quotas (`w_wild_in_face` + balanced `CelebVHQ_Wild`)
         so BOTH wild-face FPR (`UGC/Humo/MAVOS <= 6.5%`) AND `SameID-300` operating point (`FPR ~ 3-5%`)
         are healthy without ANY `bd_vel` velocity damping!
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

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import (
    TAU_95,
    _l2,
    _p2z,
    _sp,
    g_face_gate,
    _gpu_fit_prec,
    _gpu_eval_prec,
    _gpu_fit_ridge_prec,
    _gpu_eval_ridge_prec,
)
from causal_av_jepa.unified_mctf_causal import (
    FactorizedSubspaceResidualFlow,
    SubspaceResidualProjector,
    train_static_subspace_flow,
)
from scripts.phase1_ablate_dualhead_and_flows import (
    CleanCalibrator,
    auc_np,
    extract_clean_static_reps,
    paired_bootstrap_ci,
    paired_bootstrap_diff_ci,
)
from scripts.stage1_train_and_eval_mctf import (
    load_eval_packs,
    load_real25k_shards,
    subset_np_pack,
)
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map


@torch.no_grad()
def eval_static_flow_split_ortho(
    model: FactorizedSubspaceResidualFlow,
    v: torch.Tensor,
    a: torch.Tensor,
    dev: torch.device,
    prefix: str,
    has_ortho: bool = True,
    bs: int = 512,
) -> Dict[str, np.ndarray]:
    """Evaluate FactorizedSubspaceResidualFlow WITHOUT drowning the orthogonal complement 1-to-64!

    Separates:
      - `nll_v_par`, `nll_a_par`: 64-D principal subspace NLL
      - `nll_v_ortho`, `nll_a_ortho`: exact conditional NLL of the orthogonal-complement energy
        `r_perp` conditioned on `z_par` (and cross-modality via the lower-triangular Cholesky factor!)
      - `r_v_raw`, `r_a_raw`: the input standardized orthogonal residual energy coordinate `v[:, -1]`, `a[:, -1]`
        (exact whitened orthogonal Mahalanobis residual when `variant == proj64_white_ortho`)
      - `pgd_av`, `pgd_va`: cross-modal predictive gain deficit on the principal subspace + ortho
    """
    model.eval()
    keys = (
        "nll_agv_par", "nll_vga_par", "nll_am_par", "nll_vm_par",
        "nll_agv_ortho", "nll_vga_ortho", "nll_am_ortho", "nll_vm_ortho",
        "r_v_ortho", "r_a_ortho",
        "pgd_av", "pgd_va",
        "wh_agv", "wh_vga",
    )
    out: Dict[str, List[np.ndarray]] = {f"{prefix}_{k}": [] for k in keys}

    def _wh1(u: torch.Tensor) -> torch.Tensor:
        d = float(u.shape[-1])
        r = u.pow(2).sum(-1) / d
        z = (torch.pow(r.clamp_min(1e-6), 1.0 / 3.0) - (1.0 - 2.0 / (9.0 * d))) / math.sqrt(2.0 / (9.0 * d))
        return z.clamp(-5.0, 5.0)

    for i0 in range(0, v.shape[0], bs):
        vb, ab = v[i0 : i0 + bs].to(dev), a[i0 : i0 + bs].to(dev)
        u_agv, ll_agv, u_am, ll_am, u_vga, ll_vga, u_vm, ll_vm = model.forward_all(vb, ab)
        sl = slice(None, -1) if has_ortho else slice(None)

        out[f"{prefix}_nll_agv_par"].append((-ll_agv[:, sl].mean(-1)).cpu().numpy())
        out[f"{prefix}_nll_vga_par"].append((-ll_vga[:, sl].mean(-1)).cpu().numpy())
        out[f"{prefix}_nll_am_par"].append((-ll_am[:, sl].mean(-1)).cpu().numpy())
        out[f"{prefix}_nll_vm_par"].append((-ll_vm[:, sl].mean(-1)).cpu().numpy())

        if has_ortho:
            out[f"{prefix}_nll_agv_ortho"].append((-ll_agv[:, -1]).cpu().numpy())
            out[f"{prefix}_nll_vga_ortho"].append((-ll_vga[:, -1]).cpu().numpy())
            out[f"{prefix}_nll_am_ortho"].append((-ll_am[:, -1]).cpu().numpy())
            out[f"{prefix}_nll_vm_ortho"].append((-ll_vm[:, -1]).cpu().numpy())
            # One-sided upper energy of orthogonal complement (exact whitened ortho residual)
            out[f"{prefix}_r_v_ortho"].append(vb[:, -1].cpu().numpy())
            out[f"{prefix}_r_a_ortho"].append(ab[:, -1].cpu().numpy())
        else:
            zeros = np.zeros(len(vb), dtype=np.float32)
            for k in ("nll_agv_ortho", "nll_vga_ortho", "nll_am_ortho", "nll_vm_ortho", "r_v_ortho", "r_a_ortho"):
                out[f"{prefix}_{k}"].append(zeros)

        out[f"{prefix}_pgd_av"].append((ll_am.mean(-1) - ll_agv.mean(-1)).cpu().numpy())
        out[f"{prefix}_pgd_va"].append((ll_vm.mean(-1) - ll_vga.mean(-1)).cpu().numpy())
        out[f"{prefix}_wh_agv"].append(_wh1(u_agv).cpu().numpy())
        out[f"{prefix}_wh_vga"].append(_wh1(u_vga).cpu().numpy())

    return {k: np.concatenate(val, 0).astype(np.float64) for k, val in out.items()}


class BalancedPanFreeCalibrator(CleanCalibrator):
    """Clean pan-free calibrator with explicit wild-face mixture quota matching `border_aware=False`."""

    def __init__(self, w_wild_in_face: float = 0.28, w_celeb_rel: float = 0.45, face_bw: float = 0.30, pi_op_hm: float = 0.35):
        super().__init__(include_celebvhq=True, face_bw=face_bw, pi_op_hm=pi_op_hm)
        self.w_wild_in_face = w_wild_in_face
        self.w_celeb_rel = w_celeb_rel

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

        # Portrait sources: TalkVid(1.0) + TightCrop(0.5) + LAVDF(0.5) + CelebVHQ(w_celeb_rel)
        wf[mt] = 1.0 / max(mt.sum(), 1)
        wf[mc] = 0.5 / max(mc.sum(), 1)
        wf[ml] = 0.5 / max(ml.sum(), 1)
        if mcb.any() and self.w_celeb_rel > 0:
            wf[mcb] = self.w_celeb_rel / max(mcb.sum(), 1)
        # Normalize portrait sum to (1 - w_wild_in_face)
        port_sum = wf.sum()
        if port_sum > 0:
            wf *= (1.0 - self.w_wild_in_face) / port_sum
        if mw.any() and self.w_wild_in_face > 0:
            # Equal split between HarmonySet & VGGSound wild faces
            mwh = ss_f == "HarmonySet"
            mwv = ss_f == "VGGSound"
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


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== [Phase 1 Milestone 1B-Fix] Verifying Ortho-Split Head 2 + Causal Multi-Horizon Head 1 + Pan-Free Cal ===", flush=True)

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
    print(f"  [CacheHit] Loaded Head 1 strict causal flow stats ({len(h1_val)} keys)", flush=True)

    # Extract clean static reps (include v_cls, v_ctr, v_cb separately AND joint)
    gf_fit = g_face_gate(pk_fit, border_aware=False)
    gf_val = g_face_gate(pk_val, border_aware=False)
    fc_tr, fc_va = gf_fit >= 0.45, gf_val >= 0.45

    R_fit = extract_clean_static_reps(pk_fit)
    R_val = extract_clean_static_reps(pk_val)
    R_std = extract_clean_static_reps(pk_std)
    R_cnf = extract_clean_static_reps(pk_cnf)
    R_ev = {nm: extract_clean_static_reps(pk) for nm, pk in all_eval_pks.items()}

    # Fit real-only SubspaceResidualProjectors (exact Mahalanobis orthogonal split!)
    proj_vop = SubspaceResidualProjector(d_par=64, reg=0.015).fit(R_fit["v_open"])
    proj_vcb = SubspaceResidualProjector(d_par=48, reg=0.015).fit(R_fit["v_cb"])
    proj_aop = SubspaceResidualProjector(d_par=64, reg=0.015).fit(R_fit["a_open"])
    proj_vfc = SubspaceResidualProjector(d_par=64, reg=0.015).fit(R_fit["v_face"][fc_tr])
    proj_afc = SubspaceResidualProjector(d_par=64, reg=0.015).fit(R_fit["a_face"][fc_tr])
    proj_mm = SubspaceResidualProjector(d_par=64, reg=0.015).fit(R_fit["m_m"][fc_tr])
    proj_um = SubspaceResidualProjector(d_par=64, reg=0.015).fit(R_fit["u_m"][fc_tr])

    h2_val, h2_std, h2_cnf, h2_ev = {}, {}, {}, {}

    for var_tag, var_mode, has_o in [
        ("S1_Proj64", "proj64", False),
        ("S2_RawOrtho_Split", "proj64_raw_ortho", True),
        ("S3_WhiteOrtho_Split", "proj64_white_ortho", True),
    ]:
        print(f"  Training Head 2 `{var_tag}` (with split ortho evaluation)...", flush=True)
        fl_op, lg_op = train_static_subspace_flow(
            torch.from_numpy(proj_vop.transform(R_fit["v_open"], var_mode)),
            torch.from_numpy(proj_aop.transform(R_fit["a_open"], var_mode)),
            torch.from_numpy(proj_vop.transform(R_val["v_open"], var_mode)),
            torch.from_numpy(proj_aop.transform(R_val["a_open"], var_mode)),
            dev, epochs=35, bs=512, lr=1.4e-3, dm=256, seed=2040,
        )
        fl_fc, lg_fc = train_static_subspace_flow(
            torch.from_numpy(proj_vfc.transform(R_fit["v_face"][fc_tr], var_mode)),
            torch.from_numpy(proj_afc.transform(R_fit["a_face"][fc_tr], var_mode)),
            torch.from_numpy(proj_vfc.transform(R_val["v_face"][fc_va], var_mode)),
            torch.from_numpy(proj_afc.transform(R_val["a_face"][fc_va], var_mode)),
            dev, epochs=35, bs=512, lr=1.4e-3, dm=256, seed=2041,
        )
        fl_mu, lg_mu = train_static_subspace_flow(
            torch.from_numpy(proj_um.transform(R_fit["u_m"][fc_tr], var_mode)),
            torch.from_numpy(proj_mm.transform(R_fit["m_m"][fc_tr], var_mode)),
            torch.from_numpy(proj_um.transform(R_val["u_m"][fc_va], var_mode)),
            torch.from_numpy(proj_mm.transform(R_val["m_m"][fc_va], var_mode)),
            dev, epochs=35, bs=512, lr=1.4e-3, dm=256, seed=2042,
        )
        print(f"    {var_tag}: open={lg_op['best_val_nll']}, face_va={lg_fc['best_val_nll']}, face_mu={lg_mu['best_val_nll']}", flush=True)

        def _ev_h2(R: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            d = {}
            d.update(eval_static_flow_split_ortho(
                fl_op, torch.from_numpy(proj_vop.transform(R["v_open"], var_mode)),
                torch.from_numpy(proj_aop.transform(R["a_open"], var_mode)), dev, "SOP", has_o,
            ))
            d.update(eval_static_flow_split_ortho(
                fl_fc, torch.from_numpy(proj_vfc.transform(R["v_face"], var_mode)),
                torch.from_numpy(proj_afc.transform(R["a_face"], var_mode)), dev, "SFC", has_o,
            ))
            d.update(eval_static_flow_split_ortho(
                fl_mu, torch.from_numpy(proj_um.transform(R["u_m"], var_mode)),
                torch.from_numpy(proj_mm.transform(R["m_m"], var_mode)), dev, "SMU", has_o,
            ))
            if has_o:
                # Include v_cb orthogonal residual scalar from same projector family
                d["SVCB_r_ortho"] = proj_vcb.transform(R["v_cb"], var_mode)[:, -1].astype(np.float64)
            else:
                d["SVCB_r_ortho"] = np.zeros(len(R["v_cb"]), dtype=np.float64)
            return d

        h2_val[var_tag] = _ev_h2(R_val)
        h2_std[var_tag] = _ev_h2(R_std)
        h2_cnf[var_tag] = _ev_h2(R_cnf)
        h2_ev[var_tag] = {nm: _ev_h2(R_ev[nm]) for nm in all_eval_pks}
        del fl_op, fl_fc, fl_mu
        torch.cuda.empty_cache()

    # S4 Full-Rank Mahalanobis + Ridge Baseline (zero V_tan_cls, M_tan_m, kNN)
    maha_p = {
        "v_cls": _gpu_fit_prec(R_fit["v_cls"], dev, 0.015, 32),
        "v_ctr": _gpu_fit_prec(R_fit["v_ctr"], dev, 0.015, 32),
        "v_cb": _gpu_fit_prec(R_fit["v_cb"], dev, 0.015, 24),
        "cg": _gpu_fit_prec(R_fit["cg"], dev, 0.015, 24),
        "wa": _gpu_fit_prec(R_fit["wa_m"], dev, 0.015, 24),
        "r_agv": _gpu_fit_ridge_prec(R_fit["v_open"], R_fit["cg"], dev, 0.02),
        "r_vga": _gpu_fit_ridge_prec(R_fit["a_open"], R_fit["v_cls"], dev, 0.02),
        "r_wagv": _gpu_fit_ridge_prec(R_fit["v_open"], R_fit["wa_m"], dev, 0.02),
        "r_mu": _gpu_fit_ridge_prec(R_fit["u_m"][fc_tr], R_fit["m_m"][fc_tr], dev, 0.02),
        "p_m": _gpu_fit_prec(R_fit["m_m"][fc_tr], dev, 0.015, 24),
    }

    def _ev_s4(R: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        a_cg = _gpu_eval_prec(R["cg"], maha_p["cg"], dev, "P_full")
        v_cls = _gpu_eval_prec(R["v_cls"], maha_p["v_cls"], dev, "P_full")
        a_wa = _gpu_eval_prec(R["wa_m"], maha_p["wa"], dev, "P_full")
        agv = _gpu_eval_ridge_prec(R["v_open"], R["cg"], maha_p["r_agv"], dev)
        vga = _gpu_eval_ridge_prec(R["a_open"], R["v_cls"], maha_p["r_vga"], dev)
        wagv = _gpu_eval_ridge_prec(R["v_open"], R["wa_m"], maha_p["r_wagv"], dev)
        return {
            "S4_v_cls": v_cls, "S4_v_ortho": _gpu_eval_prec(R["v_cls"], maha_p["v_cls"], dev, "P_ortho"),
            "S4_v_ctr": _gpu_eval_prec(R["v_ctr"], maha_p["v_ctr"], dev, "P_full"),
            "S4_v_cb": _gpu_eval_prec(R["v_cb"], maha_p["v_cb"], dev, "P_full"),
            "S4_a_cg": a_cg, "S4_a_wa": a_wa, "S4_agv": agv, "S4_vga": vga,
            "S4_pcmi_av": agv - a_cg, "S4_pcmi_va": vga - v_cls, "S4_pcmi_wav": wagv - a_wa,
            "S4_m_full": _gpu_eval_prec(R["m_m"], maha_p["p_m"], dev, "P_full"),
            "S4_m_given_u": _gpu_eval_ridge_prec(R["u_m"], R["m_m"], maha_p["r_mu"], dev),
        }

    h2_val["S4_FullMaha"] = _ev_s4(R_val)
    h2_std["S4_FullMaha"] = _ev_s4(R_std)
    h2_cnf["S4_FullMaha"] = _ev_s4(R_cnf)
    h2_ev["S4_FullMaha"] = {nm: _ev_s4(R_ev[nm]) for nm in all_eval_pks}

    # --- Fixed Head 1 Spec (causal AF_pcmi + 2-sided VO_vr3_ar_all + 1-sided MF_vr3_ratio_b2 & b2_b1) ---
    h1_op_fix = {
        "V": [("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"), ("MF_wh_ar_b2", "2s"), ("MF_white_ar_b2", "1s")],
        "A": [("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s"), ("AF_white_ar_b2", "2s")],
        "S": [("AO_wh_cr_b1", "2s"), ("VO_pcmi_all", "1s")],
    }
    h1_fc_fix = {
        "M": [
            ("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"),
            ("MF_wh_ar_b2", "2s"), ("MF_white_ar_all", "1s"),
            ("MF_vr3_ratio_b2", "1s"), ("MF_b2_b1_energy_ratio", "1s"),
        ],
        "S": [
            ("AF_pcmi_all", "1s"), ("AF_pcmi_b2", "1s"),
            ("AF_white_ar_all", "1s"), ("AF_wh_ar_b2", "1s"),
        ],
    }

    # --- Fixed Head 2 Spec: Explicit Orthogonal-Complement Channel (NOT drowned 1-to-64!) ---
    h2_proj64_op = {
        "V": [("SOP_nll_vm_par", "1s"), ("SOP_wh_vga", "2s")],
        "A": [("SOP_nll_am_par", "1s"), ("SOP_wh_agv", "2s")],
        "S": [("SOP_nll_agv_par", "1s"), ("SOP_nll_vga_par", "1s"), ("SOP_pgd_av", "1s"), ("SOP_pgd_va", "1s")],
    }
    h2_proj64_fc = {
        "M": [("SMU_nll_agv_par", "1s"), ("SMU_nll_am_par", "1s"), ("SFC_nll_vm_par", "1s")],
        "S": [("SFC_nll_agv_par", "1s"), ("SFC_nll_vga_par", "1s"), ("SFC_pgd_av", "1s"), ("SFC_pgd_va", "1s")],
    }

    h2_ortho_op = {
        "V": [("SOP_r_v_ortho", "1s"), ("SOP_nll_vga_ortho", "1s"), ("SVCB_r_ortho", "1s"), ("SOP_nll_vm_par", "1s")],
        "A": [("SOP_r_a_ortho", "1s"), ("SOP_nll_agv_ortho", "1s"), ("SOP_nll_am_par", "1s")],
        "S": [("SOP_nll_agv_ortho", "1s"), ("SOP_nll_vga_ortho", "1s"), ("SOP_pgd_av", "1s"), ("SOP_pgd_va", "1s")],
    }
    h2_ortho_fc = {
        "M": [("SMU_r_a_ortho", "1s"), ("SMU_nll_agv_ortho", "1s"), ("SFC_r_v_ortho", "1s"), ("SMU_nll_agv_par", "1s")],
        "S": [("SFC_nll_agv_ortho", "1s"), ("SFC_nll_vga_ortho", "1s"), ("SFC_pgd_av", "1s"), ("SFC_pgd_va", "1s"), ("SOP_pgd_av", "1s"), ("SOP_pgd_va", "1s")],
    }

    h2_s4_op = {
        "V": [("S4_v_cls", "1s"), ("S4_v_ortho", "1s"), ("S4_v_ctr", "1s"), ("S4_v_cb", "1s")],
        "A": [("S4_a_cg", "1s"), ("S4_a_wa", "1s")],
        "S": [("S4_agv", "1s"), ("S4_vga", "1s"), ("S4_pcmi_av", "1s"), ("S4_pcmi_va", "1s"), ("S4_pcmi_wav", "1s")],
    }
    h2_s4_fc = {
        "M": [("S4_m_full", "1s"), ("S4_m_given_u", "1s"), ("S4_v_cls", "1s")],
        "S": [("S4_agv", "1s"), ("S4_vga", "1s"), ("S4_pcmi_av", "1s"), ("S4_pcmi_va", "1s"), ("S4_pcmi_wav", "1s")],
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
        ("H1_Fix_CausalFlow", h1_op_fix, h1_fc_fix, None, 0.25, 0.40),
        ("H2_S1_Proj64", h2_proj64_op, h2_proj64_fc, "S1_Proj64", 0.25, 0.40),
        ("H2_S2_RawOrthoFix", h2_ortho_op, h2_ortho_fc, "S2_RawOrtho_Split", 0.25, 0.40),
        ("H2_S3_WhiteOrthoFix", h2_ortho_op, h2_ortho_fc, "S3_WhiteOrtho_Split", 0.25, 0.40),
        ("H2_S4_FullMaha", h2_s4_op, h2_s4_fc, "S4_FullMaha", 0.25, 0.40),
        ("Dual_S1_Proj64", _ms(h1_op_fix, h2_proj64_op), _ms(h1_fc_fix, h2_proj64_fc), "S1_Proj64", 0.25, 0.40),
        ("Dual_S2_RawOrthoFix", _ms(h1_op_fix, h2_ortho_op), _ms(h1_fc_fix, h2_ortho_fc), "S2_RawOrtho_Split", 0.25, 0.40),
        ("Dual_S3_White_w25", _ms(h1_op_fix, h2_ortho_op), _ms(h1_fc_fix, h2_ortho_fc), "S3_WhiteOrtho_Split", 0.25, 0.40),
        ("Dual_S3_White_w35", _ms(h1_op_fix, h2_ortho_op), _ms(h1_fc_fix, h2_ortho_fc), "S3_WhiteOrtho_Split", 0.35, 0.30),
        ("Dual_S3_White_w45", _ms(h1_op_fix, h2_ortho_op), _ms(h1_fc_fix, h2_ortho_fc), "S3_WhiteOrtho_Split", 0.45, 0.20),
        ("Dual_S4_FullMaha_w35", _ms(h1_op_fix, h2_s4_op), _ms(h1_fc_fix, h2_s4_fc), "S4_FullMaha", 0.35, 0.30),
    ]

    print("\n" + "=" * 150, flush=True)
    print(
        f"{'Variant':22s} | {'Avg9':>5s} {'MeanF':>5s} {'MaxF':>5s} | {'MVAD':>5s} {'Fav':>5s} {'HomFR':>5s} {'Echo':>5s} {'UgVu':>5s} {'LipA':>5s} | "
        f"{'SID':>5s} {'Dit75':>5s} {'Son75':>5s} {'FPR/TPR':>11s} | {'Dit24':>5s} {'Son12':>5s} {'Wan12':>5s} | {'T300_KA':>7s} {'T50_KA':>6s} {'Shift':>5s}",
        flush=True,
    )
    print("-" * 150, flush=True)

    out_res = {}
    sid_sc = {}
    for nm, op_sp, fc_sp, h2k, ww, wc in runs:
        st0 = h1_val if h2k is None else _md(h1_val, h2_val[h2k])
        st1 = h1_std if h2k is None else _md(h1_std, h2_std[h2k])
        st2 = h1_cnf if h2k is None else _md(h1_cnf, h2_cnf[h2k])
        cal_obj = BalancedPanFreeCalibrator(w_wild_in_face=ww, w_celeb_rel=wc)
        cal = cal_obj.fit_and_eval(op_sp, fc_sp, st0, pk_val, src_val, st1, pk_std, src_std, st2, pk_cnf, src_cnf)

        sc_dev = {ek: cal_obj.score(h1_ev[ek] if h2k is None else _md(h1_ev[ek], h2_ev[h2k][ek]), eval_packs[ek], cal)["score"] for ek in eval_packs}
        dv = evaluate_score_map(sc_dev, meta)

        sc_wan = {s: cal_obj.score(h1_ev[f"wan_{s}"] if h2k is None else _md(h1_ev[f"wan_{s}"], h2_ev[h2k][f"wan_{s}"]), wan_packs[s], cal)["score"] for s in wan_subs}
        wm = round(float(np.mean([auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]) for c in wan_cfgs])), 2)

        ss = cal_obj.score(h1_ev["sameid300"] if h2k is None else _md(h1_ev["sameid300"], h2_ev[h2k]["sameid300"]), pk_sameid, cal)["score"]
        sid_sc[nm] = ss
        sa, slo, shi = paired_bootstrap_ci(ss[ir_all], ss[if_all])
        sd, sson = round(auc_np(ss[ir_dit], ss[if_dit]), 1), round(auc_np(ss[ir_son], ss[if_son]), 1)
        sfpr, stpr = round(float((ss[ir_all] > 0).mean() * 100.0), 1), round(float((ss[if_all] > 0).mean() * 100.0), 1)

        def _sc(ek):
            return cal_obj.score(h1_ev[ek] if h2k is None else _md(h1_ev[ek], h2_ev[h2k][ek]), all_eval_pks[ek], cal)["score"]

        t300_ka = round(auc_np(sc_dev["tv_test300"], _sc("t23_raw_ka80_clean")), 1)
        t50_ka = round(auc_np(_sc("t23_raw_real100_clean")[50:], _sc("t23_raw_ka80_clean")), 1)
        sh = round(auc_np(sc_dev["tv_test300"], _sc("t23_raw_real100_clean")[50:]), 1)

        out_res[nm] = {
            "dev": dv, "wan22_mean": wm,
            "sameid": {"overall": sa, "ci": [slo, shi], "ditto75": sd, "sonic75": sson, "fpr": sfpr, "tpr": stpr},
            "t23": {"tv300_ka80": t300_ka, "tv50_ka80": t50_ka, "shift_280px": sh},
        }
        print(
            f"{nm:22s} | {dv['Avg9_SPv2']:5.2f} {dv['MeanFPR']:5.2f} {dv['MaxFPR']:5.2f} | "
            f"{dv['MVAD_All']:5.1f} {dv['FakeAV_All']:5.1f} {dv['Homol_TV_FR']:5.1f} {dv['MAVOS_EchoMimic']:5.1f} {dv['Unseen26_UgVu']:5.1f} {dv['LipSyncA_All']:5.1f} | "
            f"{sa:5.1f} {sd:5.1f} {sson:5.1f} {sfpr:4.1f}%/{stpr:4.1f}% | "
            f"{dv['Ditto_Mean']:5.1f} {dv['Sonic_Mean']:5.1f} {wm:5.1f} | "
            f"{t300_ka:7.1f} {t50_ka:6.1f} {sh:5.1f}",
            flush=True,
        )

    print("\n--- Per-Domain FPRs of Top Candidates ---", flush=True)
    for nm in ("H2_S3_WhiteOrthoFix", "Dual_S3_White_w25", "Dual_S3_White_w35", "Dual_S3_White_w45", "Dual_S4_FullMaha_w35"):
        print(f"  {nm:22s}: {out_res[nm]['dev']['FPRs']}", flush=True)

    print("\n--- Paired Bootstrap Diffs on SameID-300 ---", flush=True)
    for lbl, a, b in [
        ("Dual_S3_w35 vs H2_S3 (Flow Gain)", "Dual_S3_White_w35", "H2_S3_WhiteOrthoFix"),
        ("Dual_S3_w35 vs Dual_S1 (WhiteOrtho Gain)", "Dual_S3_White_w35", "Dual_S1_Proj64"),
        ("Dual_S3_w35 vs Dual_S2 (White vs RawOrtho)", "Dual_S3_White_w35", "Dual_S2_RawOrthoFix"),
    ]:
        sa, sb = sid_sc[a], sid_sc[b]
        print(
            f"  {lbl:42s} | All: {paired_bootstrap_diff_ci(sa[ir_all], sa[if_all], sb[ir_all], sb[if_all])} "
            f"| Dit75: {paired_bootstrap_diff_ci(sa[ir_dit], sa[if_dit], sb[ir_dit], sb[if_dit])} "
            f"| Son75: {paired_bootstrap_diff_ci(sa[ir_son], sa[if_son], sb[ir_son], sb[if_son])}",
            flush=True,
        )

    out_p = ROOT / "results/m_ctf/phase1_milestone1b_fix_report.json"
    out_p.write_text(json.dumps({"results": out_res, "elapsed_sec": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

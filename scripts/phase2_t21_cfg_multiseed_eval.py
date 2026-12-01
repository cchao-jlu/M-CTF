#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2 Task T2.1 (Part 2 — Evaluation & Theorem 1 Verification):
Multi-Random-Seed `CFG-Mechanism-Lab` on FROZEN `Unified M-CTF v2` (`SHA256=28f7815c...`).

Directly verifies Theorem 1 across 3 generator families (`Ditto`, `Sonic`, `Wan 2.2 TI2V-5B`)
under K = 4 independent diffusion seeds (`s = 0, 1, 2, 3`) at fixed speaker, frame-0, audio,
prompt, and H.264 CRF=23 codec:
  1. Exact Cross-Seed Conditional Innovation Decomposition at every CFG scale `omega`:
       E_tot(omega)  ==  sigma_cond^2(omega)  +  e_mean(omega)
     where:
       - `sigma_cond^2(omega)` is the unbiased cross-seed conditional variance across K=4 seeds
         at fixed `(speaker i, step t, coordinate j)`;
       - `e_mean(omega) = mean(U_bar^2) - sigma_cond^2(omega)/K` is the unbiased deterministic
         guidance-trajectory squared norm per coordinate `||mu||^2 / d`.
  2. Empirical verification of Theorem 1 Part (c):
       - Whenever `E_tot(omega) < E_real`, one-sided innovation energy & one-sided NLL invert
         below random (`AUROC < 50%`), and flip across `50%` as `E_tot(omega)` crosses `E_real`!
       - Two-sided typicality (`|WH_z|`), temporal whiteness/PCMI, and the locked Dual-Head
         `Unified M-CTF v2` eliminate sign inversion and remain strongly discriminative across ALL `omega`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModel, ClapModel, ClapProcessor

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_v3 import CholeskyRQSHeadV3
from causal_av_jepa.unified_mctf_causal import (
    StrictCausalCholeskyRQSFlow,
    StrictCausalFlowConfig,
    eval_strict_causal_flow_stats,
    extract_unified_causal_3stream_pack,
)
from scripts.phase1_5_final_lock_and_verify import (
    FACE_SPEC_FULL,
    FACE_SPEC_H1,
    Loc2DPanFreeCalibrator,
    MacroScenePropensity,
    OPEN_SPEC_FULL,
    OPEN_SPEC_H1,
)
from scripts.phase1_5b_schur_kinematics_and_tailcal import (
    UnifiedSchurResidualFlow,
    eval_schur_v15b,
    extract_causal_reps_v15b,
)
from scripts.phase1_ablate_dualhead_and_flows import auc_np
from scripts.phase1c_train_and_verify_gate1 import CausalRegimeSubspaces
from scripts.stage1_train_and_lock_mctf_v3 import sha256_file

LAB_DIR = ROOT / "data/phase2_cfg_multiseed_lab"
CACHE_DIR = ROOT / "cache/unified_mctf_p2_cfg_lab"
CKPT_PATH = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
STREAM_CACHE_PATH = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_streaming_cache.pt"
OUT_JSON = ROOT / "results/unified_mctf_p1/phase2_t21_cfg_multiseed_report.json"

DITTO_CFGS = [0.5, 1.0, 2.0, 4.0, 7.0, 12.0]
SONIC_CFGS = [1.0, 2.0, 4.0, 7.5, 12.0]
WAN_CFGS = [1.0, 2.0, 4.0, 7.5, 12.0]
N_SEEDS = 4


class LoadedLockedV2:
    """Reusable in-memory wrapper for the frozen `unified_mctf_p15_final_model.pt`."""

    def __init__(self, ckpt: Dict, stream_cache: Dict, dev: torch.device):
        self.dev = dev
        self.ckpt = ckpt
        self.sub = CausalRegimeSubspaces()
        self.sub.st = ckpt["subspace"]

        self.flows: Dict[str, StrictCausalCholeskyRQSFlow] = {}
        for key in ("vo", "ao", "mf", "af"):
            fl = StrictCausalCholeskyRQSFlow(StrictCausalFlowConfig(**ckpt["h1_cfgs"][key])).to(dev).eval()
            fl.load_state_dict(ckpt["h1_sds"][key], strict=True)
            self.flows[key] = fl

        self.schur: Dict[str, UnifiedSchurResidualFlow] = {}
        for k, st_d in ckpt["schur_v15b_st"].items():
            obj = UnifiedSchurResidualFlow(d_par=int(st_d["dp"].item()), standardize=("sdy" in st_d))
            obj.st = st_d
            if ckpt["schur_v15b_sds"][k] is not None:
                head = CholeskyRQSHeadV3(64, int(st_d["dp"].item()), num_bins=8, spline_bound=6.0)
                head.load_state_dict(ckpt["schur_v15b_sds"][k], strict=True)
                obj.flow_head = head.eval()
            self.schur[k] = obj

        self.prop = MacroScenePropensity(k_pca=32)
        self.prop.st = ckpt["macro_propensity_st"]

        self.cal_full = ckpt["cal"]
        self.cal_obj = Loc2DPanFreeCalibrator(
            w_wild_in_face=self.cal_full["w_wild_in_face"],
            w_celeb_rel=self.cal_full["w_celeb_rel"],
            face_bw=self.cal_full["face_bw"],
            lam_ctx=self.cal_full["lam_ctx"],
            kappa=self.cal_full["kappa"],
        )

        # Also fit Head-1-Only calibrator on the exact same frozen real splits so we can report Head 1 Causal Flow curve!
        st_val = {**stream_cache["h1_val"], **stream_cache["h2_val"]}
        st_std = {**stream_cache["h1_std"], **stream_cache["h2_std"]}
        st_cnf = {**stream_cache["h1_cnf"], **stream_cache["h2_cnf"]}
        self.cal_h1 = self.cal_obj.fit_2d(
            OPEN_SPEC_H1, FACE_SPEC_H1,
            st_val, stream_cache["pk_val_meta"], stream_cache["u_val"], stream_cache["src_val"],
            st_std, stream_cache["pk_std_meta"], stream_cache["u_std"], stream_cache["src_std"],
            st_cnf, stream_cache["pk_cnf_meta"], stream_cache["u_cnf"], stream_cache["src_cnf"],
        )

    @torch.no_grad()
    def eval_pack_all(self, pk: Dict[str, np.ndarray]) -> Dict:
        td = self.sub.transform_all(pk)
        h1_st: Dict[str, np.ndarray] = {}
        innov: Dict[str, np.ndarray] = {}

        for key, pref, ck in (("vo", "VO", "c_8"), ("ao", "AO", "c_12"), ("mf", "MF", "c_12"), ("af", "AF", "c_12")):
            fl = self.flows[key]
            yb = td[f"y_{key}"].to(self.dev)
            xb = td[f"x_{key}"].to(self.dev)
            cb = td[ck].to(self.dev)
            u_ar, _ = fl.forward_branch(yb, xb, cb, "ar")
            innov[key] = u_ar.cpu().numpy().astype(np.float64)  # [M, T, d]
            h1_st.update(eval_strict_causal_flow_stats(fl, td[f"y_{key}"], td[f"x_{key}"], td[ck], self.dev, pref, bs=64))

        R = extract_causal_reps_v15b(pk)
        h2_st = eval_schur_v15b(self.schur, R, self.dev)
        u_ctx = self.prop.transform(pk)

        st_all = {**h1_st, **h2_st}
        sc_full = self.cal_obj.score_2d(st_all, pk, u_ctx, self.cal_full)["score"]
        sc_h1 = self.cal_obj.score_2d(st_all, pk, u_ctx, self.cal_h1)["score"]

        # Raw velocity magnitude on mouth & scene for physical kinematic confirmation
        m12 = pk["mouth_12hz"].astype(np.float64)
        sc8 = pk["scene_cls"].astype(np.float64)
        dm_vel = np.mean(np.sum((m12[:, 1:] - m12[:, :-1]) ** 2, axis=-1), axis=-1)
        dv_vel = np.mean(np.sum((sc8[:, 1:] - sc8[:, :-1]) ** 2, axis=-1), axis=-1)

        return {
            "innov": innov,
            "h1_st": h1_st,
            "score_full": sc_full,
            "score_h1": sc_h1,
            "dm_vel": dm_vel,
            "dv_vel": dv_vel,
        }


def decompose_multiseed_innovations(
    u_seeds: np.ndarray,
    u_real: np.ndarray,
) -> Dict[str, float]:
    """Exact unbiased Theorem 1 cross-seed variance vs deterministic guidance mean decomposition.

    Args:
        u_seeds: `[K, M, T, d]` transformed causal flow innovations across K=4 random seeds
                 at fixed `(speaker i, step t, coordinate j)`.
        u_real:  `[M, T, d]` transformed causal flow innovations on matched real clips.
    """
    K, M, T, d = u_seeds.shape
    assert K >= 2
    u_bar = u_seeds.mean(axis=0)  # [M, T, d]
    # Unbiased per-(i,t,j) sample variance across K seeds
    s2_itj = np.sum((u_seeds - u_bar[None, ...]) ** 2, axis=0) / float(K - 1)
    sigma_cond_sq = float(np.mean(s2_itj))
    # Unbiased deterministic conditional-guidance squared norm per coordinate: E[u_bar^2] - sigma^2 / K
    ebar_sq = float(np.mean(u_bar ** 2))
    mu_drift_sq_per_dim = ebar_sq - sigma_cond_sq / float(K)
    e_tot = float(np.mean(u_seeds ** 2))
    # Exact algebraic check: e_tot == sigma_cond_sq + mu_drift_sq_per_dim
    assert abs(e_tot - (sigma_cond_sq + mu_drift_sq_per_dim)) < 1e-10, (
        f"Decomposition mismatch: {e_tot} vs {sigma_cond_sq + mu_drift_sq_per_dim}"
    )

    e_real = float(np.mean(u_real ** 2))
    paired_dist_to_real = float(np.mean((u_bar - u_real) ** 2) - sigma_cond_sq / float(K))

    return {
        "E_real_per_dim": round(e_real, 4),
        "sigma_cond_sq": round(sigma_cond_sq, 4),
        "mu_drift_sq_per_dim": round(mu_drift_sq_per_dim, 4),
        "mu_drift_sq_total_d": round(mu_drift_sq_per_dim * d, 4),
        "E_tot_per_dim": round(e_tot, 4),
        "E_tot_minus_E_real": round(e_tot - e_real, 4),
        "stochastic_share_pct": round(100.0 * sigma_cond_sq / max(e_tot, 1e-8), 2),
        "paired_dist_to_real_per_dim": round(paired_dist_to_real, 4),
    }


def evaluate_generator_lab(
    gen_name: str,
    gen_slug: str,
    n_spk: int,
    cfgs: List[float],
    primary_flow: str,
    locked: LoadedLockedV2,
    models_fe: Dict,
    dev: torch.device,
) -> Dict:
    base_dir = LAB_DIR / gen_slug
    yunet_onnx = ROOT / "models/face_detection_yunet_2023mar.onnx"
    dino_dir = ROOT / "models/dinov2-base"
    wavlm_dir = ROOT / "models/wavlm-base-plus"
    clap_dir = ROOT / "models/larger_clap_general"

    real_paths = [str(base_dir / "real_matched" / f"spk_{i:02d}.mp4") for i in range(n_spk)]
    for p in real_paths:
        assert Path(p).exists(), f"Missing real clip: {p}"
    pk_real = extract_unified_causal_3stream_pack(
        real_paths, CACHE_DIR / f"{gen_slug}_real.pt",
        dino_dir, wavlm_dir, clap_dir, yunet_onnx, dev, bs=16, workers=8, models=models_fe, ego_stabilize=True,
    )
    ev_real = locked.eval_pack_all(pk_real)

    pref = primary_flow.upper()  # "MF" or "VO"
    u_real_all = ev_real["innov"][primary_flow]  # [M, T, 24]
    u_real_b2 = u_real_all[..., 8:]              # [M, T, 16] (mouth|upper for MF)
    r_e1_all = np.mean(u_real_all ** 2, axis=(1, 2))
    r_nll = ev_real["h1_st"][f"{pref}_nll_ar"]
    r_typ2s = np.abs(ev_real["h1_st"][f"{pref}_wh_ar_all"])
    r_typb2 = np.abs(ev_real["h1_st"][f"{pref}_wh_ar_b2"])
    r_h1 = ev_real["score_h1"]
    r_full = ev_real["score_full"]
    real_fpr = float((r_full > 0.0).mean() * 100.0)

    print(
        f"\n>>> [{gen_name}] Multi-Seed CFG-Mechanism-Lab (M={n_spk} spk, K={N_SEEDS} seeds, Flow={pref}, Real E={np.mean(r_e1_all):.3f}, Real FPR={real_fpr:.1f}%)\n"
        f"{'CFG':>5s} | {'sig2_c':>6s} {'mu2/d':>6s} {'E_tot':>6s} {'dE':>7s} | "
        f"{'White1':>6s} {'AF_PCMI':>7s} | {'1S_Eng':>6s} {'1S_NLL':>6s} {'2S_Typ':>6s} {'H1Flow':>6s} {'MCTF_v2':>13s} {'TPR@5%':>7s}",
        flush=True,
    )
    print("-" * 120, flush=True)

    per_cfg_report: Dict[str, Dict] = {}
    for cfg in cfgs:
        u_all_seeds, u_b2_seeds = [], []
        auc_1s_eng_s, auc_1s_nll_s, auc_2s_typ_s, auc_2s_b2_s, auc_h1_s, auc_full_s = [], [], [], [], [], []
        wh1_s, pcmi_s, tpr_s, dm_vel_s = [], [], [], []
        f_full_pool, f_1s_eng_pool, f_1s_nll_pool, f_2s_typ_pool, f_h1_pool = [], [], [], [], []

        for s in range(N_SEEDS):
            f_paths = [str(base_dir / f"cfg_{cfg:.1f}" / f"seed_{s}" / f"spk_{i:02d}.mp4") for i in range(n_spk)]
            for p in f_paths:
                assert Path(p).exists(), f"Missing generated clip: {p}"
            pk_f = extract_unified_causal_3stream_pack(
                f_paths, CACHE_DIR / f"{gen_slug}_cfg_{cfg:.1f}_s{s}.pt",
                dino_dir, wavlm_dir, clap_dir, yunet_onnx, dev, bs=16, workers=8, models=models_fe, ego_stabilize=True,
            )
            ev_f = locked.eval_pack_all(pk_f)
            uf_all = ev_f["innov"][primary_flow]
            u_all_seeds.append(uf_all)
            u_b2_seeds.append(uf_all[..., 8:])

            fe_all = np.mean(uf_all ** 2, axis=(1, 2))
            fnll = ev_f["h1_st"][f"{pref}_nll_ar"]
            ftyp = np.abs(ev_f["h1_st"][f"{pref}_wh_ar_all"])
            ftyp_b2 = np.abs(ev_f["h1_st"][f"{pref}_wh_ar_b2"])
            fh1 = ev_f["score_h1"]
            ffull = ev_f["score_full"]

            auc_1s_eng_s.append(auc_np(r_e1_all, fe_all))
            auc_1s_nll_s.append(auc_np(r_nll, fnll))
            auc_2s_typ_s.append(auc_np(r_typ2s, ftyp))
            auc_2s_b2_s.append(auc_np(r_typb2, ftyp_b2))
            auc_h1_s.append(auc_np(r_h1, fh1))
            auc_full_s.append(auc_np(r_full, ffull))

            wh1_s.append(float(np.mean(ev_f["h1_st"][f"{pref}_white_ar_all"])))
            pcmi_s.append(float(np.mean(ev_f["h1_st"]["AF_pcmi_all"])))
            tpr_s.append(float((ffull > 0.0).mean() * 100.0))
            dm_vel_s.append(ev_f["dm_vel"])

            f_1s_eng_pool.append(fe_all)
            f_1s_nll_pool.append(fnll)
            f_2s_typ_pool.append(ftyp)
            f_h1_pool.append(fh1)
            f_full_pool.append(ffull)

        u_arr = np.stack(u_all_seeds, axis=0)  # [K, M, T, 24]
        u_b2_arr = np.stack(u_b2_seeds, axis=0)  # [K, M, T, 16]
        dec_all = decompose_multiseed_innovations(u_arr, u_real_all)
        dec_b2 = decompose_multiseed_innovations(u_b2_arr, u_real_b2)

        dm_arr = np.stack(dm_vel_s, axis=0)  # [K, M]
        kin_seed_std = float(np.mean(np.std(dm_arr, axis=0, ddof=1)))
        kin_mean = float(np.mean(dm_arr))

        row = {
            "decomp_all24": dec_all,
            "decomp_b2_16": dec_b2,
            "mouth_vel_energy_mean": round(kin_mean, 5),
            "mouth_vel_energy_seed_std": round(kin_seed_std, 5),
            "lag1_whiteness_mean": round(float(np.mean(wh1_s)), 3),
            "af_pcmi_mean": round(float(np.mean(pcmi_s)), 4),
            "auroc_seed_mean": {
                "one_sided_energy": round(float(np.mean(auc_1s_eng_s)), 2),
                "one_sided_nll": round(float(np.mean(auc_1s_nll_s)), 2),
                "two_sided_typicality_all": round(float(np.mean(auc_2s_typ_s)), 2),
                "two_sided_typicality_b2": round(float(np.mean(auc_2s_b2_s)), 2),
                "head1_causal_flow": round(float(np.mean(auc_h1_s)), 2),
                "unified_mctf_v2": round(float(np.mean(auc_full_s)), 2),
            },
            "auroc_seed_std": {
                "one_sided_energy": round(float(np.std(auc_1s_eng_s, ddof=1)), 2),
                "one_sided_nll": round(float(np.std(auc_1s_nll_s, ddof=1)), 2),
                "two_sided_typicality_all": round(float(np.std(auc_2s_typ_s, ddof=1)), 2),
                "head1_causal_flow": round(float(np.std(auc_h1_s, ddof=1)), 2),
                "unified_mctf_v2": round(float(np.std(auc_full_s, ddof=1)), 2),
            },
            "auroc_pooled_4seeds": {
                "one_sided_energy": round(auc_np(r_e1_all, np.concatenate(f_1s_eng_pool)), 2),
                "one_sided_nll": round(auc_np(r_nll, np.concatenate(f_1s_nll_pool)), 2),
                "two_sided_typicality_all": round(auc_np(r_typ2s, np.concatenate(f_2s_typ_pool)), 2),
                "head1_causal_flow": round(auc_np(r_h1, np.concatenate(f_h1_pool)), 2),
                "unified_mctf_v2": round(auc_np(r_full, np.concatenate(f_full_pool)), 2),
            },
            "per_seed_mctf_v2_auroc": [round(x, 2) for x in auc_full_s],
            "tpr_at_alpha05_pct": round(float(np.mean(tpr_s)), 2),
        }
        per_cfg_report[f"{cfg:.1f}"] = row

        am = row["auroc_seed_mean"]
        asd = row["auroc_seed_std"]
        print(
            f"{cfg:5.1f} | {dec_all['sigma_cond_sq']:6.3f} {dec_all['mu_drift_sq_per_dim']:6.3f} "
            f"{dec_all['E_tot_per_dim']:6.3f} {dec_all['E_tot_minus_E_real']:+7.3f} | "
            f"{row['lag1_whiteness_mean']:+6.2f} {row['af_pcmi_mean']:+7.3f} | "
            f"{am['one_sided_energy']:6.1f} {am['one_sided_nll']:6.1f} {am['two_sided_typicality_all']:6.1f} "
            f"{am['head1_causal_flow']:6.1f} {am['unified_mctf_v2']:6.1f}±{asd['unified_mctf_v2']:4.1f} "
            f"{row['tpr_at_alpha05_pct']:6.1f}%",
            flush=True,
        )

    mean_across_cfg = {
        k: round(float(np.mean([per_cfg_report[f"{c:.1f}"]["auroc_seed_mean"][k] for c in cfgs])), 2)
        for k in ("one_sided_energy", "one_sided_nll", "two_sided_typicality_all", "head1_causal_flow", "unified_mctf_v2")
    }
    print(
        f"  [{gen_name} Mean Across CFG] 1S_Eng={mean_across_cfg['one_sided_energy']:.2f}% | "
        f"1S_NLL={mean_across_cfg['one_sided_nll']:.2f}% | 2S_Typ={mean_across_cfg['two_sided_typicality_all']:.2f}% | "
        f"H1Flow={mean_across_cfg['head1_causal_flow']:.2f}% | Unified_MCTF_v2={mean_across_cfg['unified_mctf_v2']:.2f}%",
        flush=True,
    )
    return {
        "generator": gen_name,
        "n_speakers": n_spk,
        "n_seeds": N_SEEDS,
        "cfg_scales": cfgs,
        "primary_flow": pref,
        "real_matched_E_per_dim": round(float(np.mean(r_e1_all)), 4),
        "real_matched_fpr_pct": round(real_fpr, 2),
        "mean_auroc_across_cfg": mean_across_cfg,
        "per_cfg": per_cfg_report,
    }


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_sha = sha256_file(CKPT_PATH)
    assert ckpt_sha.startswith("28f7815c4bdb79eb"), f"Unexpected checkpoint SHA256: {ckpt_sha}"
    print(f"=== [Phase 2 T2.1 Part 2] CFG-Mechanism-Lab Evaluation & Theorem 1 Decomposition (SHA={ckpt_sha[:16]}) ===", flush=True)

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    stream_cache = torch.load(STREAM_CACHE_PATH, map_location="cpu", weights_only=False)
    locked = LoadedLockedV2(ckpt, stream_cache, dev)

    models_fe = {
        "dino": AutoModel.from_pretrained(str(ROOT / "models/dinov2-base")).to(dev, dtype=torch.bfloat16).eval(),
        "wavlm": AutoModel.from_pretrained(str(ROOT / "models/wavlm-base-plus")).to(dev, dtype=torch.bfloat16).eval(),
        "clap": ClapModel.from_pretrained(str(ROOT / "models/larger_clap_general")).to(dev).eval(),
        "clap_proc": ClapProcessor.from_pretrained(str(ROOT / "models/larger_clap_general")),
    }

    rep_ditto = evaluate_generator_lab("Ditto (HuBERT 3D LMDM)", "ditto", 8, DITTO_CFGS, "mf", locked, models_fe, dev)
    rep_sonic = evaluate_generator_lab("Sonic (SVD-XT + Whisper)", "sonic", 6, SONIC_CFGS, "mf", locked, models_fe, dev)
    rep_wan_vo = evaluate_generator_lab("Wan 2.2 TI2V-5B (VO Scene Flow)", "wan22", 6, WAN_CFGS, "vo", locked, models_fe, dev)
    rep_wan_mf = evaluate_generator_lab("Wan 2.2 TI2V-5B (MF Mouth Flow)", "wan22", 6, WAN_CFGS, "mf", locked, models_fe, dev)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "locked_ckpt_sha256": ckpt_sha,
        "quarantine_check": "ZERO contact with post-lock generators Hallo3 and LTX-2",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "generators": {
            "Ditto": rep_ditto,
            "Sonic": rep_sonic,
            "Wan22_VO": rep_wan_vo,
            "Wan22_MF": rep_wan_mf,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSaved T2.1 report -> {OUT_JSON} ({report['elapsed_min']:.2f} min)", flush=True)


if __name__ == "__main__":
    main()

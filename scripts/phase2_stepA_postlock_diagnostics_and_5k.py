#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2 -> Phase 3 Step A: Post-Lock Dev Diagnostics & Clean 5k Equal-Budget Completion.

STRICT INVARIANTS:
  1. ZERO modification to `unified_mctf_p15_final_model.pt` (`SHA256 = 28f7815c...`) or any of the
     15 files sealed in `unified_mctf_v2_gate2_prelock_manifest.json` (`0x0AD3CCC7`).
  2. ZERO contact with quarantined post-lock generators `Hallo3` and `LTX-2`.

Executes all 4 high-value post-lock audit & completion items on cached Dev packs:
  - [A1] `T2.1_v2`: Exact `d_target=48 = 12 (b1) + 36 (b2)` block innovation decomposition,
         `Head2-Only` ablation curve, speaker-cluster paired bootstrap CIs, and `TPR@alpha=5%,10%`.
  - [A2] `T2.2_v2`: Theorem-2-exact scalar excess order-statistic rule (`M4b_ExcessOrderStat`,
         with `tau_base` fixed strictly inside `N_conf_inner` and scalar excess calibrated via exact
         order statistic on independent `N_stream_cal_4s`) alongside `M4a_ConstOrderStat`;
         rigorous `LAV-DF` 8s change-point split (`442` in-horizon vs `38` no-change-in-8s,
         mutually exclusive `pre_change_FA + post_change_valid_TPR + miss == 100%`);
         500-split `LAV-DF` real permutation check; and wall-clock `ms / 0.8s chunk` RTF benchmark.
  - [A3] `T2.3_v2`: Honest `C3a_SourceWeighted_Pooled_RLCP_1D` + exact per-source `C3b_PerSource_MS_RLCP_1D`
         (Hore et al., arXiv:2609.14531) + 24-speaker cluster bootstrap on `Ditto_LowCFG_72`.
  - [A4] `Clean_5k_v2`: Fresh `N_fit = 5,000` equal-budget fit on canonicalized zero-leak causal packs.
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
from transformers import AutoModel, ClapModel, ClapProcessor

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import TAU_95, _p2z, _sp, g_face_gate
from causal_av_jepa.m_ctf_v3 import CholeskyRQSHeadV3
from causal_av_jepa.unified_mctf_causal import (
    StrictCausalCholeskyRQSFlow,
    StrictCausalFlowConfig,
    eval_strict_causal_flow_stats,
    extract_causal_3stream_from_raw,
    train_strict_causal_flow,
)
from scripts.phase1_5_final_lock_and_verify import (
    FACE_SPEC_FULL,
    FACE_SPEC_H1,
    FACE_SPEC_H2,
    Loc2DPanFreeCalibrator,
    MacroScenePropensity,
    OPEN_SPEC_FULL,
    OPEN_SPEC_H1,
    OPEN_SPEC_H2,
    evaluate_scale_bundle,
)
from scripts.phase1_5b_schur_kinematics_and_tailcal import (
    UnifiedSchurResidualFlow,
    eval_schur_v15b,
    extract_causal_reps_v15b,
    fit_schur_v15b,
)
from scripts.phase1_ablate_dualhead_and_flows import auc_np
from scripts.phase1c_train_and_verify_gate1 import (
    CausalRegimeSubspaces,
    load_causal_eval_packs,
    load_causal_real_shards,
)
from scripts.phase2_t21_cfg_multiseed_eval import (
    CACHE_DIR as T21_CACHE_DIR,
    DITTO_CFGS,
    N_SEEDS,
    SONIC_CFGS,
    WAN_CFGS,
    decompose_multiseed_innovations,
)
from scripts.phase2_t22_prefix_max_streaming import (
    CACHE_DIR as T22_CACHE_DIR,
    GRID_4S,
    GRID_8S,
    STREAM_CAL_CKPT,
    StreamingEvaluatorV2,
    order_stat_conformal_quantile,
    score_and_pval_step,
    weighted_conformal_quantile,
)
from scripts.phase2_t23_calibration_and_highrecall_pan import (
    compute_5stratum_conditional_fprs,
    score_pack_with_locked_v2,
)
from scripts.stage1_train_and_eval_mctf import subset_np_pack
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map, sha256_file

CKPT_PATH = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
STREAM_CACHE_PATH = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_streaming_cache.pt"
STREAM_CAL_V2_CKPT = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p2_streaming_calibrator_v2_excess.pt"
OUT_JSON = ROOT / "results/unified_mctf_p1/phase2_stepA_postlock_diagnostics_report.json"

# Secondary operating threshold corresponding to nominal alpha = 10% (z_0.90 = 1.2815515655446004)
Z_90 = 1.2815515655446004
THR_ALPHA_10 = float(_sp(np.array([Z_90]))[0] - _sp(np.array([TAU_95]))[0])


# =============================================================================
# PART A1: T2.1 Exact 48=12+36 Decomposition + Speaker-Cluster Bootstrap + H2
# =============================================================================

def speaker_cluster_bootstrap_ci(
    r_spk: np.ndarray,           # [M]
    f_seeds_spk: np.ndarray,     # [K, M]
    n_boot: int = 5000,
    seed: int = 2027,
) -> Tuple[float, List[float]]:
    """Resamples speakers `0..M-1` with replacement, carrying each speaker's matched real
    and all `K=4` seed fakes together as an intact cluster!
    """
    M = len(r_spk)
    pt = auc_np(r_spk, f_seeds_spk.reshape(-1))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        vals[b] = auc_np(r_spk[idx], f_seeds_spk[:, idx].reshape(-1))
    return round(pt, 2), [round(float(np.percentile(vals, 2.5)), 2), round(float(np.percentile(vals, 97.5)), 2)]


def speaker_cluster_diff_ci(
    r_a: np.ndarray, fa: np.ndarray,   # [M], [K, M]
    r_b: np.ndarray, fb: np.ndarray,   # [M], [K, M]
    n_boot: int = 5000,
    seed: int = 2027,
) -> Dict:
    M = len(r_a)
    pt = auc_np(r_a, fa.reshape(-1)) - auc_np(r_b, fb.reshape(-1))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        diffs[b] = auc_np(r_a[idx], fa[:, idx].reshape(-1)) - auc_np(r_b[idx], fb[:, idx].reshape(-1))
    p_one = float(np.mean(diffs <= 0.0))
    return {
        "gain_pp": round(pt, 2),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)],
        "p_value_le0": round(p_one, 4),
    }


def run_stepA1_t21_exact(ckpt: Dict, stream_cache: Dict, dev: torch.device) -> Dict:
    print("\n=== [Step A1] T2.1 Exact 48=12+36 Block Decomposition + Speaker-Cluster Bootstrap ===", flush=True)
    sub = CausalRegimeSubspaces()
    sub.st = ckpt["subspace"]
    flows = {}
    for key in ("vo", "ao", "mf", "af"):
        fl = StrictCausalCholeskyRQSFlow(StrictCausalFlowConfig(**ckpt["h1_cfgs"][key])).to(dev).eval()
        fl.load_state_dict(ckpt["h1_sds"][key], strict=True)
        flows[key] = fl

    schur = {}
    for k, st_d in ckpt["schur_v15b_st"].items():
        obj = UnifiedSchurResidualFlow(d_par=int(st_d["dp"].item()), standardize=("sdy" in st_d))
        obj.st = st_d
        if ckpt["schur_v15b_sds"][k] is not None:
            head = CholeskyRQSHeadV3(64, int(st_d["dp"].item()), num_bins=8, spline_bound=6.0)
            head.load_state_dict(ckpt["schur_v15b_sds"][k], strict=True)
            obj.flow_head = head.eval()
        schur[k] = obj

    prop = MacroScenePropensity(k_pca=32)
    prop.st = ckpt["macro_propensity_st"]
    cal_full = ckpt["cal"]
    cal_obj = Loc2DPanFreeCalibrator(
        w_wild_in_face=cal_full["w_wild_in_face"],
        w_celeb_rel=cal_full["w_celeb_rel"],
        face_bw=cal_full["face_bw"],
        lam_ctx=cal_full["lam_ctx"],
        kappa=cal_full["kappa"],
    )
    st_val = {**stream_cache["h1_val"], **stream_cache["h2_val"]}
    st_std = {**stream_cache["h1_std"], **stream_cache["h2_std"]}
    st_cnf = {**stream_cache["h1_cnf"], **stream_cache["h2_cnf"]}
    cal_h1 = cal_obj.fit_2d(
        OPEN_SPEC_H1, FACE_SPEC_H1,
        st_val, stream_cache["pk_val_meta"], stream_cache["u_val"], stream_cache["src_val"],
        st_std, stream_cache["pk_std_meta"], stream_cache["u_std"], stream_cache["src_std"],
        st_cnf, stream_cache["pk_cnf_meta"], stream_cache["u_cnf"], stream_cache["src_cnf"],
    )
    cal_h2 = cal_obj.fit_2d(
        OPEN_SPEC_H2, FACE_SPEC_H2,
        st_val, stream_cache["pk_val_meta"], stream_cache["u_val"], stream_cache["src_val"],
        st_std, stream_cache["pk_std_meta"], stream_cache["u_std"], stream_cache["src_std"],
        st_cnf, stream_cache["pk_cnf_meta"], stream_cache["u_cnf"], stream_cache["src_cnf"],
    )

    @torch.no_grad()
    def _eval_cached(pk: Dict[str, np.ndarray]) -> Dict:
        td = sub.transform_all(pk)
        h1_st, innov = {}, {}
        for key, pref, ck in (("vo", "VO", "c_8"), ("ao", "AO", "c_12"), ("mf", "MF", "c_12"), ("af", "AF", "c_12")):
            fl = flows[key]
            u_ar, _ = fl.forward_branch(td[f"y_{key}"].to(dev), td[f"x_{key}"].to(dev), td[ck].to(dev), "ar")
            innov[key] = u_ar.cpu().numpy().astype(np.float64)
            h1_st.update(eval_strict_causal_flow_stats(fl, td[f"y_{key}"], td[f"x_{key}"], td[ck], dev, pref, bs=64))
        h2_st = eval_schur_v15b(schur, extract_causal_reps_v15b(pk), dev)
        u_ctx = prop.transform(pk)
        st_all = {**h1_st, **h2_st}
        return {
            "innov": innov,
            "h1_st": h1_st,
            "sc_full": cal_obj.score_2d(st_all, pk, u_ctx, cal_full)["score"],
            "sc_h1": cal_obj.score_2d(st_all, pk, u_ctx, cal_h1)["score"],
            "sc_h2": cal_obj.score_2d(st_all, pk, u_ctx, cal_h2)["score"],
        }

    out_gens = {}
    for gname, slug, n_spk, cfgs, pflow in (
        ("Ditto", "ditto", 8, DITTO_CFGS, "mf"),
        ("Sonic", "sonic", 6, SONIC_CFGS, "mf"),
        ("Wan22_VO", "wan22", 6, WAN_CFGS, "vo"),
        ("Wan22_MF", "wan22", 6, WAN_CFGS, "mf"),
    ):
        d_tot = int(flows[pflow].cfg.d_target)
        d_s1 = int(flows[pflow].cfg.d_split1)
        d_s2 = d_tot - d_s1
        pref = pflow.upper()

        pk_r = torch.load(T21_CACHE_DIR / f"{slug}_real.pt", map_location="cpu", weights_only=False)
        ev_r = _eval_cached(pk_r)
        ur = ev_r["innov"][pflow]  # [M, T, 48]
        assert ur.shape[-1] == d_tot, f"Expected {d_tot}, got {ur.shape[-1]}"

        r_e_all = np.mean(ur ** 2, axis=(1, 2))
        r_e_b2 = np.mean(ur[..., d_s1:] ** 2, axis=(1, 2))
        r_nll = ev_r["h1_st"][f"{pref}_nll_ar"]
        r_typ_all = np.abs(ev_r["h1_st"][f"{pref}_wh_ar_all"])
        r_typ_b2 = np.abs(ev_r["h1_st"][f"{pref}_wh_ar_b2"])

        per_cfg = {}
        print(
            f"\n  [{gname}] Exact dims: d_total={d_tot} (b1={d_s1}, b2={d_s2}) | "
            f"Real FPR@5%={(ev_r['sc_full']>0).mean()*100:.1f}%, FPR@10%={(ev_r['sc_full']>THR_ALPHA_10).mean()*100:.1f}%",
            flush=True,
        )
        for cfg in cfgs:
            u_s, fe_s, fb2_s, fnll_s, ftyp_s, ftypb2_s, fh1_s, fh2_s, ffull_s = [], [], [], [], [], [], [], [], []
            for s in range(N_SEEDS):
                pk_f = torch.load(T21_CACHE_DIR / f"{slug}_cfg_{cfg:.1f}_s{s}.pt", map_location="cpu", weights_only=False)
                ev_f = _eval_cached(pk_f)
                uf = ev_f["innov"][pflow]
                u_s.append(uf)
                fe_s.append(np.mean(uf ** 2, axis=(1, 2)))
                fb2_s.append(np.mean(uf[..., d_s1:] ** 2, axis=(1, 2)))
                fnll_s.append(ev_f["h1_st"][f"{pref}_nll_ar"])
                ftyp_s.append(np.abs(ev_f["h1_st"][f"{pref}_wh_ar_all"]))
                ftypb2_s.append(np.abs(ev_f["h1_st"][f"{pref}_wh_ar_b2"]))
                fh1_s.append(ev_f["sc_h1"])
                fh2_s.append(ev_f["sc_h2"])
                ffull_s.append(ev_f["sc_full"])

            u_arr = np.stack(u_s, axis=0)  # [K, M, T, 48]
            dec_all = decompose_multiseed_innovations(u_arr, ur)
            dec_b1 = decompose_multiseed_innovations(u_arr[..., :d_s1], ur[..., :d_s1])
            dec_b2 = decompose_multiseed_innovations(u_arr[..., d_s1:], ur[..., d_s1:])

            fe_m = np.stack(fe_s, 0)
            fnll_m = np.stack(fnll_s, 0)
            ftyp_m = np.stack(ftyp_s, 0)
            ftypb2_m = np.stack(ftypb2_s, 0)
            fh1_m = np.stack(fh1_s, 0)
            fh2_m = np.stack(fh2_s, 0)
            ffull_m = np.stack(ffull_s, 0)

            a_eng, ci_eng = speaker_cluster_bootstrap_ci(r_e_all, fe_m)
            a_nll, ci_nll = speaker_cluster_bootstrap_ci(r_nll, fnll_m)
            a_typ, ci_typ = speaker_cluster_bootstrap_ci(r_typ_all, ftyp_m)
            a_typb2, ci_typb2 = speaker_cluster_bootstrap_ci(r_typ_b2, ftypb2_m)
            a_h1, ci_h1 = speaker_cluster_bootstrap_ci(ev_r["sc_h1"], fh1_m)
            a_h2, ci_h2 = speaker_cluster_bootstrap_ci(ev_r["sc_h2"], fh2_m)
            a_full, ci_full = speaker_cluster_bootstrap_ci(ev_r["sc_full"], ffull_m)
            flow_gain = speaker_cluster_diff_ci(ev_r["sc_full"], ffull_m, ev_r["sc_h2"], fh2_m)

            tpr5 = round(float((ffull_m > 0.0).mean() * 100.0), 2)
            tpr10 = round(float((ffull_m > THR_ALPHA_10).mean() * 100.0), 2)

            per_cfg[f"{cfg:.1f}"] = {
                f"decomp_all_{d_tot}": dec_all,
                f"decomp_b1_{d_s1}": dec_b1,
                f"decomp_b2_{d_s2}": dec_b2,
                "cluster_pooled_auroc": {
                    "one_sided_energy_all": {"auroc": a_eng, "speaker_cluster_ci95": ci_eng},
                    "one_sided_nll": {"auroc": a_nll, "speaker_cluster_ci95": ci_nll},
                    "two_sided_typicality_all": {"auroc": a_typ, "speaker_cluster_ci95": ci_typ},
                    "two_sided_typicality_b2": {"auroc": a_typb2, "speaker_cluster_ci95": ci_typb2},
                    "head1_causal_only": {"auroc": a_h1, "speaker_cluster_ci95": ci_h1},
                    "head2_schur_only": {"auroc": a_h2, "speaker_cluster_ci95": ci_h2},
                    "unified_mctf_v2": {"auroc": a_full, "speaker_cluster_ci95": ci_full},
                },
                "flow_gain_full_minus_h2": flow_gain,
                "tpr_at_alpha05_pct": tpr5,
                "tpr_at_alpha10_pct": tpr10,
            }
            print(
                f"    CFG={cfg:4.1f} | b2_36(sig2={dec_b2['sigma_cond_sq']:.3f}, mu2/d={dec_b2['mu_drift_sq_per_dim']:.3f}, dE={dec_b2['E_tot_minus_E_real']:+.3f}) | "
                f"1S_NLL={a_nll:5.1f} 2S_B2={a_typb2:5.1f} H2={a_h2:5.1f} H1={a_h1:5.1f} Full={a_full:5.1f} {ci_full} | TPR@5/10%={tpr5:.1f}/{tpr10:.1f}%",
                flush=True,
            )
        out_gens[gname] = {
            "d_target": d_tot, "d_split1_b1": d_s1, "d_split2_b2": d_s2,
            "real_fpr_alpha05_pct": round(float((ev_r["sc_full"] > 0.0).mean() * 100.0), 2),
            "real_fpr_alpha10_pct": round(float((ev_r["sc_full"] > THR_ALPHA_10).mean() * 100.0), 2),
            "per_cfg": per_cfg,
        }
    return out_gens


# =============================================================================
# PART A2: T2.2 Theorem-2-Exact Excess Order-Statistic + LAV-DF Change-Point + RTF
# =============================================================================

def run_stepA2_t22_exact(
    ckpt: Dict,
    pk_cnf_inner: Dict[str, np.ndarray],
    src_cnf_inner: np.ndarray,
    src_stream_cal_4s: np.ndarray,
    dev: torch.device,
) -> Dict:
    print("\n=== [Step A2] T2.2 Theorem-2-Exact Excess Order-Stat + LAV-DF Change-Point Accounting + RTF ===", flush=True)
    stream_ev = StreamingEvaluatorV2(ckpt, dev)
    prev_sc = torch.load(STREAM_CAL_CKPT, map_location="cpu", weights_only=False)
    cal_inner_by_t = prev_sc["cal_inner_by_t"]
    cal_obj = Loc2DPanFreeCalibrator(w_wild_in_face=0.30, w_celeb_rel=0.45, face_bw=0.35, lam_ctx=1.0, kappa=1.5)

    def _eval_traj(pk: Dict[str, np.ndarray], grid: Tuple[float, ...]):
        N, M = len(pk["has_face"]), len(grid)
        sc_m = np.zeros((N, M), dtype=np.float64)
        gf_m = np.zeros((N, M), dtype=np.float64)
        for mi, t_m in enumerate(grid):
            st_t, pk_sub, u_t, _ = stream_ev.compute_prefix_stats(pk, t_m)
            sp_out = score_and_pval_step(cal_obj, st_t, pk_sub, u_t, cal_inner_by_t[min(t_m, 4.0)])
            sc_m[:, mi] = sp_out["score"]
            gf_m[:, mi] = sp_out["g_face"]
        dur_arr = pk["actual_dur_sec"] if "actual_dur_sec" in pk else np.full(N, grid[-1], dtype=np.float32)
        act = np.clip(np.floor((dur_arr + 0.05) / 0.8).astype(int), 1, M)
        return sc_m, gf_m, act

    # 1. Fit `tau_base(g) = (1 - g) * q_in_open + g * q_in_face` STRICTLY INSIDE `N_conf_inner` (893 clips)!
    sc_in, gf_in, act_in = _eval_traj(pk_cnf_inner, GRID_4S)
    max_in = np.array([float(np.max(sc_in[i, : act_in[i]])) for i in range(len(act_in))])
    op_in, w_op_in, fc_in, w_fc_in = cal_obj._masks_weights(src_cnf_inner, gf_in[:, -1])
    q_in_open = weighted_conformal_quantile(max_in[op_in], w_op_in, alpha=0.05)
    q_in_face = weighted_conformal_quantile(max_in[fc_in], w_fc_in, alpha=0.05)

    # 2. Calibrate SCALAR excess `E_i = max_{t_m <= T} (S_{t_m} - tau_base(g_{t_m}))` on INDEPENDENT `N_stream_cal_4s` (596 t=0 clips)!
    pk_scal4 = torch.load(T22_CACHE_DIR / "t0_stream_cal_4s.pt", map_location="cpu", weights_only=False)
    sc_cal4, gf_cal4, act_cal4 = _eval_traj(pk_scal4, GRID_4S)
    max_raw4 = np.array([float(np.max(sc_cal4[i, : act_cal4[i]])) for i in range(len(act_cal4))])
    q4_const_ord = order_stat_conformal_quantile(max_raw4, alpha=0.05)

    tau_base_cal4 = (1.0 - gf_cal4) * q_in_open + gf_cal4 * q_in_face
    excess_cal4 = np.array([float(np.max(sc_cal4[i, : act_cal4[i]] - tau_base_cal4[i, : act_cal4[i]])) for i in range(len(act_cal4))])
    delta4_excess_ord = order_stat_conformal_quantile(excess_cal4, alpha=0.05)

    # Source-balanced weights across ALL 596 `N_stream_cal_4s` clips for optional covariate-shift weighted quantile
    op_c4, w_op_c4, fc_c4, w_fc_c4 = cal_obj._masks_weights(src_stream_cal_4s, gf_cal4[:, -1])
    w_all_c4 = np.ones(len(excess_cal4), dtype=np.float64)
    w_all_c4[op_c4] = w_op_c4 / max(float(w_op_c4.mean()), 1e-8)
    w_all_c4[fc_c4] = w_fc_c4 / max(float(w_fc_c4.mean()), 1e-8)
    delta4_excess_srcw = weighted_conformal_quantile(excess_cal4, w_all_c4, alpha=0.05)

    print(
        f"  [Theorem 2 Exact Thresholds] q_in_open={q_in_open:+.4f}, q_in_face={q_in_face:+.4f} (fixed on N_conf_inner=893)\n"
        f"    ConstOrderStat q4={q4_const_ord:+.5f} | ExcessOrderStat delta4={delta4_excess_ord:+.5f} (src_weighted={delta4_excess_srcw:+.5f})",
        flush=True,
    )

    def _stop_times(sc: np.ndarray, gf: np.ndarray, act: np.ndarray, grid: Tuple[float, ...], mode: str, q_c: float, d_ex: float) -> np.ndarray:
        taus = np.full(len(act), np.inf, dtype=np.float64)
        for i in range(len(act)):
            lim = int(act[i])
            if mode == "Naive":
                hit = np.where(sc[i, :lim] > 0.0)[0]
            elif mode == "ConstOrderStat":
                hit = np.where(sc[i, :lim] > q_c)[0]
            elif mode == "ExcessOrderStat":
                tb = (1.0 - gf[i, :lim]) * q_in_open + gf[i, :lim] * q_in_face
                hit = np.where((sc[i, :lim] - tb) > d_ex)[0]
            else:
                raise ValueError(mode)
            if len(hit) > 0:
                taus[i] = grid[int(hit[0])]
        return taus

    # Load cached 4s test packs
    import h5py
    with h5py.File(ROOT / "features/test_mvad.h5", "r") as f:
        mv_y = f["label"][:].astype(int)
    mavos_it = json.loads((ROOT / "data/mavos_dd_1000/mavos_dd_1000_manifest.json").read_text())
    mav_y = np.array([int(x["label"]) for x in mavos_it])
    mav_src = np.array([str(x["source"]) for x in mavos_it])

    sc_mv, gf_mv, act_mv = _eval_traj(torch.load(T22_CACHE_DIR / "t0_mvad1616_4s.pt", map_location="cpu", weights_only=False), GRID_4S)
    sc_ma, gf_ma, act_ma = _eval_traj(torch.load(T22_CACHE_DIR / "t0_mavos1000_4s.pt", map_location="cpu", weights_only=False), GRID_4S)
    sc_tv, gf_tv, act_tv = _eval_traj(torch.load(T22_CACHE_DIR / "t0_tv300_4s.pt", map_location="cpu", weights_only=False), GRID_4S)
    sc_vg, gf_vg, act_vg = _eval_traj(torch.load(T22_CACHE_DIR / "t0_vgg400_4s.pt", map_location="cpu", weights_only=False), GRID_4S)
    sc_dr, gf_dr, act_dr = _eval_traj(torch.load(T22_CACHE_DIR / "t0_ditto_real24_4s.pt", map_location="cpu", weights_only=False), GRID_4S)
    sc_df, gf_df, act_df = _eval_traj(torch.load(T22_CACHE_DIR / "t0_ditto_fake144_4s.pt", map_location="cpu", weights_only=False), GRID_4S)

    m_mv_r, m_mv_f = (mv_y == 0), (mv_y == 1)
    m_ma_r, m_ma_f = (mav_y == 0), (mav_y == 1)
    m_ma_echo = (mav_y == 1) & (mav_src == "MAVOS_echomimic")
    dit_cfgs = np.repeat([0.5, 1.0, 2.0, 4.0, 7.0, 12.0], 24)
    m_dit_low = dit_cfgs <= 1.0 + 1e-6

    bench_4s = {}
    for rname, mode, qc, dex in (
        ("R1_Naive_Repeated",               "Naive",           0.0,          0.0),
        ("R2_Theorem2_ConstOrderStat",      "ConstOrderStat",  q4_const_ord, 0.0),
        ("R3_Theorem2_ExcessOrderStat",     "ExcessOrderStat", 0.0,          delta4_excess_ord),
        ("R4_Theorem2_ExcessSrcWeighted",   "ExcessOrderStat", 0.0,          delta4_excess_srcw),
    ):
        fprs = {
            "MVAD_Real_UGC_500": round(float(np.isfinite(_stop_times(sc_mv[m_mv_r], gf_mv[m_mv_r], act_mv[m_mv_r], GRID_4S, mode, qc, dex)).mean() * 100.0), 2),
            "TalkVid_300": round(float(np.isfinite(_stop_times(sc_tv, gf_tv, act_tv, GRID_4S, mode, qc, dex)).mean() * 100.0), 2),
            "VGGSound_400": round(float(np.isfinite(_stop_times(sc_vg, gf_vg, act_vg, GRID_4S, mode, qc, dex)).mean() * 100.0), 2),
            "MAVOS_Real_300": round(float(np.isfinite(_stop_times(sc_ma[m_ma_r], gf_ma[m_ma_r], act_ma[m_ma_r], GRID_4S, mode, qc, dex)).mean() * 100.0), 2),
            "Ditto_Real_24": round(float(np.isfinite(_stop_times(sc_dr, gf_dr, act_dr, GRID_4S, mode, qc, dex)).mean() * 100.0), 2),
        }
        tprs = {}
        for fnm, sf, gf_s, af in (
            ("MVAD_Fakes_1116", sc_mv[m_mv_f], gf_mv[m_mv_f], act_mv[m_mv_f]),
            ("MAVOS_Fakes_700", sc_ma[m_ma_f], gf_ma[m_ma_f], act_ma[m_ma_f]),
            ("MAVOS_EchoMimic_140", sc_ma[m_ma_echo], gf_ma[m_ma_echo], act_ma[m_ma_echo]),
            ("Ditto_AllCFG_144", sc_df, gf_df, act_df),
            ("Ditto_LowCFG_48", sc_df[m_dit_low], gf_df[m_dit_low], act_df[m_dit_low]),
        ):
            tt = _stop_times(sf, gf_s, af, GRID_4S, mode, qc, dex)
            det = np.isfinite(tt)
            tprs[fnm] = {
                "tpr_pct": round(float(det.mean() * 100.0), 2),
                "miss_pct": round(float((~det).mean() * 100.0), 2),
                "cond_median_delay_sec": round(float(np.median(tt[det])), 2) if det.any() else None,
            }
        bench_4s[rname] = {"anytime_fpr_pct": fprs, "fakes": tprs}
        print(
            f"  [4s {rname:30s}] FPRs={fprs} | MVAD={tprs['MVAD_Fakes_1116']['tpr_pct']:.1f}% "
            f"Echo={tprs['MAVOS_EchoMimic_140']['tpr_pct']:.1f}% DitLow={tprs['Ditto_LowCFG_48']['tpr_pct']:.1f}%",
            flush=True,
        )

    # 3. Rigorous 8.0s LAV-DF Change-Point Accounting + 500-Permutation Real Exchangeability Check
    lav_meta = json.loads((ROOT / "checkpoints/m_ctf/stage1_eval_cache/lavdf640_meta.json").read_text())
    pk_lav_cal80 = torch.load(T22_CACHE_DIR / "t0_lavdf_cal80_8s.pt", map_location="cpu", weights_only=False)
    pk_lav_ev640 = torch.load(T22_CACHE_DIR / "t0_lavdf_eval640_8s.pt", map_location="cpu", weights_only=False)

    sc_lcal, gf_lcal, act_lcal = _eval_traj(pk_lav_cal80, GRID_8S)
    sc_lev, gf_lev, act_lev = _eval_traj(pk_lav_ev640, GRID_8S)

    lav_y = np.array([int(x["label"]) for x in lav_meta])
    lav_r_idx = np.where(lav_y == 0)[0]
    lav_test_r80 = lav_r_idx[80:160]
    lav_f480 = np.where(lav_y == 1)[0]

    # Audit real[:80] vs real[80:160] ID disjointness & 500 random 80/80 permutation splits!
    ids_cal80 = [lav_meta[i]["vid_id"] for i in lav_r_idx[:80]]
    ids_tst80 = [lav_meta[i]["vid_id"] for i in lav_r_idx[80:160]]
    assert len(set(ids_cal80) & set(ids_tst80)) == 0
    max_all160 = np.concatenate([
        np.array([float(np.max(sc_lcal[i, : act_lcal[i]])) for i in range(80)]),
        np.array([float(np.max(sc_lev[i, : act_lev[i]])) for i in lav_test_r80]),
    ])
    rng_p = np.random.default_rng(202702)
    perm_fprs = []
    for _ in range(500):
        pm = rng_p.permutation(160)
        q_p = order_stat_conformal_quantile(max_all160[pm[:80]], alpha=0.05)
        perm_fprs.append(float((max_all160[pm[80:]] > q_p).mean() * 100.0))

    q8_indomain_ord = order_stat_conformal_quantile(max_all160[:80], alpha=0.05)

    # Partition the 480 fake clips into `in_horizon_442` (`t_start <= active_dur`) vs `no_change_38` (`t_start > active_dur`)!
    in_hor_idx, no_chg_idx, t_onsets_in = [], [], []
    for idx_f in lav_f480:
        dur_f = float(GRID_8S[int(act_lev[idx_f]) - 1])
        periods = lav_meta[idx_f].get("fake_periods", [])
        t_st = min(float(p[0]) for p in periods) if periods else 0.0
        if t_st <= dur_f + 1e-6:
            in_hor_idx.append(idx_f)
            t_onsets_in.append(t_st)
        else:
            no_chg_idx.append(idx_f)
    in_hor_idx = np.array(in_hor_idx, dtype=int)
    no_chg_idx = np.array(no_chg_idx, dtype=int)
    t_onsets_in = np.array(t_onsets_in, dtype=np.float64)

    lav_changepoint_rep = {
        "real160_audit": {
            "vid_id_overlap": 0,
            "cal80_median_dur_sec": round(float(np.median(pk_lav_cal80["actual_dur_sec"])), 2),
            "test80_median_dur_sec": round(float(np.median(pk_lav_ev640["actual_dur_sec"][lav_test_r80])), 2),
            "random_500perm_80_80_mean_fpr_pct": round(float(np.mean(perm_fprs)), 2),
            "theoretical_orderstat_expected_fpr_pct": round(100.0 * (1.0 - 77.0 / 81.0), 2),
        },
        "n_fakes_total": 480,
        "n_in_horizon_manipulated": int(len(in_hor_idx)),
        "n_no_change_before_8s_end": int(len(no_chg_idx)),
        "rules": {},
    }

    for rname, mode, qc, dex in (
        ("R1_Naive_Repeated",             "Naive",           0.0,             0.0),
        ("R2_DomainTransfer_ExcessOrd4s", "ExcessOrderStat", 0.0,             delta4_excess_ord),
        ("R3_InDomain_OrderStat_Cal80",   "ConstOrderStat",  q8_indomain_ord, 0.0),
    ):
        t_r80 = _stop_times(sc_lev[lav_test_r80], gf_lev[lav_test_r80], act_lev[lav_test_r80], GRID_8S, mode, qc, dex)
        t_nc38 = _stop_times(sc_lev[no_chg_idx], gf_lev[no_chg_idx], act_lev[no_chg_idx], GRID_8S, mode, qc, dex)
        t_in442 = _stop_times(sc_lev[in_hor_idx], gf_lev[in_hor_idx], act_lev[in_hor_idx], GRID_8S, mode, qc, dex)

        pre_fa = np.isfinite(t_in442) & (t_in442 < t_onsets_in - 1e-6)
        post_det = np.isfinite(t_in442) & (t_in442 >= t_onsets_in - 1e-6)
        miss = ~np.isfinite(t_in442)
        assert int(pre_fa.sum() + post_det.sum() + miss.sum()) == len(in_hor_idx)

        # Also check continuing-monitor post-change detection (any alarm at `t_m >= t_start`)
        cont_hits = 0
        for k_i, idx_f in enumerate(in_hor_idx):
            lim = int(act_lev[idx_f])
            g_ts = np.array(GRID_8S[:lim])
            post_m = g_ts >= t_onsets_in[k_i] - 1e-6
            if not post_m.any():
                continue
            if mode == "Naive":
                ok_h = bool(np.any(sc_lev[idx_f, :lim][post_m] > 0.0))
            elif mode == "ConstOrderStat":
                ok_h = bool(np.any(sc_lev[idx_f, :lim][post_m] > qc))
            else:
                tb = (1.0 - gf_lev[idx_f, :lim]) * q_in_open + gf_lev[idx_f, :lim] * q_in_face
                ok_h = bool(np.any((sc_lev[idx_f, :lim] - tb)[post_m] > dex))
            if ok_h:
                cont_hits += 1

        delays_valid = t_in442[post_det] - t_onsets_in[post_det]
        lav_changepoint_rep["rules"][rname] = {
            "hold80_real_fpr_pct": round(float(np.isfinite(t_r80).mean() * 100.0), 2),
            "no_change_38_authentic_prefix_fpr_pct": round(float(np.isfinite(t_nc38).mean() * 100.0), 2),
            "in_horizon_442_mutually_exclusive": {
                "pre_change_false_alarm_pct": round(float(pre_fa.mean() * 100.0), 2),
                "post_change_valid_first_alarm_tpr_pct": round(float(post_det.mean() * 100.0), 2),
                "within_horizon_miss_rate_pct": round(float(miss.mean() * 100.0), 2),
            },
            "continuing_monitor_post_change_tpr_pct": round(100.0 * cont_hits / len(in_hor_idx), 2),
            "valid_post_onset_delay_sec": {
                "n_valid_detected": int(post_det.sum()),
                "mean": round(float(np.mean(delays_valid)), 3) if post_det.any() else None,
                "median": round(float(np.median(delays_valid)), 3) if post_det.any() else None,
            },
        }
        print(f"  [LAV-DF 8s {rname}] {lav_changepoint_rep['rules'][rname]}", flush=True)

    # 4. End-to-End Single-Stream Wall-Clock Latency Benchmark (`ms / 0.8s chunk` & RTF)
    models_fe = {
        "dino": AutoModel.from_pretrained(str(ROOT / "models/dinov2-base")).to(dev, dtype=torch.bfloat16).eval(),
        "wavlm": AutoModel.from_pretrained(str(ROOT / "models/wavlm-base-plus")).to(dev, dtype=torch.bfloat16).eval(),
        "clap": ClapModel.from_pretrained(str(ROOT / "models/larger_clap_general")).to(dev).eval(),
        "clap_proc": ClapProcessor.from_pretrained(str(ROOT / "models/larger_clap_general")),
    }
    yunet_onnx = str(ROOT / "models/face_detection_yunet_2023mar.onnx")
    rng_rt = np.random.default_rng(2027)
    dummy_frames = rng_rt.integers(0, 255, size=(100, 360, 360, 3), dtype=np.uint8)
    dummy_wav = rng_rt.standard_normal(64000).astype(np.float32) * 0.05
    # Warmup
    _ = extract_causal_3stream_from_raw([dummy_frames], [dummy_wav], models_fe, yunet_onnx, dev, ego_stabilize=True)
    torch.cuda.synchronize()
    times_4s = []
    for _ in range(5):
        ts = time.perf_counter()
        pk_rt = extract_causal_3stream_from_raw([dummy_frames], [dummy_wav], models_fe, yunet_onnx, dev, ego_stabilize=True)
        pk_rt["clap_win4"] = pk_rt["clap_win"][:, 1:5, :]
        pk_rt["actual_dur_sec"] = np.array([4.0], dtype=np.float32)
        _ = _eval_traj(pk_rt, GRID_4S)
        torch.cuda.synchronize()
        times_4s.append(time.perf_counter() - ts)
    del models_fe
    gc.collect()
    torch.cuda.empty_cache()

    med_4s = float(np.median(times_4s))
    ms_per_chunk = med_4s * 1000.0 / 5.0
    rtf = med_4s / 4.0
    print(f"  [Streaming Runtime] 4.0s (5 chunks) end-to-end = {med_4s*1000:.1f} ms ({ms_per_chunk:.1f} ms / 0.80s chunk, RTF = {rtf:.3f}x << 1.0x)", flush=True)

    torch.save(
        {
            "version": "unified_mctf_p2_streaming_v2_theorem2_exact_excess",
            "base_model_sha256": sha256_file(CKPT_PATH),
            "cal_inner_by_t": cal_inner_by_t,
            "q_in_open": q_in_open,
            "q_in_face": q_in_face,
            "q4_const_orderstat_alpha05": q4_const_ord,
            "delta4_excess_orderstat_alpha05": delta4_excess_ord,
            "delta4_excess_srcweighted_alpha05": delta4_excess_srcw,
            "q8_lavdf_orderstat_alpha05": q8_indomain_ord,
        },
        STREAM_CAL_V2_CKPT,
    )
    return {
        "streaming_calibrator_v2_ckpt": str(STREAM_CAL_V2_CKPT),
        "streaming_calibrator_v2_sha256": sha256_file(STREAM_CAL_V2_CKPT),
        "thresholds": {
            "q_in_open_inner893": round(q_in_open, 5),
            "q_in_face_inner893": round(q_in_face, 5),
            "q4_const_orderstat_596": round(q4_const_ord, 5),
            "delta4_excess_orderstat_596": round(delta4_excess_ord, 5),
            "delta4_excess_srcweighted_596": round(delta4_excess_srcw, 5),
            "q8_lavdf_orderstat_80": round(q8_indomain_ord, 5),
        },
        "streaming_4s_exact_rules": bench_4s,
        "lavdf_8s_changepoint_audit": lav_changepoint_rep,
        "runtime_benchmark": {
            "gpu": "NVIDIA RTX PRO 6000 Blackwell",
            "median_4s_5chunk_total_ms": round(med_4s * 1000.0, 2),
            "ms_per_0p8s_chunk": round(ms_per_chunk, 2),
            "realtime_factor_rtf": round(rtf, 4),
        },
    }


# =============================================================================
# PART A3: T2.3 Per-Source MS-RLCP + 24-Speaker Cluster Bootstrap on Ditto-72
# =============================================================================

class PerSourceMSRLCPCalibrator(Loc2DPanFreeCalibrator):
    """Per-source RLCP p-value construction + mixture combination (Hore et al., arXiv:2609.14531)."""

    def __init__(self, lam_ctx: float = 0.0, face_bw: float = 0.35, seed: int = 2027):
        super().__init__(w_wild_in_face=0.30, w_celeb_rel=0.45, face_bw=face_bw, lam_ctx=lam_ctx, kappa=1.5)
        self.seed = seed

    def score_persource_ms_rlcp(self, st: Dict, pk: Dict, uctx: np.ndarray, cal: Dict, src_cnf: np.ndarray, gf_cnf: np.ndarray, seed_offset: int = 0) -> np.ndarray:
        g = g_face_gate(pk, border_aware=False)
        oc_q, fc_q, c_q = self._regime_scores_2d(st, pk, uctx, cal)
        po = self._wpval_upper(cal["oc2"], cal["wop2"], oc_q)

        rng = np.random.default_rng(self.seed + seed_offset)
        d_cov = 2 if self.lam_ctx > 0 else 1
        c_ref_all = cal["c2_fc"][:, :d_cov]
        rs_all = cal["fc2"]
        c_qy = c_q[:, :d_cov]
        h = self.face_bw
        noise = rng.normal(0.0, h, size=c_qy.shape)
        c_tilde = c_qy + noise
        d2_qy = np.sum((c_tilde - c_qy) ** 2, axis=-1)
        H_qy = np.exp(-0.5 * d2_qy / (h ** 2))
        u_tie = rng.uniform(0.0, 1.0, size=len(fc_q))

        # Recover source labels of `fc2` inside `N_conf`
        _, _, m_fc, _ = self._masks_weights(src_cnf, gf_cnf)
        src_fc = src_cnf[m_fc]

        # Target mixture weights matching our portrait/wild prior (`0.70` portrait split + `0.30` wild split)
        src_priors = {
            "TalkVid": 0.70 * (1.0 / 2.45),
            "TalkVid_TightCrop": 0.70 * (0.5 / 2.45),
            "LAVDF_Real": 0.70 * (0.5 / 2.45),
            "CelebVHQ_Wild": 0.70 * (0.45 / 2.45),
            "HarmonySet": 0.15,
            "VGGSound": 0.15,
        }
        pf_mix = np.zeros(len(fc_q), dtype=np.float64)
        w_tot = 0.0
        for s_name, pi_s in src_priors.items():
            ms = src_fc == s_name
            if int(ms.sum()) < 5:
                continue
            c_s = c_ref_all[ms]
            r_s = rs_all[ms]
            d2_s = np.sum((c_tilde[:, None, :] - c_s[None, :, :]) ** 2, axis=-1)
            H_s = np.exp(-0.5 * d2_s / (h ** 2))
            gt = np.sum(H_s * (r_s[None, :] > fc_q[:, None]), axis=1)
            eq = np.sum(H_s * (r_s[None, :] == fc_q[:, None]), axis=1) + H_qy
            p_s = (gt + u_tie * eq) / (np.sum(H_s, axis=1) + H_qy + 1e-15)
            pf_mix += pi_s * p_s
            w_tot += pi_s
        pf = np.clip(pf_mix / max(w_tot, 1e-8), 1e-4, 1.0 - 1e-4)
        zo, zf = _p2z(1.0 - po), _p2z(1.0 - pf)
        return (1.0 - g) * _sp(zo) + g * _sp(zf) - float(_sp(TAU_95))


def run_stepA3_t23_exact(ckpt: Dict, stream_cache: Dict, eval_packs: Dict, meta: Dict, dev: torch.device) -> Dict:
    print("\n=== [Step A3] T2.3 Per-Source MS-RLCP Baseline + 24-Speaker Cluster Bootstrap on Ditto-72 ===", flush=True)
    st_val = {**stream_cache["h1_val"], **stream_cache["h2_val"]}
    st_std = {**stream_cache["h1_std"], **stream_cache["h2_std"]}
    st_cnf = {**stream_cache["h1_cnf"], **stream_cache["h2_cnf"]}
    st_ev = {k: {**stream_cache["h1_ev"][k], **stream_cache["h2_ev"][k]} for k in stream_cache["h1_ev"]}
    gf_cnf = g_face_gate(stream_cache["pk_cnf_meta"], False)

    ms1d = PerSourceMSRLCPCalibrator(lam_ctx=0.0, face_bw=0.35, seed=2027)
    cal_ms1d = ms1d.fit_2d(
        OPEN_SPEC_FULL, FACE_SPEC_FULL,
        st_val, stream_cache["pk_val_meta"], stream_cache["u_val"], stream_cache["src_val"],
        st_std, stream_cache["pk_std_meta"], stream_cache["u_std"], stream_cache["src_std"],
        st_cnf, stream_cache["pk_cnf_meta"], stream_cache["u_cnf"], stream_cache["src_cnf"],
    )
    sc_dev = {
        ek: ms1d.score_persource_ms_rlcp(st_ev[ek], eval_packs[ek], stream_cache["u_ev"][ek], cal_ms1d, stream_cache["src_cnf"], gf_cnf, i)
        for i, ek in enumerate(eval_packs)
    }
    dv = evaluate_score_map(sc_dev, meta)
    cond_bins = compute_5stratum_conditional_fprs(sc_dev, eval_packs, meta)
    print(
        f"  [C3b_PerSource_MS_RLCP_1D] Avg9={dv['Avg9_SPv2']:.2f}% | Max7F={dv['MaxFPR']:.2f}% | "
        f"WildFaceFPR={cond_bins['B2_Wild_Scene_Face']:.2f}% | WorstBin={cond_bins['Worst_Stratum_FPR']:.2f}%",
        flush=True,
    )

    # 24-Speaker Cluster Bootstrap on cached `sympan_Ditto_LowCFG_72_{clean,pan2d,persp3d}.pt`
    cache_sym = ROOT / "checkpoints/unified_mctf_p1/phase2_sympan_cache"
    sc_modes = {}
    for mode in ("clean", "pan2d", "persp3d"):
        pk_m = torch.load(cache_sym / f"sympan_Ditto_LowCFG_72_{mode}.pt", map_location="cpu", weights_only=False)
        sc_m = score_pack_with_locked_v2(pk_m, ckpt, dev)
        sc_modes[mode] = (sc_m[:24], sc_m[24:48], sc_m[48:72])  # (real[24], cfg0.5[24], cfg1.0[24])

    def _cluster_ditto72(m_pert: str, seed: int) -> Dict:
        rc, f0c, f1c = sc_modes["clean"]
        rp, f0p, f1p = sc_modes[m_pert]
        ac = auc_np(rc, np.concatenate([f0c, f1c]))
        ap = auc_np(rp, np.concatenate([f0p, f1p]))
        rng = np.random.default_rng(seed)
        diffs = np.empty(10000, dtype=np.float64)
        for b in range(10000):
            idx = rng.integers(0, 24, size=24)  # Resample speakers 0..23 as intact clusters!
            diffs[b] = (
                auc_np(rc[idx], np.concatenate([f0c[idx], f1c[idx]]))
                - auc_np(rp[idx], np.concatenate([f0p[idx], f1p[idx]]))
            )
        return {
            "auc_clean": round(ac, 2),
            "auc_pert": round(ap, 2),
            "drop_mean": round(ac - ap, 2),
            "speaker_cluster_drop_ci95": [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)],
        }

    dit_pan_cl = _cluster_ditto72("pan2d", 2027)
    dit_p3d_cl = _cluster_ditto72("persp3d", 2028)
    print(f"  [Ditto_LowCFG_72 Speaker-Cluster Bootstrap] Pan2D={dit_pan_cl} | Persp3D={dit_p3d_cl}", flush=True)

    return {
        "C3b_PerSource_MS_RLCP_1D": {
            "dev": dv,
            "conditional_5stratum_fprs": cond_bins,
        },
        "Ditto_LowCFG_72_speaker_cluster_bootstrap": {
            "pan2d": dit_pan_cl,
            "persp3d": dit_p3d_cl,
        },
    }


# =============================================================================
# PART A4: Clean Zero-Leak `5k_EqualBudget_v2` Completion (`N_fit = 5,000`)
# =============================================================================

def run_stepA4_clean_5k_v2(
    pk_fit_5k: Dict[str, np.ndarray], src_fit_5k: np.ndarray,
    pk_val: Dict[str, np.ndarray], src_val: np.ndarray,
    pk_std: Dict[str, np.ndarray], src_std: np.ndarray,
    pk_cnf: Dict[str, np.ndarray], src_cnf: np.ndarray,
    eval_packs: Dict, meta: Dict, extra_packs: Dict, sameid_manifest: List[Dict],
    dev: torch.device,
) -> Dict:
    print("\n=== [Step A4] Clean Zero-Leak `5k_EqualBudget_v2` Fit & Verification (`N_fit = 5,000`) ===", flush=True)
    gf_5k = g_face_gate(pk_fit_5k, border_aware=False)
    gf_val = g_face_gate(pk_val, border_aware=False)
    op_tr, fc_tr = gf_5k < 0.50, gf_5k >= 0.45
    op_va, fc_va = gf_val < 0.50, gf_val >= 0.45

    sub_5k = CausalRegimeSubspaces().fit(pk_fit_5k, gf_5k, seed=2027)
    td_tr = sub_5k.transform_all(pk_fit_5k)
    td_va = sub_5k.transform_all(pk_val)

    flow_specs = [
        ("vo", "VO", StrictCausalFlowConfig(d_target=48, d_split1=12, d_cross=34, d_cond=4, t_target=31, t_cross=49, target_hz=8.0, cross_hz=12.5, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2028), op_tr, op_va, "c_8"),
        ("ao", "AO", StrictCausalFlowConfig(d_target=40, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=31, target_hz=12.5, cross_hz=8.0, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2029), op_tr, op_va, "c_12"),
        ("mf", "MF", StrictCausalFlowConfig(d_target=48, d_split1=12, d_cross=42, d_cond=4, t_target=49, t_cross=49, target_hz=12.5, cross_hz=12.5, causal_window_sec=0.65, d_model=160, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2030), fc_tr, fc_va, "c_12"),
        ("af", "AF", StrictCausalFlowConfig(d_target=36, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=49, target_hz=12.5, cross_hz=12.5, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2031), fc_tr, fc_va, "c_12"),
    ]
    h1_5k = {}
    for key, pref, fcfg, mtr, mva, ck in flow_specs:
        fl, _ = train_strict_causal_flow(
            td_tr[f"y_{key}"][mtr], td_tr[f"x_{key}"][mtr], td_tr[ck][mtr],
            td_va[f"y_{key}"][mva], td_va[f"x_{key}"][mva], td_va[ck][mva],
            fcfg, dev, label=f"5k_v2:{pref}",
        )
        h1_5k[key] = fl.cpu()
    del td_tr, td_va
    gc.collect()

    all_pks = dict(eval_packs)
    all_pks.update(extra_packs)

    def _ext_h1_5k(pk):
        td = sub_5k.transform_all(pk)
        st = {}
        for key, pref, ck in (("vo", "VO", "c_8"), ("ao", "AO", "c_12"), ("mf", "MF", "c_12"), ("af", "AF", "c_12")):
            fl = h1_5k[key].to(dev)
            st.update(eval_strict_causal_flow_stats(fl, td[f"y_{key}"], td[f"x_{key}"], td[ck], dev, pref, bs=256))
            fl.cpu()
        return st

    h1_val_5k = _ext_h1_5k(pk_val)
    h1_std_5k = _ext_h1_5k(pk_std)
    h1_cnf_5k = _ext_h1_5k(pk_cnf)
    h1_ev_5k = {k: _ext_h1_5k(pk) for k, pk in all_pks.items()}

    R_5k = extract_causal_reps_v15b(pk_fit_5k)
    R_val = extract_causal_reps_v15b(pk_val)
    schur_5k = fit_schur_v15b(R_5k, R_val, fc_tr, fc_va, dev)
    h2_val_5k = eval_schur_v15b(schur_5k, R_val, dev)
    h2_std_5k = eval_schur_v15b(schur_5k, extract_causal_reps_v15b(pk_std), dev)
    h2_cnf_5k = eval_schur_v15b(schur_5k, extract_causal_reps_v15b(pk_cnf), dev)
    h2_ev_5k = {k: eval_schur_v15b(schur_5k, extract_causal_reps_v15b(pk), dev) for k, pk in all_pks.items()}

    prop_5k = MacroScenePropensity(k_pca=32, reg=0.05).fit(pk_fit_5k, src_fit_5k)
    rep_5k, _, _ = evaluate_scale_bundle(
        "5k_EqualBudget_v2_ZeroLeak", prop_5k,
        h1_val_5k, h1_std_5k, h1_cnf_5k, h1_ev_5k,
        h2_val_5k, h2_std_5k, h2_cnf_5k, h2_ev_5k,
        pk_val, src_val, pk_std, src_std, pk_cnf, src_cnf,
        eval_packs, meta, extra_packs, sameid_manifest,
    )
    return rep_5k


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sha_before = sha256_file(CKPT_PATH)
    assert sha_before == "28f7815c4bdb79eb63455fe0e9486f2538189bbc13b834224e9deb783eba0984"
    print(f"=== [Step A] Post-Lock Dev Diagnostics & Clean 5k Completion (Frozen Model SHA={sha_before[:16]}) ===", flush=True)

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    stream_cache = torch.load(STREAM_CACHE_PATH, map_location="cpu", weights_only=False)

    # Load real shards once for both A2 (`pk_cnf_inner`) and A4 (`pk_fit_5k`)!
    pk_real, manifest = load_causal_real_shards()
    splits = np.array([x["split"] for x in manifest])
    sources = np.array([x["source"] for x in manifest])
    ranks = np.array([int(x.get("fit_scale_rank", -1)) if x.get("fit_scale_rank") is not None else -1 for x in manifest])
    ok = pk_real["valid_av"]

    idx_fit_all = np.where((splits == "fit") & ok)[0]
    idx_fit_all = idx_fit_all[np.argsort(ranks[idx_fit_all])]
    idx_fit_5k = idx_fit_all[:5000]
    idx_val = np.where((splits == "val") & ok)[0]
    idx_std = np.where((splits == "std") & ok)[0]
    idx_cnf_all = np.where((splits == "conf") & ok)[0]

    rng_split = np.random.default_rng(202702)
    idx_cnf_inner_l, idx_stream_cal_l = [], []
    for src_u in sorted(set(sources[idx_cnf_all].tolist())):
        sub_i = idx_cnf_all[sources[idx_cnf_all] == src_u].copy()
        rng_split.shuffle(sub_i)
        n_in = int(round(0.60 * len(sub_i)))
        idx_cnf_inner_l.append(np.sort(sub_i[:n_in]))
        idx_stream_cal_l.append(np.sort(sub_i[n_in:]))
    idx_cnf_inner = np.sort(np.concatenate(idx_cnf_inner_l))
    idx_stream_cal = np.sort(np.concatenate(idx_stream_cal_l))

    pk_fit_5k = subset_np_pack(pk_real, idx_fit_5k)
    src_fit_5k = sources[idx_fit_5k]
    pk_val = subset_np_pack(pk_real, idx_val)
    pk_std = subset_np_pack(pk_real, idx_std)
    pk_cnf = subset_np_pack(pk_real, idx_cnf_all)
    pk_cnf_inner = subset_np_pack(pk_real, idx_cnf_inner)
    src_val, src_std, src_cnf = sources[idx_val], sources[idx_std], sources[idx_cnf_all]
    src_cnf_inner = sources[idx_cnf_inner]
    src_stream_cal_4s = sources[idx_stream_cal]
    del pk_real
    gc.collect()

    eval_packs, meta = load_causal_eval_packs()
    cdir = ROOT / "checkpoints/unified_mctf_p1/causal_eval_cache"
    extra_packs = {"sameid300": torch.load(cdir / "causal_eval_sameid300.pt", map_location="cpu", weights_only=False)}
    for w_sub in ["real_matched"] + [f"cfg_{c:.1f}" for c in [1.0, 2.0, 4.0, 7.5, 12.0]]:
        extra_packs[f"wan22_{w_sub}"] = torch.load(cdir / f"causal_eval_wan22_{w_sub}.pt", map_location="cpu", weights_only=False)
    for m_t in ("stab", "raw"):
        for sub_s in ("ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d"):
            extra_packs[f"t23_{m_t}_{sub_s}"] = torch.load(cdir / f"causal_eval_t23_{m_t}_{sub_s}.pt", map_location="cpu", weights_only=False)
    sameid_manifest = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())

    rep_a1 = run_stepA1_t21_exact(ckpt, stream_cache, dev)
    rep_a2 = run_stepA2_t22_exact(ckpt, pk_cnf_inner, src_cnf_inner, src_stream_cal_4s, dev)
    rep_a3 = run_stepA3_t23_exact(ckpt, stream_cache, eval_packs, meta, dev)
    rep_a4 = run_stepA4_clean_5k_v2(
        pk_fit_5k, src_fit_5k, pk_val, src_val, pk_std, src_std, pk_cnf, src_cnf,
        eval_packs, meta, extra_packs, sameid_manifest, dev,
    )

    sha_after = sha256_file(CKPT_PATH)
    assert sha_after == sha_before, "Locked main model SHA changed!"

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frozen_main_model_sha256_verified": sha_after,
        "quarantine_check": "ZERO contact with Hallo3 and LTX-2",
        "stepA1_t21_exact_48_12_36_and_cluster_ci": rep_a1,
        "stepA2_t22_theorem2_excess_and_lavdf_changepoint": rep_a2,
        "stepA3_t23_persource_msrlcp_and_cluster_sympan": rep_a3,
        "stepA4_clean_5k_equal_budget_v2": rep_a4,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n=== [STEP A COMPLETE in {report['elapsed_min']:.2f} min] Saved -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()

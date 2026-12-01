#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 3 Step C2: Single-Pass Locked Blind Evaluation Across Tier-1 (`Hallo3`, `LTX-2`) & Tier-2 Blinds.

STRICT PRE-LOCK & ADDENDUM VERIFICATION:
  - Asserts exact SHA-256 of:
      1. `unified_mctf_p15_final_model.pt` (`28f7815c4bdb79eb...`)
      2. `unified_mctf_p2_streaming_calibrator_v2_excess.pt`
      3. `unified_mctf_v2_gate2_prelock_manifest.tsr` (`0x0AD3CCC7`)
      4. `unified_mctf_v2_phase3_preblind_addendum.tsr` (`0x0ADAB3D7`)
    BEFORE touching or scoring ANY blind clip!
  - Single-pass evaluation (ZERO hyperparameter, subspace, or threshold changes) across:
      * Tier 1 Strictly Post-Lock Blind:
          - `Hallo3_SameID_Blind_100` (50 brand-new speakers: matched frame-0 + authentic speech vs Hallo3 DiT)
          - `LTX2_JointAV_Blind_120` (60 disjoint reals vs 60 LTX-2 native joint AV DiT: All, Talking-60, Open-60)
      * Tier 2 Lineage-Tagged Prior-Locked Blind:
          - `Open_T2AV_Blind_600`, `Homol_Avatar_Blind_600`, `Unseen_T2AV_2026_Blind_300`, `DFDC_Blind_600`
  - Compares `Unified_MCTF_v2` + Controlled Ablations (`Head1_Only`, `Head2_Only`, `1D_Loc_Only`)
    + Streaming (`R2_ConstOrderStat`, `R3_ExcessOrderStat` on Tier 1)
    + `SP-CTF v2.1 (6-Enc Non-Causal)`
    + Official External Real-Only Baselines (`ReStraV-OC21D`, `ReStraV-TFCurv`, `D3-DINOv2L`, `AVAD`)
    + Official External Supervised References (`DeMamba`, `Open-AVFF`).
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
from transformers import AutoModel, CLIPVisionModel, ClapModel, ClapProcessor

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
for p in [str(ROOT), str(ROOT / "external_baselines/_pydeps"), str(ROOT / "external_baselines/OpenAVFF")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from causal_av_jepa.ctf_flows import conformal_pvalue_upper, pval_to_normal_z
from causal_av_jepa.m_ctf_final import TAU_95, _sp
from causal_av_jepa.m_ctf_v3 import CholeskyRQSHeadV3
from causal_av_jepa.sp_ctf_v2 import SPCTFv2Model, TAU_NORMAL_95, _eval_pca, _fit_pca
from causal_av_jepa.unified_mctf_causal import (
    StrictCausalCholeskyRQSFlow,
    StrictCausalFlowConfig,
    eval_strict_causal_flow_stats,
    extract_unified_causal_3stream_pack,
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
)
from scripts.phase1_5b_schur_kinematics_and_tailcal import (
    UnifiedSchurResidualFlow,
    eval_schur_v15b,
    extract_causal_reps_v15b,
)
from scripts.phase1_ablate_dualhead_and_flows import auc_np
from scripts.phase1c_train_and_verify_gate1 import CausalRegimeSubspaces
from scripts.phase2_t22_prefix_max_streaming import (
    GRID_4S,
    StreamingEvaluatorV2,
    extract_streaming_t0_pack,
    score_and_pval_step,
)
from scripts.run_r5_data_scaling_suite import FastFusedSPCTFExtractor
from scripts.run_v2_stage3_avad_demamba_t31 import (
    extract_avad_split,
    extract_demamba_split,
    load_official_avad,
    load_official_demamba,
)
from scripts.run_v2_stage3_d3_restrav_appe import extract_d3_and_restrav_for_paths
from scripts.run_v2_stage3_openavff_t31 import extract_openavff_split, load_official_openavff
from scripts.run_v2_stage4_all_blinds_eval import build_dev_mondrian_refs, mondrian_z_from_weighted_ref
from scripts.run_v3_stage2b_ditto_cfg_eval import cp_ci
from scripts.stage1_train_and_lock_mctf_v3 import sha256_file

CKPT_MAIN = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
STREAM_CACHE_MAIN = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_streaming_cache.pt"
STREAM_CAL_V2 = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p2_streaming_calibrator_v2_excess.pt"
G2_TSR = ROOT / "results/unified_mctf_p1/unified_mctf_v2_gate2_prelock_manifest.tsr"
P3_ADD_JSON = ROOT / "results/unified_mctf_p1/unified_mctf_v2_phase3_preblind_addendum.json"
P3_ADD_TSR = ROOT / "results/unified_mctf_p1/unified_mctf_v2_phase3_preblind_addendum.tsr"

CACHE_P3 = ROOT / "cache/unified_mctf_p3_blind"
OUT_JSON = ROOT / "results/unified_mctf_p1/phase3_singlepass_blind_evaluation_report.json"

Z_90 = 1.2815515655446004
THR_ALPHA_10 = float(_sp(np.array([Z_90]))[0] - _sp(np.array([TAU_95]))[0])


def compute_suite_metrics(
    y: np.ndarray,
    s: np.ndarray,
    thr5: float = 0.0,
    thr10: Optional[float] = None,
    pair_ids: Optional[np.ndarray] = None,
    n_boot: int = 5000,
    seed: int = 2027,
) -> Dict:
    """Computes AUROC (with speaker-paired cluster bootstrap CI when `pair_ids` is given!),
    exact Clopper-Pearson 95% CIs on `FPR@alpha=5%` & `TPR@alpha=5%` (plus `@alpha=10%`),
    and oracle empirical `TPR@RealFPR=5%` & `TPR@RealFPR=10%`.
    """
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    rm, fm = (y == 0), (y == 1)
    sr, sf = s[rm], s[fm]
    nr, nf = len(sr), len(sf)
    pt_auc = auc_np(sr, sf)

    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=np.float64)
    if pair_ids is not None:
        uniq_p = np.unique(pair_ids)
        M = len(uniq_p)
        r_by_p = np.array([float(s[(y == 0) & (pair_ids == pid)][0]) for pid in uniq_p])
        f_by_p = np.array([float(s[(y == 1) & (pair_ids == pid)][0]) for pid in uniq_p])
        for b in range(n_boot):
            idx = rng.integers(0, M, size=M)
            aucs[b] = auc_np(r_by_p[idx], f_by_p[idx])
    else:
        for b in range(n_boot):
            ir = rng.integers(0, nr, size=nr)
            iff = rng.integers(0, nf, size=nf)
            aucs[b] = auc_np(sr[ir], sf[iff])

    kr5, kf5 = int((sr > thr5).sum()), int((sf > thr5).sum())
    # Empirical TPR at exact 95th and 90th percentile of suite reals
    q_emp95 = float(np.quantile(sr, 0.95))
    q_emp90 = float(np.quantile(sr, 0.90))
    out = {
        "auroc": round(pt_auc, 2),
        "auroc_ci95": [round(float(np.percentile(aucs, 2.5)), 2), round(float(np.percentile(aucs, 97.5)), 2)],
        "fpr_at_alpha05": round(100.0 * kr5 / max(nr, 1), 2),
        "fpr_at_alpha05_ci95": list(cp_ci(kr5, nr)),
        "tpr_at_alpha05": round(100.0 * kf5 / max(nf, 1), 2),
        "tpr_at_alpha05_ci95": list(cp_ci(kf5, nf)),
        "counts_alpha05": f"FPR={kr5}/{nr}, TPR={kf5}/{nf}",
        "tpr_at_emp_fpr05": round(float((sf > q_emp95).mean() * 100.0), 2),
        "tpr_at_emp_fpr10": round(float((sf > q_emp90).mean() * 100.0), 2),
    }
    if thr10 is not None:
        kr10, kf10 = int((sr > thr10).sum()), int((sf > thr10).sum())
        out["fpr_at_alpha10"] = round(100.0 * kr10 / max(nr, 1), 2)
        out["tpr_at_alpha10"] = round(100.0 * kf10 / max(nf, 1), 2)
        out["counts_alpha10"] = f"FPR={kr10}/{nr}, TPR={kf10}/{nf}"
    return out


def paired_auc_diff_ci(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    pair_ids: Optional[np.ndarray] = None,
    n_boot: int = 10000,
    seed: int = 2027,
) -> Dict:
    rm, fm = (y == 0), (y == 1)
    pt = auc_np(s_a[rm], s_a[fm]) - auc_np(s_b[rm], s_b[fm])
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    if pair_ids is not None:
        uniq_p = np.unique(pair_ids)
        M = len(uniq_p)
        ra = np.array([float(s_a[(y == 0) & (pair_ids == pid)][0]) for pid in uniq_p])
        fa = np.array([float(s_a[(y == 1) & (pair_ids == pid)][0]) for pid in uniq_p])
        rb = np.array([float(s_b[(y == 0) & (pair_ids == pid)][0]) for pid in uniq_p])
        fb = np.array([float(s_b[(y == 1) & (pair_ids == pid)][0]) for pid in uniq_p])
        for b in range(n_boot):
            idx = rng.integers(0, M, size=M)
            diffs[b] = auc_np(ra[idx], fa[idx]) - auc_np(rb[idx], fb[idx])
    else:
        nr, nf = int(rm.sum()), int(fm.sum())
        ra, fa, rb, fb = s_a[rm], s_a[fm], s_b[rm], s_b[fm]
        for b in range(n_boot):
            ir = rng.integers(0, nr, size=nr)
            iff = rng.integers(0, nf, size=nf)
            diffs[b] = auc_np(ra[ir], fa[iff]) - auc_np(rb[ir], fb[iff])
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "diff_pp": round(pt, 2),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)],
        "p_two_sided": round(min(1.0, p_two), 4),
    }


class LockedUnifiedMCTFv2Scorer:
    """Runs locked `Unified M-CTF v2` + all 3 controlled ablations (`Head1`, `Head2`, `1D_Loc`) in one pass."""

    def __init__(self, ckpt: Dict, stream_cache: Dict, dev: torch.device):
        self.dev = dev
        self.sub = CausalRegimeSubspaces()
        self.sub.st = ckpt["subspace"]

        self.flows = {}
        for key in ("vo", "ao", "mf", "af"):
            fl = StrictCausalCholeskyRQSFlow(StrictCausalFlowConfig(**ckpt["h1_cfgs"][key])).to(dev).eval()
            fl.load_state_dict(ckpt["h1_sds"][key], strict=True)
            self.flows[key] = fl

        self.schur = {}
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
        self.cal_obj_1d = Loc2DPanFreeCalibrator(
            w_wild_in_face=0.30, w_celeb_rel=0.45, face_bw=0.35, lam_ctx=0.0, kappa=1.5
        )

        st_val = {**stream_cache["h1_val"], **stream_cache["h2_val"]}
        st_std = {**stream_cache["h1_std"], **stream_cache["h2_std"]}
        st_cnf = {**stream_cache["h1_cnf"], **stream_cache["h2_cnf"]}
        self.cal_h1 = self.cal_obj.fit_2d(
            OPEN_SPEC_H1, FACE_SPEC_H1,
            st_val, stream_cache["pk_val_meta"], stream_cache["u_val"], stream_cache["src_val"],
            st_std, stream_cache["pk_std_meta"], stream_cache["u_std"], stream_cache["src_std"],
            st_cnf, stream_cache["pk_cnf_meta"], stream_cache["u_cnf"], stream_cache["src_cnf"],
        )
        self.cal_h2 = self.cal_obj.fit_2d(
            OPEN_SPEC_H2, FACE_SPEC_H2,
            st_val, stream_cache["pk_val_meta"], stream_cache["u_val"], stream_cache["src_val"],
            st_std, stream_cache["pk_std_meta"], stream_cache["u_std"], stream_cache["src_std"],
            st_cnf, stream_cache["pk_cnf_meta"], stream_cache["u_cnf"], stream_cache["src_cnf"],
        )
        self.cal_1d = self.cal_obj_1d.fit_2d(
            OPEN_SPEC_FULL, FACE_SPEC_FULL,
            st_val, stream_cache["pk_val_meta"], stream_cache["u_val"], stream_cache["src_val"],
            st_std, stream_cache["pk_std_meta"], stream_cache["u_std"], stream_cache["src_std"],
            st_cnf, stream_cache["pk_cnf_meta"], stream_cache["u_cnf"], stream_cache["src_cnf"],
        )

    @torch.no_grad()
    def score_all_variants(self, pk: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        td = self.sub.transform_all(pk)
        h1_st = {}
        for key, pref, ck in (("vo", "VO", "c_8"), ("ao", "AO", "c_12"), ("mf", "MF", "c_12"), ("af", "AF", "c_12")):
            h1_st.update(eval_strict_causal_flow_stats(self.flows[key], td[f"y_{key}"], td[f"x_{key}"], td[ck], self.dev, pref, bs=128))
        h2_st = eval_schur_v15b(self.schur, extract_causal_reps_v15b(pk), self.dev)
        u_ctx = self.prop.transform(pk)
        st_all = {**h1_st, **h2_st}
        return {
            "Unified_MCTF_v2": self.cal_obj.score_2d(st_all, pk, u_ctx, self.cal_full)["score"],
            "Abl_Head1_CausalOnly": self.cal_obj.score_2d(st_all, pk, u_ctx, self.cal_h1)["score"],
            "Abl_Head2_SchurOnly": self.cal_obj.score_2d(st_all, pk, u_ctx, self.cal_h2)["score"],
            "Abl_1D_Loc_Only": self.cal_obj_1d.score_2d(st_all, pk, u_ctx, self.cal_1d)["score"],
        }


def eval_tier1_streaming(
    pk_t0: Dict[str, np.ndarray],
    y: np.ndarray,
    ckpt: Dict,
    stream_v2: Dict,
    dev: torch.device,
) -> Dict:
    stream_ev = StreamingEvaluatorV2(ckpt, dev)
    cal_inner = stream_v2["cal_inner_by_t"]
    q_in_op = float(stream_v2["q_in_open"])
    q_in_fc = float(stream_v2["q_in_face"])
    q4_const = float(stream_v2["q4_const_orderstat_alpha05"])
    d4_excess = float(stream_v2["delta4_excess_orderstat_alpha05"])
    cal_obj = Loc2DPanFreeCalibrator(w_wild_in_face=0.30, w_celeb_rel=0.45, face_bw=0.35, lam_ctx=1.0, kappa=1.5)

    N, M = len(y), len(GRID_4S)
    sc_m = np.zeros((N, M), dtype=np.float64)
    gf_m = np.zeros((N, M), dtype=np.float64)
    for mi, t_m in enumerate(GRID_4S):
        st_t, pk_sub, u_t, _ = stream_ev.compute_prefix_stats(pk_t0, t_m)
        sp_out = score_and_pval_step(cal_obj, st_t, pk_sub, u_t, cal_inner[t_m])
        sc_m[:, mi] = sp_out["score"]
        gf_m[:, mi] = sp_out["g_face"]
    act = np.clip(np.floor((pk_t0["actual_dur_sec"] + 0.05) / 0.8).astype(int), 1, M)

    out = {}
    for rname, mode in (("R2_Theorem2_ConstOrderStat", "const"), ("R3_Theorem2_ExcessOrderStat", "excess")):
        taus = np.full(N, np.inf, dtype=np.float64)
        for i in range(N):
            lim = int(act[i])
            if mode == "const":
                hit = np.where(sc_m[i, :lim] > q4_const)[0]
            else:
                tb = (1.0 - gf_m[i, :lim]) * q_in_op + gf_m[i, :lim] * q_in_fc
                hit = np.where((sc_m[i, :lim] - tb) > d4_excess)[0]
            if len(hit) > 0:
                taus[i] = GRID_4S[int(hit[0])]
        tr, tf = taus[y == 0], taus[y == 1]
        det_f = np.isfinite(tf)
        out[rname] = {
            "anytime_real_fpr_pct": round(float(np.isfinite(tr).mean() * 100.0), 2),
            "within_4s_fake_tpr_pct": round(float(det_f.mean() * 100.0), 2),
            "within_4s_miss_rate_pct": round(float((~det_f).mean() * 100.0), 2),
            "cond_median_delay_sec": round(float(np.median(tf[det_f])), 2) if det_f.any() else None,
            "prefix_max_4s_auroc": round(
                auc_np(
                    np.array([np.max(sc_m[i, : act[i]]) for i in np.where(y == 0)[0]]),
                    np.array([np.max(sc_m[i, : act[i]]) for i in np.where(y == 1)[0]]),
                ),
                2,
            ),
        }
    return out


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Cryptographic Pre-Lock & Addendum Verification BEFORE touching any blind suite!
    assert G2_TSR.exists() and G2_TSR.stat().st_size > 200, "Missing Gate 2 RFC-3161 .tsr!"
    assert P3_ADD_TSR.exists() and P3_ADD_TSR.stat().st_size > 200, "Missing Phase 3 Addendum RFC-3161 .tsr!"
    add_man = json.loads(P3_ADD_JSON.read_text())
    sha_main = sha256_file(CKPT_MAIN)
    sha_sv2 = sha256_file(STREAM_CAL_V2)
    assert sha_main == "28f7815c4bdb79eb63455fe0e9486f2538189bbc13b834224e9deb783eba0984"
    assert sha_sv2 == add_man["dependencies_sha256"]["checkpoints/unified_mctf_p1/unified_mctf_p2_streaming_calibrator_v2_excess.pt"]
    print(f"=== [Phase 3 Step C2] PRE-LOCK & ADDENDUM VERIFIED (Main={sha_main[:16]}, StreamV2={sha_sv2[:16]}) ===", flush=True)

    suites_cfg = [
        ("Hallo3_SameID_Blind_100", "Tier1_PostLock_StrictBlind", ROOT / "data/phase3_hallo3_sameid_blind100/hallo3_sameid_blind100_manifest.json", True),
        ("LTX2_JointAV_Blind_120", "Tier1_PostLock_StrictBlind", ROOT / "data/phase3_ltx2_jointav_blind120/ltx2_jointav_blind120_manifest.json", True),
        ("Open_T2AV_Blind_600", "Tier2_PriorLocked_LineageTagged", ROOT / "data/open_t2av_blind_600/open_t2av_blind600_manifest.json", False),
        ("Homol_Avatar_Blind_600", "Tier2_PriorLocked_LineageTagged", ROOT / "data/homol_avatar_blind_600/homol_avatar_blind600_manifest.json", False),
        ("Unseen_T2AV_2026_Blind_300", "Tier2_PriorLocked_LineageTagged", ROOT / "data/v3_unseen_t2av2026_blind300/unseen_t2av2026_blind300_manifest.json", False),
        ("DFDC_Blind_600", "Tier2_PriorLocked_LineageTagged", ROOT / "data/dfdc_blind_600/dfdc_blind_600_manifest.json", False),
    ]

    suites_items: Dict[str, List[Dict]] = {}
    for snm, tier, mp, _ in suites_cfg:
        assert mp.exists(), f"Missing blind suite manifest: {mp}"
        suites_items[snm] = json.loads(mp.read_text())
        print(f"  [Loaded {tier}] {snm}: N={len(suites_items[snm])}", flush=True)

    # 2. Extract Causal 3-Stream Packs (+ Tier-1 t=0 Streaming Packs) for Unified M-CTF v2
    models_fe = {
        "dino": AutoModel.from_pretrained(str(ROOT / "models/dinov2-base")).to(dev, dtype=torch.bfloat16).eval(),
        "wavlm": AutoModel.from_pretrained(str(ROOT / "models/wavlm-base-plus")).to(dev, dtype=torch.bfloat16).eval(),
        "clap": ClapModel.from_pretrained(str(ROOT / "models/larger_clap_general")).to(dev).eval(),
        "clap_proc": ClapProcessor.from_pretrained(str(ROOT / "models/larger_clap_general")),
    }
    yunet_onnx = ROOT / "models/face_detection_yunet_2023mar.onnx"
    causal_pks, stream_t0_pks = {}, {}
    for snm, _, _, is_t1 in suites_cfg:
        paths = [x["path"] for x in suites_items[snm]]
        causal_pks[snm] = extract_unified_causal_3stream_pack(
            paths, CACHE_P3 / f"causal_{snm}.pt",
            ROOT / "models/dinov2-base", ROOT / "models/wavlm-base-plus", ROOT / "models/larger_clap_general",
            yunet_onnx, dev, bs=16, workers=20, models=models_fe, ego_stabilize=True,
        )
        if is_t1:
            stream_t0_pks[snm] = extract_streaming_t0_pack(
                paths, CACHE_P3 / f"t0_stream_{snm}.pt", 4.0, models_fe, yunet_onnx, dev, bs=16, workers=20,
            )
    del models_fe
    gc.collect()
    torch.cuda.empty_cache()

    ckpt = torch.load(CKPT_MAIN, map_location="cpu", weights_only=False)
    stream_cache = torch.load(STREAM_CACHE_MAIN, map_location="cpu", weights_only=False)
    stream_v2 = torch.load(STREAM_CAL_V2, map_location="cpu", weights_only=False)
    mctf_scorer = LockedUnifiedMCTFv2Scorer(ckpt, stream_cache, dev)

    mctf_scores_by_suite = {snm: mctf_scorer.score_all_variants(causal_pks[snm]) for snm, _, _, _ in suites_cfg}
    tier1_streaming_rep = {
        snm: eval_tier1_streaming(stream_t0_pks[snm], np.array([int(x["label"]) for x in suites_items[snm]]), ckpt, stream_v2, dev)
        for snm, _, _, is_t1 in suites_cfg if is_t1
    }

    # 3. Legacy Non-Causal SP-CTF v2 (6-Backbone) + Mondrian AVH-Align & CLIP+CLAP
    print("\n=== [Baseline Group A] Legacy Non-Causal SP-CTF v2 (6-Backbone) & Mondrian AVH-Align / CLIP+CLAP ===", flush=True)
    from scripts.run_v2_stage4_all_blinds_eval import extract_or_load_spctf_pack

    legacy_sk_map = {
        "Open_T2AV_Blind_600": "open_t2av_blind_600",
        "Homol_Avatar_Blind_600": "homol_avatar_blind_600",
        "DFDC_Blind_600": "dfdc_blind_600",
    }
    m_spv2 = SPCTFv2Model.load(str(ROOT / "checkpoints/sp_ctf_v2/sp_ctf_v2_locked_state.pt"))
    m_spv2.flow7.to(dev).eval()
    m_refs = build_dev_mondrian_refs(m_spv2, dev)
    sp_ext = None
    spv2_scores, mavh_scores, mcc_scores = {}, {}, {}
    for snm, _, _, _ in suites_cfg:
        if snm in legacy_sk_map:
            pk_sp = extract_or_load_spctf_pack(legacy_sk_map[snm], suites_items[snm], dev)
        else:
            if sp_ext is None:
                sp_ext = FastFusedSPCTFExtractor(ROOT, dev)
            paths = [x["path"] for x in suites_items[snm]]
            pk_sp = sp_ext.extract_pack(paths, CACHE_P3 / f"spv2_pk_{snm}.pt", CACHE_P3 / f"spv2_art_{snm}.npz", bs=16, workers=16)
        out_v2 = m_spv2.score_pack(pk_sp, dev, full_mode=True)
        rf2 = m_spv2._extract_raw(pk_sp, dev)
        st2 = out_v2["strata"]
        spv2_scores[snm] = out_v2["z"] - float(TAU_NORMAL_95)
        mavh_scores[snm] = mondrian_z_from_weighted_ref(m_refs["avh_fn"](pk_sp), st2, m_refs["avh_s"], m_refs["ws"]) - float(TAU_NORMAL_95)
        mcc_scores[snm] = mondrian_z_from_weighted_ref(rf2["cc_all"], st2, m_refs["cc_s"], m_refs["ws"]) - float(TAU_NORMAL_95)
    del sp_ext, m_spv2, m_refs
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Official D3 (ICCV'25) & Official ReStraV (NeurIPS'25)
    print("\n=== [Baseline Group B] Official D3 (ICCV'25) & Official ReStraV (NeurIPS'25) ===", flush=True)
    v2_ext_cache = ROOT / "checkpoints/sp_ctf_v2/ext_sota_cache"
    d3_fit = dict(np.load(v2_ext_cache / "d3_restrav_real_fit.npz"))
    d3_cal = dict(np.load(v2_ext_cache / "d3_restrav_real_cal.npz"))
    rsv_pca = _fit_pca(torch.from_numpy(np.nan_to_num(d3_fit["restrav_f21"])), 16, dev)

    def _eval_rsv_oc(f21: np.ndarray) -> np.ndarray:
        r, m = _eval_pca(rsv_pca, torch.from_numpy(np.nan_to_num(f21)), dev)
        return (0.5 * (r + m)).astype(np.float64)

    rsv_cal_oc = _eval_rsv_oc(d3_cal["restrav_f21"])
    rsv_cal_tf = d3_cal["restrav_f21"][:, 17].astype(np.float64)
    d3_cal_dino = d3_cal["d3_dino_cos"].astype(np.float64)
    d3_cal_clip = d3_cal["d3_clip_cos"].astype(np.float64)

    def _cal_to_zero_thr(cal_ref: np.ndarray, q_vals: np.ndarray) -> np.ndarray:
        pv = conformal_pvalue_upper(cal_ref, q_vals)
        return pval_to_normal_z(pv) - float(TAU_NORMAL_95)

    clip_vis = dino_l = dino_s = None
    rsv_oc_scores, rsv_tf_scores, d3_dino_scores, d3_clip_scores = {}, {}, {}, {}
    for snm, _, _, _ in suites_cfg:
        leg_p = (v2_ext_cache / f"d3_restrav_{legacy_sk_map[snm]}.npz") if snm in legacy_sk_map else None
        cur_p = CACHE_P3 / f"d3_restrav_{snm}.npz"
        if leg_p is not None and leg_p.exists():
            d_b = dict(np.load(leg_p))
        elif cur_p.exists():
            d_b = dict(np.load(cur_p))
        else:
            if clip_vis is None:
                clip_vis = CLIPVisionModel.from_pretrained(str(ROOT / "models/clip-vit-b16"), dtype=torch.bfloat16).to(dev).eval()
                dino_l = AutoModel.from_pretrained(str(ROOT / "models/dinov2-large"), use_safetensors=True, dtype=torch.bfloat16).to(dev).eval()
                dino_s = AutoModel.from_pretrained(str(ROOT / "models/dinov2-small"), use_safetensors=True, dtype=torch.bfloat16).to(dev).eval()
            paths = [x["path"] for x in suites_items[snm]]
            d_b = extract_d3_and_restrav_for_paths(paths, cur_p, clip_vis, dino_l, dino_s, dev, bs=16, workers=20)
        rsv_oc_scores[snm] = _cal_to_zero_thr(rsv_cal_oc, _eval_rsv_oc(d_b["restrav_f21"]))
        rsv_tf_scores[snm] = _cal_to_zero_thr(rsv_cal_tf, d_b["restrav_f21"][:, 17].astype(np.float64))
        d3_dino_scores[snm] = _cal_to_zero_thr(d3_cal_dino, d_b["d3_dino_cos"].astype(np.float64))
        d3_clip_scores[snm] = _cal_to_zero_thr(d3_cal_clip, d_b["d3_clip_cos"].astype(np.float64))
    del clip_vis, dino_l, dino_s
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Official AVAD (CVPR'23 Real-Only)
    print("\n=== [Baseline Group C] Official AVAD (CVPR'23 Real-Only) ===", flush=True)
    avad_cal = np.load(v2_ext_cache / "avad_real_cal.npz")["score"].astype(np.float64)
    avad_bundle = None
    avad_scores = {}
    for snm, _, _, _ in suites_cfg:
        leg_p = (v2_ext_cache / f"avad_{legacy_sk_map[snm]}.npz") if snm in legacy_sk_map else None
        if leg_p is not None and leg_p.exists():
            raw_av = np.load(leg_p)["score"].astype(np.float64)
        else:
            if avad_bundle is None:
                avad_bundle = load_official_avad(device=str(dev))
            sync_net, dist_reg, mel_fb, hann_win = avad_bundle
            paths = [x["path"] for x in suites_items[snm]]
            raw_av = extract_avad_split(snm, paths, CACHE_P3, sync_net, dist_reg, mel_fb, hann_win, device=str(dev)).astype(np.float64)
        avad_scores[snm] = _cal_to_zero_thr(avad_cal, raw_av)
    del avad_bundle
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Official Supervised References: DeMamba & Open-AVFF
    print("\n=== [Baseline Group D] Official DeMamba & Open-AVFF (Supervised References) ===", flush=True)
    dm_cal = np.load(v2_ext_cache / "demamba_real_cal.npz")["logit"].astype(np.float64)
    dm_model = None
    dm_cal_scores, dm_raw_scores = {}, {}
    for snm, _, _, _ in suites_cfg:
        leg_p = (v2_ext_cache / f"demamba_{legacy_sk_map[snm]}.npz") if snm in legacy_sk_map else None
        if leg_p is not None and leg_p.exists():
            z_dm = np.load(leg_p)
            lg, pr = z_dm["logit"], z_dm["prob"]
        else:
            if dm_model is None:
                dm_model = load_official_demamba(device=str(dev))
            paths = [x["path"] for x in suites_items[snm]]
            lg, pr = extract_demamba_split(snm, paths, CACHE_P3, dm_model, device=str(dev), batch_size=32)
        dm_raw_scores[snm] = pr.astype(np.float64) - 0.5
        dm_cal_scores[snm] = _cal_to_zero_thr(dm_cal, lg.astype(np.float64))
    del dm_model
    gc.collect()
    torch.cuda.empty_cache()

    for k in list(sys.modules.keys()):
        if k == "timm" or k.startswith("timm."):
            del sys.modules[k]
    oav_cal = np.load(v2_ext_cache / "openavff_real_cal.npz")["logits"][:, 0].astype(np.float64)
    oav_model = None
    oav_cal_scores, oav_raw_scores = {}, {}
    for snm, _, _, _ in suites_cfg:
        leg_p = (v2_ext_cache / f"openavff_{legacy_sk_map[snm]}.npz") if snm in legacy_sk_map else None
        if leg_p is not None and leg_p.exists():
            z_oa = np.load(leg_p)
            lg0, pr0 = z_oa["logits"][:, 0], z_oa["probs"][:, 0]
        else:
            if oav_model is None:
                oav_model = load_official_openavff(device=str(dev))
            paths = [x["path"] for x in suites_items[snm]]
            lg, pr = extract_openavff_split(snm, paths, CACHE_P3, oav_model, device=str(dev), batch_size=32)
            lg0, pr0 = lg[:, 0], pr[:, 0]
        oav_raw_scores[snm] = pr0.astype(np.float64) - 0.5
        oav_cal_scores[snm] = _cal_to_zero_thr(oav_cal, lg0.astype(np.float64))
    del oav_model
    gc.collect()
    torch.cuda.empty_cache()

    # 7. Assemble Complete Report & Print Tables!
    full_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "verified_main_model_sha256": sha_main,
        "verified_streaming_v2_sha256": sha_sv2,
        "tier1_streaming_evaluation": tier1_streaming_rep,
        "suites": {},
    }

    for snm, tier, _, is_t1 in suites_cfg:
        items = suites_items[snm]
        y = np.array([int(x["label"]) for x in items], dtype=np.int64)
        pair_ids = np.array([x["pair_id"] for x in items]) if ("pair_id" in items[0]) else (
            np.array([x["speaker_id"] for x in items]) if ("speaker_id" in items[0]) else None
        )

        detectors = {
            "Unified_MCTF_v2": (mctf_scores_by_suite[snm]["Unified_MCTF_v2"], THR_ALPHA_10),
            "Abl_Head1_CausalOnly": (mctf_scores_by_suite[snm]["Abl_Head1_CausalOnly"], THR_ALPHA_10),
            "Abl_Head2_SchurOnly": (mctf_scores_by_suite[snm]["Abl_Head2_SchurOnly"], THR_ALPHA_10),
            "Abl_1D_Loc_Only": (mctf_scores_by_suite[snm]["Abl_1D_Loc_Only"], THR_ALPHA_10),
            "SP_CTF_v2_NonCausal_6Enc": (spv2_scores[snm], None),
            "Mondrian_AVH_Align_25Hz": (mavh_scores[snm], None),
            "Mondrian_CLIP_CLAP": (mcc_scores[snm], None),
            "Official_ReStraV_OC21D": (rsv_oc_scores[snm], None),
            "Official_ReStraV_TFCurv": (rsv_tf_scores[snm], None),
            "Official_D3_DINOv2L": (d3_dino_scores[snm], None),
            "Official_D3_CLIP16": (d3_clip_scores[snm], None),
            "Official_AVAD": (avad_scores[snm], None),
            "Official_DeMamba_Cal95": (dm_cal_scores[snm], None),
            "Official_DeMamba_Raw05": (dm_raw_scores[snm], None),
            "Official_OpenAVFF_Cal95": (oav_cal_scores[snm], None),
            "Official_OpenAVFF_Raw05": (oav_raw_scores[snm], None),
        }

        det_metrics = {}
        print(f"\n>>> [{tier}] {snm} (N={len(y)}, Paired={pair_ids is not None})")
        print(f"{'Detector':28s} | {'AUROC [95% CI]':>22s} | {'FPR@5%':>7s} {'TPR@5%':>7s} | {'TPR@Emp5%':>9s} {'TPR@Emp10%':>10s}", flush=True)
        print("-" * 98, flush=True)
        for dnm, (sc_v, t10) in detectors.items():
            m = compute_suite_metrics(y, sc_v, thr5=0.0, thr10=t10, pair_ids=pair_ids)
            det_metrics[dnm] = m
            ci_s = f"[{m['auroc_ci95'][0]:5.1f},{m['auroc_ci95'][1]:5.1f}]"
            print(
                f"{dnm:28s} | {m['auroc']:5.2f} {ci_s:>16s} | {m['fpr_at_alpha05']:6.2f}% {m['tpr_at_alpha05']:6.2f}% | "
                f"{m['tpr_at_emp_fpr05']:8.2f}% {m['tpr_at_emp_fpr10']:9.2f}%",
                flush=True,
            )

        # Paired differences vs `Unified_MCTF_v2`!
        s_main = mctf_scores_by_suite[snm]["Unified_MCTF_v2"]
        paired_vs_main = {
            "FlowGain_vs_Head2Only": paired_auc_diff_ci(y, s_main, mctf_scores_by_suite[snm]["Abl_Head2_SchurOnly"], pair_ids=pair_ids),
            "vs_Mondrian_AVH_Align": paired_auc_diff_ci(y, s_main, mavh_scores[snm], pair_ids=pair_ids),
            "vs_ReStraV_OC21D": paired_auc_diff_ci(y, s_main, rsv_oc_scores[snm], pair_ids=pair_ids),
            "vs_D3_DINOv2L": paired_auc_diff_ci(y, s_main, d3_dino_scores[snm], pair_ids=pair_ids),
            "vs_AVAD": paired_auc_diff_ci(y, s_main, avad_scores[snm], pair_ids=pair_ids),
            "vs_OpenAVFF": paired_auc_diff_ci(y, s_main, oav_cal_scores[snm], pair_ids=pair_ids),
        }
        print(f"  [{snm} Paired Flow Gain (Full - H2Only)] {paired_vs_main['FlowGain_vs_Head2Only']}", flush=True)

        # Per-subgroup / per-generator breakdown if available
        subgroups = {}
        grp_key = "regime" if ("regime" in items[0]) else ("generator" if ("generator" in items[0]) else ("source" if ("source" in items[0]) else None))
        if grp_key is not None:
            if grp_key == "regime":
                for rg in sorted(set(str(x["regime"]) for x in items)):
                    mk = np.array([str(x["regime"]) == rg for x in items])
                    if (y[mk] == 0).any() and (y[mk] == 1).any():
                        subgroups[rg] = {
                            "Unified_MCTF_v2": round(auc_np(s_main[mk & (y == 0)], s_main[mk & (y == 1)]), 2),
                            "Abl_Head1_CausalOnly": round(auc_np(mctf_scores_by_suite[snm]["Abl_Head1_CausalOnly"][mk & (y == 0)], mctf_scores_by_suite[snm]["Abl_Head1_CausalOnly"][mk & (y == 1)]), 2),
                            "Abl_Head2_SchurOnly": round(auc_np(mctf_scores_by_suite[snm]["Abl_Head2_SchurOnly"][mk & (y == 0)], mctf_scores_by_suite[snm]["Abl_Head2_SchurOnly"][mk & (y == 1)]), 2),
                            "ReStraV_OC21D": round(auc_np(rsv_oc_scores[snm][mk & (y == 0)], rsv_oc_scores[snm][mk & (y == 1)]), 2),
                            "OpenAVFF": round(auc_np(oav_cal_scores[snm][mk & (y == 0)], oav_cal_scores[snm][mk & (y == 1)]), 2),
                        }
            else:
                r_mask = y == 0
                for gv in sorted(set(str(x[grp_key]) for x in items if int(x["label"]) == 1)):
                    f_mask = (y == 1) & np.array([str(x[grp_key]) == gv for x in items])
                    if f_mask.sum() >= 5:
                        subgroups[gv] = {
                            "n_fakes": int(f_mask.sum()),
                            "Unified_MCTF_v2": round(auc_np(s_main[r_mask], s_main[f_mask]), 2),
                            "ReStraV_OC21D": round(auc_np(rsv_oc_scores[snm][r_mask], rsv_oc_scores[snm][f_mask]), 2),
                        }

        full_report["suites"][snm] = {
            "tier": tier,
            "n_total": int(len(y)),
            "n_reals": int((y == 0).sum()),
            "n_fakes": int((y == 1).sum()),
            "detectors": det_metrics,
            "paired_bootstrap_vs_unified_mctf_v2": paired_vs_main,
            "subgroup_breakdown": subgroups,
        }

    full_report["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    OUT_JSON.write_text(json.dumps(full_report, indent=2))
    print(f"\n=== [PHASE 3 STEP C2 COMPLETE in {full_report['elapsed_min']:.2f} min] Saved -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()

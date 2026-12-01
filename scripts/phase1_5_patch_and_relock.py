#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1.5v2 Surgical Patch & Final Gate 1 Re-Lock:
  1. Applies strictly causal missing-face canonicalization (`apply_causal_missing_face_mask`) in-place
     to ALL 54 cached causal `.pt` packs (14 real shards + 40 eval packs; ZERO video re-extraction!).
  2. Retrains ONLY `AO` (`12.5Hz <- 8.0Hz`) with the zero-leak causal `null_cross` token at column 0
     (fixes the 45 ms step-0 future key leak; verifies EXACT `0.000000` perturbation when `x_ao[:, 0]` changes!).
     `VO / MF / AF` weights load strictly with `strict=True` (zero leakage verified; `MF / AF` re-evaluated on masked packs).
  3. Re-fits Head 2 (20 `UnifiedSchurResidualFlow`s) + `MacroScenePropensity` on the masked packs.
  4. Runs UNCONFOUNDED calibration ablation (`lam_ctx=1.0 vs 0.0` at FIXED `w_wild_in_face=0.30`!) +
     matched symmetric `T23 (real100 vs ka80)` with 10,000 stratified paired bootstrap CIs & threshold TPR/FPR.
  5. Saves finalized v2 checkpoint (`unified_mctf_p15_final_model.pt`), streaming stats cache, and JSON report!
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import g_face_gate
from causal_av_jepa.unified_mctf_causal import (
    PUBLISHED_LOOKAHEAD_SEC,
    StrictCausalCholeskyRQSFlow,
    StrictCausalFlowConfig,
    apply_causal_missing_face_mask,
    eval_strict_causal_flow_stats,
    train_strict_causal_flow,
)
from scripts.phase1_ablate_dualhead_and_flows import (
    auc_np,
    paired_bootstrap_ci,
    paired_bootstrap_diff_ci,
)
from scripts.phase1_5b_schur_kinematics_and_tailcal import (
    eval_schur_v15b,
    extract_causal_reps_v15b,
    fit_schur_v15b,
)
from scripts.phase1_5_final_lock_and_verify import (
    FACE_SPEC_FULL,
    FACE_SPEC_H1,
    FACE_SPEC_H2,
    OPEN_SPEC_FULL,
    OPEN_SPEC_H1,
    OPEN_SPEC_H2,
    Loc2DPanFreeCalibrator,
    MacroScenePropensity,
)
from scripts.phase1c_train_and_verify_gate1 import (
    CausalRegimeSubspaces,
    load_causal_eval_packs,
    load_causal_real_shards,
)
from scripts.stage1_train_and_eval_mctf import subset_np_pack
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map, sha256_file


def patch_all_54_causal_packs_inplace() -> Dict[str, int]:
    """Apply `apply_causal_missing_face_mask` cleanly to all 14 real shards + 40 eval packs."""
    shard_dir = ROOT / "checkpoints/unified_mctf_p1/causal_real_shards"
    eval_dir = ROOT / "checkpoints/unified_mctf_p1/causal_eval_cache"
    files = sorted(shard_dir.glob("real_shard_*.pt")) + sorted(eval_dir.glob("causal_eval_*.pt"))
    assert len(files) == 54, f"Expected 54 causal packs, found {len(files)}"
    n_modified_clips = 0
    for p in files:
        pk = torch.load(p, map_location="cpu", weights_only=False)
        hf12 = np.asarray(pk["has_face_12hz"], dtype=bool)
        # Count clips that had non-zero mouth norm on missing-face frames
        before_nz = int(np.any((~hf12) & (np.linalg.norm(pk["mouth_12hz"].astype(np.float32), axis=-1) > 1e-4), axis=1).sum())
        n_modified_clips += before_nz
        pk = apply_causal_missing_face_mask(pk)
        pk["missing_face_canonicalized"] = True
        tmp = p.with_suffix(".pt.tmp")
        torch.save(pk, tmp)
        os.replace(tmp, p)
    return {"total_packs": len(files), "clips_cleaned": n_modified_clips}


def stratified_matched_t23_bootstrap(
    r_clean: np.ndarray, f_clean: np.ndarray,
    r_pert: np.ndarray, f_pert: np.ndarray,
    n_boot: int = 10000, seed: int = 2027,
) -> Dict:
    """Exact stratified paired bootstrap over `real100` (50+50 two sources) and `ka80` (80 fakes)."""
    rng = np.random.default_rng(seed)
    auc_c = auc_np(r_clean, f_clean)
    auc_p = auc_np(r_pert, f_pert)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ir1 = rng.integers(0, 50, size=50)
        ir2 = rng.integers(50, 100, size=50)
        ir = np.concatenate([ir1, ir2])
        iff = rng.integers(0, len(f_clean), size=len(f_clean))
        diffs[b] = auc_np(r_clean[ir], f_clean[iff]) - auc_np(r_pert[ir], f_pert[iff])
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "auc_clean": round(auc_c, 2),
        "auc_pert": round(auc_p, 2),
        "drop_mean": round(auc_c - auc_p, 2),
        "drop_ci95": [round(lo, 2), round(hi, 2)],
        "real_fpr_clean": f"{int((r_clean > 0).sum())}/{len(r_clean)}",
        "fake_tpr_clean": f"{int((f_clean > 0).sum())}/{len(f_clean)}",
        "real_fpr_pert": f"{int((r_pert > 0).sum())}/{len(r_pert)}",
        "fake_tpr_pert": f"{int((f_pert > 0).sum())}/{len(f_pert)}",
    }


def verify_ao_step0_zero_leak(fl_ao: StrictCausalCholeskyRQSFlow, dev: torch.device) -> Dict[str, float]:
    """Explicitly perturb `x_ao[:, 0]` (`0.125s`) and assert EXACT `0.000000` change in step 0 (`0.080s`)!"""
    fl_ao = fl_ao.to(dev).eval()
    torch.manual_seed(0)
    y = torch.randn(4, fl_ao.cfg.t_target, fl_ao.cfg.d_target, device=dev)
    x = torch.randn(4, fl_ao.cfg.t_cross, fl_ao.cfg.d_cross, device=dev)
    c = torch.randn(4, fl_ao.cfg.t_target, fl_ao.cfg.d_cond, device=dev)
    x_mut = x.clone()
    x_mut[:, 0, :] += 10.0  # Massive perturbation to 0.125s visual key!

    # Also verify cross_mask real keys mathematically
    allowed_real = ~fl_ao.cross_mask[:, 1:]
    ii, jj = torch.where(allowed_real)
    max_future_sec = float((fl_ao.tau_x[jj] - fl_ao.tau_y[ii]).max().item()) if len(ii) > 0 else 0.0
    assert max_future_sec <= 1e-6, f"AO mask leaked future key by {max_future_sec}s!"

    with torch.no_grad():
        u1, ll1 = fl_ao.forward_branch(y, x, c, "ar")
        u2, ll2 = fl_ao.forward_branch(y, x_mut, c, "ar")
        uc1, llc1 = fl_ao.forward_branch(y, x, c, "cross")
        uc2, llc2 = fl_ao.forward_branch(y, x_mut, c, "cross")

    du_ar = float((u1[:, 0] - u2[:, 0]).abs().max().item())
    dll_ar = float((ll1[:, 0] - ll2[:, 0]).abs().max().item())
    du_cr = float((uc1[:, 0] - uc2[:, 0]).abs().max().item())
    dll_cr = float((llc1[:, 0] - llc2[:, 0]).abs().max().item())
    # Sanity check: step 1 (`0.160s >= 0.125s`) SHOULD see x[:, 0]!
    du_step1 = float((u1[:, 1] - u2[:, 1]).abs().max().item())
    assert du_ar == 0.0 and dll_ar == 0.0 and du_cr == 0.0 and dll_cr == 0.0, (
        f"AO step 0 leaked future visual key: du_ar={du_ar}, dll_ar={dll_ar}, du_cr={du_cr}, dll_cr={dll_cr}"
    )
    assert du_step1 > 1e-4, f"AO step 1 failed to use causal visual key ({du_step1})!"
    fl_ao.cpu()
    return {
        "max_future_key_sec": max_future_sec,
        "step0_ar_du": du_ar,
        "step0_ar_dll": dll_ar,
        "step0_cross_du": du_cr,
        "step0_cross_dll": dll_cr,
        "step1_causal_du_sanity": round(du_step1, 5),
    }


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== [Phase 1.5v2 Patch & Re-Lock] Zero-Leak AO + Canonical Missing-Face + Unconfounded Ablation ===", flush=True)

    # 1. Patch all 54 cached causal packs in-place (ZERO re-extraction!)
    t_p = time.time()
    patch_info = patch_all_54_causal_packs_inplace()
    print(f"  [Patch1] Canonicalized missing-face frames across {patch_info['total_packs']} packs "
          f"({patch_info['clips_cleaned']} clips cleaned) in {time.time() - t_p:.1f}s!", flush=True)

    # 2. Load cleanly masked shards & eval packs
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
    src_fit_full = srcs[idx_fit_all]
    pk_val = subset_np_pack(pk_real, idx_val)
    pk_std = subset_np_pack(pk_real, idx_std)
    pk_cnf = subset_np_pack(pk_real, idx_cnf)
    src_val, src_std, src_cnf = srcs[idx_val], srcs[idx_std], srcs[idx_cnf]
    del pk_real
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
    sameid_manifest = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())

    # Verify MVAD missing-face norm is now identically 0.0!
    mv_pk = eval_packs["mvad1616"]
    mv_no_f = ~mv_pk["has_face_12hz"]
    mv_max_nf_norm = float(np.linalg.norm(mv_pk["mouth_12hz"].astype(np.float32), axis=-1)[mv_no_f].max()) if mv_no_f.any() else 0.0
    assert mv_max_nf_norm == 0.0, f"MVAD still had non-zero missing-face norm: {mv_max_nf_norm}"
    print(f"  [Verify1] MVAD max mouth_12hz norm on missing-face frames = {mv_max_nf_norm:.6f} (EXACT 0.0!)", flush=True)

    # 3. Reload locked subspace + VO/MF/AF weights, and RETRAIN ONLY AO with zero-leak null_cross mask!
    old_ckpt = torch.load(ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt", map_location="cpu", weights_only=False)
    sub = CausalRegimeSubspaces()
    sub.st = old_ckpt["subspace"]
    h1_cfgs = {k: StrictCausalFlowConfig(**v) for k, v in old_ckpt["h1_cfgs"].items()}
    h1_flows = {}
    for k in ("vo", "mf", "af"):
        fl = StrictCausalCholeskyRQSFlow(h1_cfgs[k])
        fl.load_state_dict(old_ckpt["h1_sds"][k], strict=True)
        h1_flows[k] = fl.cpu().eval()

    gf_fit = g_face_gate(pk_fit_full, border_aware=False)
    gf_val = g_face_gate(pk_val, border_aware=False)
    op_tr, fc_tr = gf_fit < 0.50, gf_fit >= 0.45
    op_va, fc_va = gf_val < 0.50, gf_val >= 0.45

    print("  [Patch2] Retraining ONLY `AO` flow with strict zero-leak `null_cross` token...", flush=True)
    td_tr = sub.transform_all(pk_fit_full)
    td_va = sub.transform_all(pk_val)
    fl_ao, ao_log = train_strict_causal_flow(
        td_tr["y_ao"][op_tr], td_tr["x_ao"][op_tr], td_tr["c_12"][op_tr],
        td_va["y_ao"][op_va], td_va["x_ao"][op_va], td_va["c_12"][op_va],
        h1_cfgs["ao"], dev, label="Full_22.7k_v2:AO",
    )
    h1_flows["ao"] = fl_ao.cpu().eval()
    del td_tr, td_va
    gc.collect()

    ao_leak_check = verify_ao_step0_zero_leak(h1_flows["ao"], dev)
    print(f"  [Verify2] Locked AO step-0 perturbation audit: {ao_leak_check}", flush=True)

    # Re-extract Head 1 stats cleanly across ALL 4 flows (with per-step arrays for streaming Phase 2!)
    def _ext_h1(pk: Dict[str, np.ndarray], ret_steps: bool = False) -> Dict[str, np.ndarray]:
        td = sub.transform_all(pk)
        st = {}
        for key, pref, ck in (("vo", "VO", "c_8"), ("ao", "AO", "c_12"), ("mf", "MF", "c_12"), ("af", "AF", "c_12")):
            fl = h1_flows[key].to(dev).eval()
            st.update(eval_strict_causal_flow_stats(fl, td[f"y_{key}"], td[f"x_{key}"], td[ck], dev, pref, bs=256, return_per_step=ret_steps))
            fl.cpu()
        return st

    print("  [Patch3] Extracting Head 1 v2 strictly causal stats (incl. per-step streaming arrays)...", flush=True)
    h1_val = _ext_h1(pk_val, ret_steps=True)
    h1_std = _ext_h1(pk_std, ret_steps=True)
    h1_cnf = _ext_h1(pk_cnf, ret_steps=True)
    stream_keys = {"mvad1616", "mavos1000", "lavdf640", "sameid300", "cfg_ditto_real24", "cfg_ditto_2.0", "cfg_ditto_7.0"}
    h1_ev = {nm: _ext_h1(pk, ret_steps=(nm in stream_keys)) for nm, pk in all_pks.items()}

    # 4. Re-fit Head 2 (20 UnifiedSchurResidualFlows) + MacroScenePropensity on canonical masked packs
    print("  [Patch4] Refitting Head 2 (20 UnifiedSchurResidualFlows) on canonical masked packs...", flush=True)
    R_fit = extract_causal_reps_v15b(pk_fit_full)
    R_val = extract_causal_reps_v15b(pk_val)
    R_std = extract_causal_reps_v15b(pk_std)
    R_cnf = extract_causal_reps_v15b(pk_cnf)
    R_ev = {nm: extract_causal_reps_v15b(pk) for nm, pk in all_pks.items()}

    prop_full = MacroScenePropensity(k_pca=32, reg=0.05).fit(pk_fit_full, src_fit_full)
    del pk_fit_full
    gc.collect()

    schur = fit_schur_v15b(R_fit, R_val, fc_tr, fc_va, dev)
    del R_fit
    gc.collect()
    h2_val = eval_schur_v15b(schur, R_val, dev)
    h2_std = eval_schur_v15b(schur, R_std, dev)
    h2_cnf = eval_schur_v15b(schur, R_cnf, dev)
    h2_ev = {nm: eval_schur_v15b(schur, R_ev[nm], dev) for nm in all_pks}

    u_val, u_std, u_cnf = prop_full.transform(pk_val), prop_full.transform(pk_std), prop_full.transform(pk_cnf)
    u_ev = {nm: prop_full.transform(pk) for nm, pk in all_pks.items()}

    st_val, st_std, st_cnf = {**h1_val, **h2_val}, {**h1_std, **h2_std}, {**h1_cnf, **h2_cnf}
    st_ev = {nm: {**h1_ev[nm], **h2_ev[nm]} for nm in all_pks}

    # 5. Unconfounded Ablation + Matched Symmetric T23 Bootstrap!
    r_by = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 0}
    f_by = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 1}
    ir_all = np.array([r_by[s] for s in sorted(r_by)])
    if_all = np.array([f_by[s] for s in sorted(r_by)])
    ir_dit = np.array([r_by[s] for s in sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Ditto"])])
    if_dit = np.array([f_by[s] for s in sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Ditto"])])
    ir_son = np.array([r_by[s] for s in sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Sonic"])])
    if_son = np.array([f_by[s] for s in sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Sonic"])])

    variants = [
        ("Unified_MCTF_Final",    OPEN_SPEC_FULL, FACE_SPEC_FULL, 1.0, 0.30),
        ("Abl_1D_Loc_MatchedW30", OPEN_SPEC_FULL, FACE_SPEC_FULL, 0.0, 0.30),  # Exact matched source weight!
        ("Abl_1D_Loc_W20",        OPEN_SPEC_FULL, FACE_SPEC_FULL, 0.0, 0.20),
        ("Abl_Head2_SchurOnly",   OPEN_SPEC_H2,   FACE_SPEC_H2,   1.0, 0.30),
        ("Abl_Head1_CausalOnly",  OPEN_SPEC_H1,   FACE_SPEC_H1,   1.0, 0.30),
    ]

    print(
        f"\n>>> [Full_22.7k v2 ZERO-LEAK] Unconfounded Gate 1 Verification Table\n"
        f"{'Variant':24s} | {'Avg9':>5s} {'AvgH':>5s} {'MnF':>4s} {'MxF':>4s} | "
        f"{'MVAD':>5s} {'MVFR':>5s} {'CRF':>5s} {'Fav':>5s} {'HomF':>5s} {'MAV':>5s} {'Echo':>5s} {'UgVu':>5s} {'VgVu':>5s} {'LipA':>5s} | "
        f"{'SID':>5s} {'Dit75':>5s} {'Son75':>5s} {'FPR/TPR':>10s} | {'Dit24':>5s} {'Son12':>5s} {'Wan12':>5s} | {'T23d':>5s}",
        flush=True,
    )
    print("-" * 184, flush=True)

    rep_vars, sid_scores = {}, {}
    primary_cal = None
    matched_t23_primary = None

    for vnm, osp, fsp, lam, wwf in variants:
        obj = Loc2DPanFreeCalibrator(w_wild_in_face=wwf, w_celeb_rel=0.45, face_bw=0.35, lam_ctx=lam, kappa=1.5)
        cal = obj.fit_2d(osp, fsp, st_val, pk_val, u_val, src_val, st_std, pk_std, u_std, src_std, st_cnf, pk_cnf, u_cnf, src_cnf)
        if vnm == "Unified_MCTF_Final":
            primary_cal = cal

        sc_dev = {ek: obj.score_2d(st_ev[ek], eval_packs[ek], u_ev[ek], cal)["score"] for ek in eval_packs}
        dv = evaluate_score_map(sc_dev, meta)

        sc_wan = {s: obj.score_2d(st_ev[f"wan22_{s}"], extra_packs[f"wan22_{s}"], u_ev[f"wan22_{s}"], cal)["score"] for s in wan_subs}
        w_cfg = {f"{c:.1f}": round(auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]), 2) for c in wan_cfgs}
        wm = round(float(np.mean(list(w_cfg.values()))), 2)

        ss = obj.score_2d(st_ev["sameid300"], extra_packs["sameid300"], u_ev["sameid300"], cal)["score"]
        sid_scores[vnm] = ss
        sa, slo, shi = paired_bootstrap_ci(ss[ir_all], ss[if_all])
        sd, sson = round(auc_np(ss[ir_dit], ss[if_dit]), 2), round(auc_np(ss[ir_son], ss[if_son]), 2)
        sfpr, stpr = round(float((ss[ir_all] > 0).mean() * 100.0), 1), round(float((ss[if_all] > 0).mean() * 100.0), 1)

        t23_out = {}
        for mode_t in ("stab", "raw"):
            sc_t = {s: obj.score_2d(st_ev[f"t23_{mode_t}_{s}"], extra_packs[f"t23_{mode_t}_{s}"], u_ev[f"t23_{mode_t}_{s}"], cal)["score"]
                    for s in ("ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d")}
            t23_out[mode_t] = {
                "tv300_vs_ka80_clean": round(auc_np(sc_dev["tv_test300"], sc_t["ka80_clean"]), 2),
                "tv300_vs_ka80_pan2d": round(auc_np(sc_dev["tv_test300"], sc_t["ka80_pan2d"]), 2),
                "tv300_vs_ka80_dibr3d": round(auc_np(sc_dev["tv_test300"], sc_t["ka80_dibr3d"]), 2),
                "matched_real100_vs_ka80_pan2d": stratified_matched_t23_bootstrap(
                    sc_t["real100_clean"], sc_t["ka80_clean"], sc_t["real100_pan2d"], sc_t["ka80_pan2d"]
                ),
                "matched_real100_vs_ka80_dibr3d": stratified_matched_t23_bootstrap(
                    sc_t["real100_clean"], sc_t["ka80_clean"], sc_t["real100_dibr3d"], sc_t["ka80_dibr3d"]
                ),
                "tv300_vs_tv50_280px": round(auc_np(sc_dev["tv_test300"], sc_t["real100_clean"][50:]), 2),
            }
            if vnm == "Unified_MCTF_Final" and mode_t == "stab":
                matched_t23_primary = t23_out["stab"]
        td = max(
            t23_out["stab"]["tv300_vs_ka80_clean"] - t23_out["stab"]["tv300_vs_ka80_pan2d"],
            t23_out["stab"]["tv300_vs_ka80_clean"] - t23_out["stab"]["tv300_vs_ka80_dibr3d"],
        )

        rep_vars[vnm] = {
            "dev": dv,
            "wan22": {"CFG": w_cfg, "Mean": wm},
            "sameid300": {"overall": sa, "ci": [slo, shi], "ditto75": sd, "sonic75": sson, "fpr": sfpr, "tpr": stpr},
            "t23": t23_out,
            "t23_stab_max_drop": round(td, 2),
        }
        print(
            f"{vnm:24s} | {dv['Avg9_SPv2']:5.2f} {dv['Avg9_Humo']:5.2f} {dv['MeanFPR']:4.2f} {dv['MaxFPR']:4.2f} | "
            f"{dv['MVAD_All']:5.1f} {dv['MVAD_F-R']:5.1f} {dv['CRF23_All']:5.1f} {dv['FakeAV_All']:5.1f} {dv['Homol_TV_FR']:5.1f} {dv['MAVOS_All']:5.1f} {dv['MAVOS_EchoMimic']:5.1f} {dv['Unseen26_UgVu']:5.1f} {dv['Unseen26_VgVu']:5.1f} {dv['LipSyncA_All']:5.1f} | "
            f"{sa:5.1f} {sd:5.1f} {sson:5.1f} {sfpr:4.1f}/{stpr:4.1f}% | {dv['Ditto_Mean']:5.1f} {dv['Sonic_Mean']:5.1f} {wm:5.1f} | {td:+5.2f}",
            flush=True,
        )

    rep_vars["Abl_NLLOnly_MF"] = {
        "dev": evaluate_score_map({ek: h1_ev[ek]["MF_nll_ar"] for ek in eval_packs}, meta),
        "wan22": {f"{c:.1f}": round(auc_np(h1_ev["wan22_real_matched"]["MF_nll_ar"], h1_ev[f"wan22_cfg_{c:.1f}"]["MF_nll_ar"]), 2) for c in wan_cfgs},
    }

    sa_f, sb_f = sid_scores["Unified_MCTF_Final"], sid_scores["Abl_Head2_SchurOnly"]
    boot_gain = {
        "overall": paired_bootstrap_diff_ci(sa_f[ir_all], sa_f[if_all], sb_f[ir_all], sb_f[if_all]),
        "ditto75": paired_bootstrap_diff_ci(sa_f[ir_dit], sa_f[if_dit], sb_f[ir_dit], sb_f[if_dit]),
        "sonic75": paired_bootstrap_diff_ci(sa_f[ir_son], sa_f[if_son], sb_f[ir_son], sb_f[if_son]),
    }

    pk_spoof = dict(eval_packs["mvad1616"])
    pk_spoof["scene_border"] = pk_spoof["scene_border"].copy()
    pk_spoof["scene_border"][:, 1::2] = -pk_spoof["scene_border"][:, 1::2]
    g_drift = float(np.max(np.abs(g_face_gate(pk_spoof, False) - g_face_gate(eval_packs["mvad1616"], False))))
    u_drift = float(np.max(np.abs(prop_full.transform(pk_spoof) - prop_full.transform(eval_packs["mvad1616"]))))

    print(f"  [Full_22.7k v2] 7-Domain FPRs: {rep_vars['Unified_MCTF_Final']['dev']['FPRs']}", flush=True)
    print(f"  [Full_22.7k v2] SameID-300 Flow Gain (Final - H2Only): {boot_gain}", flush=True)
    print(f"  [Full_22.7k v2] Matched Symmetric T23 (real100 vs ka80): Pan2D={matched_t23_primary['matched_real100_vs_ka80_pan2d']} | DIBR3D={matched_t23_primary['matched_real100_vs_ka80_dibr3d']}", flush=True)
    print(f"  [Full_22.7k v2] +0.8v Velocity-Spoof Drift: g_face={g_drift:.6f}, u_ctx={u_drift:.6f}", flush=True)

    # 6. Save finalized v2 self-contained checkpoint & streaming cache
    ck_final = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
    torch.save(
        {
            "version": "unified_mctf_p15_final_causal_v2_zeroleak",
            "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
            "subspace": sub.st,
            "h1_cfgs": {k: asdict(v) for k, v in h1_cfgs.items()},
            "h1_sds": {k: v.state_dict() for k, v in h1_flows.items()},
            "schur_v15b_st": {k: v.st for k, v in schur.items()},
            "schur_v15b_sds": {k: (v.flow_head.state_dict() if v.flow_head is not None else None) for k, v in schur.items()},
            "macro_propensity_st": prop_full.st,
            "cal": primary_cal,
        },
        ck_final,
    )
    ck_sha = sha256_file(ck_final)

    st_final = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_streaming_cache.pt"
    torch.save(
        {
            "version": "unified_mctf_p15_final_causal_v2_zeroleak",
            "h1_val": h1_val, "h1_std": h1_std, "h1_cnf": h1_cnf, "h1_ev": h1_ev,
            "h2_val": h2_val, "h2_std": h2_std, "h2_cnf": h2_cnf, "h2_ev": h2_ev,
            "u_val": u_val, "u_std": u_std, "u_cnf": u_cnf, "u_ev": u_ev,
            "src_val": src_val, "src_std": src_std, "src_cnf": src_cnf,
            "pk_val_meta": {k: pk_val[k] for k in ("has_face", "far", "fdr", "has_face_12hz", "far_12hz", "fdr_12hz")},
            "pk_std_meta": {k: pk_std[k] for k in ("has_face", "far", "fdr", "has_face_12hz", "far_12hz", "fdr_12hz")},
            "pk_cnf_meta": {k: pk_cnf[k] for k in ("has_face", "far", "fdr", "has_face_12hz", "far_12hz", "fdr_12hz")},
            "macro_propensity_st": prop_full.st,
            "cal": primary_cal,
        },
        st_final,
    )

    # Preserve existing 5k record alongside full v2 record
    prev_rep_p = ROOT / "results/unified_mctf_p1/phase1_5_final_gate1_report.json"
    prev_5k = json.loads(prev_rep_p.read_text()).get("scale_5k") if prev_rep_p.exists() else None
    out_p = ROOT / "results/unified_mctf_p1/phase1_5_final_gate1_report.json"
    out_p.write_text(
        json.dumps(
            {
                "version": "unified_mctf_p15_final_causal_v2_zeroleak",
                "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
                "checkpoint_path": str(ck_final),
                "checkpoint_sha256": ck_sha,
                "streaming_cache_path": str(st_final),
                "missing_face_patch_info": patch_info,
                "ao_step0_zero_leak_audit": ao_leak_check,
                "ao_retrain_log": ao_log,
                "scale_full": {
                    "tag": "Full_22.7k_v2",
                    "prop_n_wild": prop_full.st["n_wild"],
                    "prop_n_port": prop_full.st["n_port"],
                    "sameid_flow_gain_bootstrap": boot_gain,
                    "velocity_spoof_g_drift": g_drift,
                    "velocity_spoof_uctx_drift": u_drift,
                    "variants": rep_vars,
                },
                "scale_5k_prev": prev_5k,
                "total_elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED v2] Model: {ck_final} (SHA={ck_sha[:16]}...) | Cache: {st_final} | Report: {out_p} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

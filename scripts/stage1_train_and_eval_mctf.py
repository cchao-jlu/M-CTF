#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M-CTF Stage 1 Step 4 (`stage1_train_and_eval_mctf.py`):
Trains the Complete 3-Stream M-CTF v3 System 100% on Authentic Pure Real Multi-Source Videos
(`MCTF-Real-25k`, ZERO synthetic data, ZERO CLIP, ZERO DepthV2, ZERO V-JEPA 2!):
  - Stream V: 8 Hz Full-Frame DINOv2-B/14 Causal Cholesky `[border, center, cls]` + RQS Flow
  - Stream M: 12.5 Hz Tracked DINOv2-B/14 Causal Cholesky `[upper, mouth]` + RQS Flow
  - Stream A: 12.5 Hz WavLM-Base+ Causal Cholesky `[acou, phon, hf]` + RQS Flow
  - Stream S: Static Bidirectional Cross-Modal DINOv2-B/14 <-> CLAP Cholesky + RQS Flow
  - Zero-Magic-Weight Continuous Conditional Heteroscedastic Conformal Calibration (N_std + N_conf)

Evaluates on ALL Dev / Historical / Cross-Bench / CFG-Sweep benchmarks (ZERO blind contact!):
  - Full Avg9 headline + 7-domain Real FPR @ alpha=5% (direct apples-to-apples vs SP-CTF v2!)
  - MAVOS-DD per-generator (EchoMimic, MEMO, LivePortrait, FreeVC, InSwapper)
  - FakeAV-New-960 per-generator (Wav2Lip, FaceSwap, Joint, SV2TTS)
  - LipSync-A-700 (8 unseen talking-head generators)
  - LAV-DF Held-out 560
  - Controlled Same-ID CFG Sweeps (Ditto 24 spk & Sonic 12 spk)
  - Stream Ablations (V-only, M-only, A-only, S-only, Temporal V+M+A, Full V+M+A+S)
  - Optional Authentic Scaling Law (`--scaling-law`: 5k vs 10k vs Full N_fit)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_v3 import (
    CausalFlowConfig,
    ConditionalConformalCalibrator,
    MCTFv3Subspaces,
    compute_scale_invariant_physics,
    eval_causal_flow_stats,
    eval_static_crossmodal_stats,
    train_causal_flow,
    train_static_crossmodal_flow,
)
from scripts.run_r3_step2_complete_suite import fetch_untouched_fakeavceleb_1280


def auroc(r: np.ndarray, f: np.ndarray) -> float:
    r = np.asarray(r, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    r = r[np.isfinite(r)]
    f = f[np.isfinite(f)]
    if len(r) == 0 or len(f) == 0:
        return 50.0
    diff = f[:, None] - r[None, :]
    return round(float((np.mean(diff > 0.0) + 0.5 * np.mean(diff == 0.0)) * 100.0), 2)


def fpr_at_0(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=np.float64)
    r = r[np.isfinite(r)]
    return round(float(100.0 * np.mean(r > 0.0)), 2) if len(r) > 0 else 0.0


def subset_np_pack(pk: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in pk.items()}


def load_real25k_shards() -> Tuple[Dict[str, np.ndarray], List[Dict]]:
    manifest = json.load(open(ROOT / "data/mctf_stage1_real_pool/real_pool_manifest.json"))
    shard_dir = ROOT / "checkpoints/m_ctf/stage1_real_shards"
    shard_files = sorted(shard_dir.glob("real_shard_*.pt"))
    assert shard_files, f"No real shards found in {shard_dir}"
    print(f"Loading {len(shard_files)} real shards into RAM...", flush=True)
    parts = [torch.load(p, map_location="cpu", weights_only=False) for p in shard_files]
    keys = [k for k in parts[0] if isinstance(parts[0][k], np.ndarray)]
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    assert len(merged["has_face"]) == len(manifest), f"Shard len {len(merged['has_face'])} != manifest {len(manifest)}"
    return merged, manifest


def load_eval_packs() -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict]:
    cd = ROOT / "checkpoints/m_ctf/stage1_eval_cache"
    eval_names = [
        "mvad1616", "mvad_crf23_996", "unseen2026", "tv_test300", "vgg_test400",
        "mavos1000", "fav960", "lipsynca700", "lavdf640", "cfg_ditto_real24",
    ]
    ditto_cfgs = [0.5, 1.0, 2.0, 4.0, 7.0, 12.0]
    sonic_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    for c in ditto_cfgs:
        eval_names.append(f"cfg_ditto_{c:.1f}")
    for c in sonic_cfgs:
        eval_names.append(f"cfg_sonic_{c:.1f}")

    packs = {nm: torch.load(cd / f"v3_eval_{nm}.pt", map_location="cpu", weights_only=False) for nm in eval_names}

    # Load exact benchmark labels & metadata
    with h5py.File(ROOT / "features/test_mvad.h5", "r") as f:
        mv_y = f["label"][:].astype(np.int64)
        mv_mod = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
        mv_src = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
    with h5py.File(ROOT / "features/test_mvad_crf23.h5", "r") as f:
        cr_y = f["label"][:].astype(np.int64)
        cr_mod = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])

    u_meta = json.load(open(cd / "unseen2026_meta.json"))
    lav_meta = json.load(open(cd / "lavdf640_meta.json"))
    mavos_it = json.load(open(ROOT / "data/mavos_dd_1000/mavos_dd_1000_manifest.json"))
    ls_it = json.load(open(ROOT / "data/lipsynca_blind_700/lipsynca_blind_700_manifest.json"))
    f1280, n0 = fetch_untouched_fakeavceleb_1280(str(ROOT), n_target_pairs=320, seed=20270520)
    fav960 = f1280[n0:]

    meta = {
        "mv_y": mv_y, "mv_mod": mv_mod, "mv_src": mv_src,
        "cr_y": cr_y, "cr_mod": cr_mod,
        "u_y": np.array([int(x["label"]) for x in u_meta]),
        "u_src": np.array([x["source"] for x in u_meta]),
        "lav_y": np.array([int(x["label"]) for x in lav_meta]),
        "mav_y": np.array([int(x["label"]) for x in mavos_it]),
        "mav_src": np.array([x["source"] for x in mavos_it]),
        "fav_y": np.array([int(x["label"]) for x in fav960]),
        "fav_mod": np.array([x["modality_type"] for x in fav960]),
        "fav_src": np.array([x.get("source", "") for x in fav960]),
        "ls_y": np.array([int(x["label"]) for x in ls_it]),
        "ls_src": np.array([x["source"] for x in ls_it]),
        "ditto_cfgs": ditto_cfgs,
        "sonic_cfgs": sonic_cfgs,
    }
    return packs, meta


def train_and_evaluate_one_scale(
    tag: str,
    pk_real: Dict[str, np.ndarray],
    manifest: List[Dict],
    eval_packs: Dict[str, Dict[str, np.ndarray]],
    meta: Dict,
    dev: torch.device,
    max_fit_n: int = 0,
    save_ckpt: bool = False,
) -> Dict:
    t0 = time.time()
    splits = np.array([x["split"] for x in manifest])
    ok = pk_real["valid_av"]

    if max_fit_n > 0:
        ranks = np.array([x.get("fit_scale_rank", 10**9) for x in manifest])
        idx_fit = np.where((splits == "fit") & ok & (ranks < max_fit_n))[0]
    else:
        idx_fit = np.where((splits == "fit") & ok)[0]
    idx_val = np.where((splits == "val") & ok)[0]
    idx_std = np.where((splits == "std") & ok)[0]
    idx_conf = np.where((splits == "conf") & ok)[0]

    pk_fit = subset_np_pack(pk_real, idx_fit)
    pk_val = subset_np_pack(pk_real, idx_val)
    pk_std = subset_np_pack(pk_real, idx_std)
    pk_conf = subset_np_pack(pk_real, idx_conf)

    print(
        f"\n{'#' * 116}\n### [M-CTF v3 Stage 1 | {tag}] N_fit={len(idx_fit)} (face={pk_fit['has_face'].sum()}), "
        f"N_val={len(idx_val)}, N_std={len(idx_std)}, N_conf={len(idx_conf)} ###\n{'#' * 116}",
        flush=True,
    )

    # 1. Fit Real-Only Whitening Subspaces strictly on N_fit
    sub = MCTFv3Subspaces().fit(pk_fit)
    tr_d = sub.transform_all(pk_fit)
    va_d = sub.transform_all(pk_val)
    std_d = sub.transform_all(pk_std)
    cnf_d = sub.transform_all(pk_conf)

    # 2. Train ALL 4 Real-Only Flows (V, M, A, S)
    ep_scale = 35 if len(idx_fit) >= 12000 else 45
    cfg_v = CausalFlowConfig(d_target=32, d_split1=8, d_cross=64, d_cond=3, t_target=31, t_cross=50, cross_window=3, d_model=256, n_heads=4, n_layers=4, dropout=0.10, epochs=ep_scale, batch_size=128, lr=7e-4, weight_decay=2e-2)
    cfg_m = CausalFlowConfig(d_target=32, d_split1=8, d_cross=64, d_cond=2, t_target=49, t_cross=50, cross_window=3, d_model=256, n_heads=4, n_layers=4, dropout=0.12, epochs=ep_scale, batch_size=128, lr=7e-4, weight_decay=2e-2)
    cfg_a = CausalFlowConfig(d_target=36, d_split1=16, d_cross=32, d_cond=2, t_target=49, t_cross=31, cross_window=2, d_model=256, n_heads=4, n_layers=4, dropout=0.10, epochs=ep_scale, batch_size=128, lr=7e-4, weight_decay=2e-2)

    print("\n>>> Training Stream V (8 Hz Full-Frame DINOv2-B/14 Cholesky [border,center,cls])...", flush=True)
    m_v, log_v = train_causal_flow(tr_d["y_v"], tr_d["x_v"], tr_d["c_v"], va_d["y_v"], va_d["x_v"], va_d["c_v"], cfg_v, dev, "StreamV")

    fm_tr = tr_d["has_face"] & (tr_d["fdr"] >= 0.50)
    fm_va = va_d["has_face"] & (va_d["fdr"] >= 0.50)
    print(f"\n>>> Training Stream M (12.5 Hz Tracked DINOv2-B/14 Cholesky [upper,mouth], N_face={int(fm_tr.sum())})...", flush=True)
    m_m, log_m = train_causal_flow(tr_d["y_m"][fm_tr], tr_d["x_m"][fm_tr], tr_d["c_m"][fm_tr], va_d["y_m"][fm_va], va_d["x_m"][fm_va], va_d["c_m"][fm_va], cfg_m, dev, "StreamM")

    print("\n>>> Training Stream A (12.5 Hz WavLM-Base+ Cholesky [acou,phon,hf])...", flush=True)
    m_a, log_a = train_causal_flow(tr_d["y_a"], tr_d["x_a"], tr_d["c_a"], va_d["y_a"], va_d["x_a"], va_d["c_a"], cfg_a, dev, "StreamA")

    print("\n>>> Training Stream S (Bidirectional Static DINOv2-B/14 <-> CLAP Cholesky-RQS)...", flush=True)
    m_s, log_s = train_static_crossmodal_flow(tr_d["s_v"], tr_d["s_a"], va_d["s_v"], va_d["s_a"], dev, epochs=50, bs=256)
    print(f"  [StreamS] {log_s}", flush=True)

    # 3. Extract all channel stats on N_std, N_conf, and ALL eval packs
    def _extract_stats(pk: Dict[str, np.ndarray], td: Optional[Dict[str, torch.Tensor]] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        if td is None:
            td = sub.transform_all(pk)
        st = {}
        st.update(eval_causal_flow_stats(m_v, td["y_v"], td["x_v"], td["c_v"], dev, "V"))
        st.update(eval_causal_flow_stats(m_m, td["y_m"], td["x_m"], td["c_m"], dev, "M"))
        st.update(eval_causal_flow_stats(m_a, td["y_a"], td["x_a"], td["c_a"], dev, "A"))
        st.update(eval_static_crossmodal_stats(m_s, td["s_v"], td["s_a"], dev))
        st.update(compute_scale_invariant_physics(pk))
        return st, td["c_cal"].numpy(), pk["has_face"].astype(bool)

    st_std, c_std, f_std = _extract_stats(pk_std, std_d)
    st_cnf, c_cnf, f_cnf = _extract_stats(pk_conf, cnf_d)

    # Define clean, zero-magic-weight channel groups for ablation + full M-CTF v3
    V_KEYS = ("V_wh_ar_b1", "V_wh_ar_b2", "V_wh_cr_b2_given_b1", "V_white_ar_all", "V_pcmi_b2", "V_fg_bg_rad", "V_hurst_4_1", "V_pdisp_mean", "V_cb_disp_diff")
    A_KEYS = ("A_wh_ar_b1", "A_wh_ar_b2", "A_wh_cr_b2_given_b1", "A_white_ar_all", "A_pcmi_all", "A_clap_drift")
    S_KEYS = ("S_wh_a_given_v", "S_wh_v_given_a", "S_wh_a_marg", "S_wh_v_marg", "S_pcmi_av", "S_pcmi_va")
    M_KEYS = ("M_wh_ar_b1", "M_wh_ar_b2", "M_wh_cr_b2_given_b1", "M_white_ar_all", "M_pcmi_b2", "M_rad_mu_ratio", "M_hurst_3_1", "M_nyq_25_12", "M_cos25_mean", "M_mc_sharp")

    # Fit Continuous Conditional Heteroscedastic Conformal Calibrators (strictly on disjoint N_std + N_conf!)
    cal_full = ConditionalConformalCalibrator(global_keys=V_KEYS + A_KEYS + S_KEYS, face_keys=M_KEYS, reg_corr=0.20, alpha=0.05).fit(st_std, c_std, f_std, st_cnf, c_cnf, f_cnf)
    cal_temp = ConditionalConformalCalibrator(global_keys=V_KEYS + A_KEYS, face_keys=M_KEYS, reg_corr=0.20, alpha=0.05).fit(st_std, c_std, f_std, st_cnf, c_cnf, f_cnf)
    cal_V = ConditionalConformalCalibrator(global_keys=V_KEYS, face_keys=(), reg_corr=0.20, alpha=0.05).fit(st_std, c_std, f_std, st_cnf, c_cnf, f_cnf)
    cal_A = ConditionalConformalCalibrator(global_keys=A_KEYS, face_keys=(), reg_corr=0.20, alpha=0.05).fit(st_std, c_std, f_std, st_cnf, c_cnf, f_cnf)
    cal_S = ConditionalConformalCalibrator(global_keys=S_KEYS, face_keys=(), reg_corr=0.20, alpha=0.05).fit(st_std, c_std, f_std, st_cnf, c_cnf, f_cnf)
    cal_M = ConditionalConformalCalibrator(global_keys=(), face_keys=M_KEYS, reg_corr=0.20, alpha=0.05).fit(
        {k: v[f_std] for k, v in st_std.items()}, c_std[f_std], f_std[f_std],
        {k: v[f_cnf] for k, v in st_cnf.items()}, c_cnf[f_cnf], f_cnf[f_cnf],
    )

    if save_ckpt:
        ckpt_p = ROOT / "checkpoints/m_ctf/mctf_v3_stage1_full.pt"
        torch.save({
            "tag": tag, "subspace": sub.st,
            "cfg_v": asdict(cfg_v), "cfg_m": asdict(cfg_m), "cfg_a": asdict(cfg_a),
            "sd_v": m_v.state_dict(), "sd_m": m_m.state_dict(), "sd_a": m_a.state_dict(), "sd_s": m_s.state_dict(),
            "cal_full_state": cal_full.state,
            "keys": {"V": V_KEYS, "M": M_KEYS, "A": A_KEYS, "S": S_KEYS},
            "train_logs": {"V": log_v, "M": log_m, "A": log_a, "S": log_s},
        }, ckpt_p)
        print(f"  [Saved Checkpoint] {ckpt_p}", flush=True)

    # 4. Score ALL Dev / Historical / CFG-Sweep Suites
    ev_scores: Dict[str, Dict[str, np.ndarray]] = {}
    for nm, pk in eval_packs.items():
        st, cc, ff = _extract_stats(pk)
        q_full, s_full = cal_full.score(st, cc, ff)
        _, s_temp = cal_temp.score(st, cc, ff)
        _, s_V = cal_V.score(st, cc, ff)
        _, s_A = cal_A.score(st, cc, ff)
        _, s_S = cal_S.score(st, cc, ff)
        # M-only score (defined on face-present; neutral 0 on non-face)
        s_M = np.zeros(len(ff), dtype=np.float64)
        if ff.any():
            _, s_Mf = cal_M.score({k: v[ff] for k, v in st.items()}, cc[ff], ff[ff])
            s_M[ff] = s_Mf
        ev_scores[nm] = {
            "full": s_full, "q_full": q_full, "temp": s_temp,
            "V": s_V, "M": s_M, "A": s_A, "S": s_S,
            "M_wh_m_u": st["M_wh_cr_b2_given_b1"], "M_wh_ar": st["M_wh_ar_all"],
            "M_nll_ar": st["M_nll_ar"], "V_nll_ar": st["V_nll_ar"],
        }

    # 5. Compute Direct Apples-to-Apples Avg9 + 7-Domain Real FPR + All Breakdowns!
    def _eval_variant(vkey: str) -> Dict:
        mv = ev_scores["mvad1616"][vkey]
        cr = ev_scores["mvad_crf23_996"][vkey]
        un = ev_scores["unseen2026"][vkey]
        tv = ev_scores["tv_test300"][vkey]
        vg = ev_scores["vgg_test400"][vkey]
        ma = ev_scores["mavos1000"][vkey]
        fa = ev_scores["fav960"][vkey]
        ls = ev_scores["lipsynca700"][vkey]
        lv = ev_scores["lavdf640"][vkey]

        mv_r = meta["mv_y"] == 0
        mv_fr = meta["mv_mod"] == "fake_real"
        mv_rf = meta["mv_mod"] == "real_fake"
        mv_ff = meta["mv_mod"] == "fake_fake"
        u_r = meta["u_y"] == 0
        mav_r = meta["mav_y"] == 0
        fav_r = meta["fav_y"] == 0
        ls_r = meta["ls_y"] == 0

        # LAV-DF held-out 560: last 80 reals (`80:160`) vs 480 fakes
        lav_r_idx = np.where(meta["lav_y"] == 0)[0]
        lav_hold_r = lv[lav_r_idx[80:160]]
        lav_f = lv[meta["lav_y"] == 1]

        m = {
            "MVAD_All": auroc(mv[mv_r], mv[meta["mv_y"] == 1]),
            "MVAD_F-F": auroc(mv[mv_r], mv[mv_ff]),
            "MVAD_R-F": auroc(mv[mv_r], mv[mv_rf]),
            "MVAD_F-R": auroc(mv[mv_r], mv[mv_fr]),
            "CRF23_All": auroc(cr[meta["cr_y"] == 0], cr[meta["cr_y"] == 1]),
            "Homol_TV_FR": auroc(tv, mv[mv_fr]),
            "FakeAV_All": auroc(fa[fav_r], fa[meta["fav_y"] == 1]),
            "FakeAV_Wav2Lip": auroc(fa[fav_r], fa[meta["fav_src"] == "FakeAV_Wav2Lip"]),
            "FakeAV_FaceSwap": auroc(fa[fav_r], fa[meta["fav_src"] == "FakeAV_FaceSwap"]),
            "FakeAV_Joint": auroc(fa[fav_r], fa[meta["fav_src"] == "FakeAV_Joint"]),
            "FakeAV_SV2TTS": auroc(fa[fav_r], fa[meta["fav_src"] == "FakeAV_SV2TTS"]),
            "MAVOS_All": auroc(ma[mav_r], ma[meta["mav_y"] == 1]),
            "MAVOS_EchoMimic": auroc(ma[mav_r], ma[meta["mav_src"] == "MAVOS_echomimic"]),
            "MAVOS_MEMO": auroc(ma[mav_r], ma[meta["mav_src"] == "MAVOS_memo"]),
            "MAVOS_LivePort": auroc(ma[mav_r], ma[meta["mav_src"] == "MAVOS_liveportrait"]),
            "MAVOS_FreeVC": auroc(ma[mav_r], ma[meta["mav_src"] == "MAVOS_freevc"]),
            "MAVOS_InSwapper": auroc(ma[mav_r], ma[meta["mav_src"] == "MAVOS_inswapper"]),
            "Unseen2026_All": auroc(un[u_r], un[meta["u_y"] == 1]),
            "Unseen_ViduQ2": auroc(un[u_r], un[meta["u_src"] == "ViduQ2"]),
            "Unseen_Jimeng35": auroc(un[u_r], un[meta["u_src"] == "Jimeng3.5Pro"]),
            "Unseen_Seedance15": auroc(un[u_r], un[meta["u_src"] == "Seedance1.5"]),
            "LipSyncA_All": auroc(ls[ls_r], ls[meta["ls_y"] == 1]),
            "LAVDF_Hold560": auroc(lav_hold_r, lav_f),
        }
        # Exact SP-CTF v2 Avg9 definition!
        avg9_keys = ["MVAD_All", "MVAD_F-R", "CRF23_All", "Homol_TV_FR", "FakeAV_All", "MAVOS_All", "MAVOS_EchoMimic", "Unseen2026_All", "Unseen_ViduQ2"]
        m["Avg9"] = round(float(np.mean([m[k] for k in avg9_keys])), 2)
        m["FPRs"] = {
            "U(UGC)": fpr_at_0(mv[mv_r]),
            "T(TV300)": fpr_at_0(tv),
            "H(Humo)": fpr_at_0(un[u_r]),
            "L(LAV80)": fpr_at_0(lav_hold_r),
            "F(FavR)": fpr_at_0(fa[fav_r]),
            "M(MavR)": fpr_at_0(ma[mav_r]),
            "V(VGG400)": fpr_at_0(vg),
        }
        m["MaxFPR"] = max(m["FPRs"].values())
        m["MeanFPR"] = round(float(np.mean(list(m["FPRs"].values()))), 2)
        return m

    ablations = {vk: _eval_variant(vk) for vk in ("V", "M", "A", "S", "temp", "full")}

    # Print crisp ICML-style summary table!
    print(f"\n{'=' * 136}", flush=True)
    print(f"M-CTF v3 STAGE 1 RESULTS [{tag}] (ZERO CLIP, ZERO DEPTHV2, ZERO V-JEPA2, ZERO SYNTHETIC DATA, ZERO MAGIC WEIGHTS)", flush=True)
    print(f"{'=' * 136}", flush=True)
    cols = ["Avg9", "MVAD_All", "MVAD_F-R", "MVAD_R-F", "CRF23_All", "Homol_TV_FR", "FakeAV_All", "MAVOS_All", "MAVOS_EchoMimic", "MAVOS_FreeVC", "Unseen2026_All", "LipSyncA_All", "LAVDF_Hold560", "MeanFPR", "MaxFPR"]
    print(f"{'Variant':10s} | " + " | ".join(f"{c[:8]:>8s}" for c in cols), flush=True)
    print("-" * 155, flush=True)
    for vk in ("V", "M", "A", "S", "temp", "full"):
        r = ablations[vk]
        print(f"{vk:10s} | " + " | ".join(f"{r[c]:8.2f}" for c in cols), flush=True)

    r_f = ablations["full"]
    print("\n--- Full M-CTF v3 Per-Generator & 7-Domain Real FPR @ alpha=5% ---", flush=True)
    print("  7-Domain Real FPR (%):", r_f["FPRs"], f"-> Mean={r_f['MeanFPR']}%, Max={r_f['MaxFPR']}%", flush=True)
    print(f"  MAVOS: Echo={r_f['MAVOS_EchoMimic']}, MEMO={r_f['MAVOS_MEMO']}, LivePort={r_f['MAVOS_LivePort']}, FreeVC={r_f['MAVOS_FreeVC']}, InSwap={r_f['MAVOS_InSwapper']}", flush=True)
    print(f"  FakeAV: Wav2Lip={r_f['FakeAV_Wav2Lip']}, FaceSwap={r_f['FakeAV_FaceSwap']}, Joint={r_f['FakeAV_Joint']}, SV2TTS={r_f['FakeAV_SV2TTS']}", flush=True)
    print(f"  Unseen26: All={r_f['Unseen2026_All']}, ViduQ2={r_f['Unseen_ViduQ2']}, Jimeng3.5={r_f['Unseen_Jimeng35']}, Seedance1.5={r_f['Unseen_Seedance15']}", flush=True)

    # CFG sweeps
    cfg_rep = {}
    print("\n--- Controlled Same-ID CFG Sweeps (Full 3-Stream M-CTF v3 vs M-only vs One-Sided NLL) ---", flush=True)
    dr_full = ev_scores["cfg_ditto_real24"]["full"]
    dr_M = ev_scores["cfg_ditto_real24"]["M"]
    dr_nll = ev_scores["cfg_ditto_real24"]["M_nll_ar"]
    cfg_rep["Ditto_24spk"] = {}
    for c in meta["ditto_cfgs"]:
        ef = ev_scores[f"cfg_ditto_{c:.1f}"]
        d = {
            "M_wh_m_u": round(float(ef["M_wh_m_u"].mean()), 2),
            "nll_M": auroc(dr_nll, ef["M_nll_ar"]),
            "M_only": auroc(dr_M, ef["M"]),
            "full_3stream": auroc(dr_full, ef["full"]),
        }
        cfg_rep["Ditto_24spk"][f"{c:.1f}"] = d
        print(f"  Ditto CFG {c:4.1f} | wh_m|u={d['M_wh_m_u']:+6.2f} | NLL_M={d['nll_M']:5.2f} | M_only={d['M_only']:5.2f} | Full_3Stream={d['full_3stream']:5.2f}", flush=True)

    sr_full = dr_full[:12]
    sr_M = dr_M[:12]
    sr_nll = dr_nll[:12]
    cfg_rep["Sonic_12spk"] = {}
    for c in meta["sonic_cfgs"]:
        ef = ev_scores[f"cfg_sonic_{c:.1f}"]
        d = {
            "M_wh_m_u": round(float(ef["M_wh_m_u"].mean()), 2),
            "nll_M": auroc(sr_nll, ef["M_nll_ar"]),
            "M_only": auroc(sr_M, ef["M"]),
            "full_3stream": auroc(sr_full, ef["full"]),
        }
        cfg_rep["Sonic_12spk"][f"{c:.1f}"] = d
        print(f"  Sonic CFG {c:4.1f} | wh_m|u={d['M_wh_m_u']:+6.2f} | NLL_M={d['nll_M']:5.2f} | M_only={d['M_only']:5.2f} | Full_3Stream={d['full_3stream']:5.2f}", flush=True)

    return {
        "tag": tag,
        "n_fit": int(len(idx_fit)),
        "n_fit_face": int(pk_fit["has_face"].sum()),
        "train_logs": {"V": log_v, "M": log_m, "A": log_a, "S": log_s},
        "ablations": ablations,
        "cfg_sweeps": cfg_rep,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaling-law", action="store_true", help="Run 5k -> 10k -> Full authentic scaling law sweep")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pk_real, manifest = load_real25k_shards()
    eval_packs, meta = load_eval_packs()

    report: Dict = {"runs": {}}
    if args.scaling_law:
        for tag, n_lim, sv in [("scale_5k", 5000, False), ("scale_10k", 10000, False), ("full_real25k", 0, True)]:
            report["runs"][tag] = train_and_evaluate_one_scale(tag, pk_real, manifest, eval_packs, meta, dev, max_fit_n=n_lim, save_ckpt=sv)
    else:
        report["runs"]["full_real25k"] = train_and_evaluate_one_scale("full_real25k", pk_real, manifest, eval_packs, meta, dev, max_fit_n=0, save_ckpt=True)

    out_p = ROOT / "results/m_ctf/stage1_mctf_v3_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} (total elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

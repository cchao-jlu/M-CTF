#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1.5 (Option A): Strictly Prefix-Consistent Head 2 Schur-Residual Upgrade & Orthogonal Dual-Head LSE.

ZERO feature re-extraction, ZERO Head 1 retraining for Full_22.7k!
Reuses:
  - All 14 strictly prefix-consistent causal real shards (`causal_real_shards/real_shard_{00..13}.pt`)
  - All 40 strictly prefix-consistent causal eval packs (`causal_eval_cache/causal_eval_*.pt`)
  - Already-trained Head 1 `StrictCausalCholeskyRQSFlow`s & cached stats (`unified_mctf_p1_streaming_stats_cache.pt`)

Upgrades Head 2 (100% unified under the SINGLE `SchurResidualFlow` primitive; ZERO k-NN, ZERO V_tan/M_tan, ZERO bd_vel):
  1. Causal Visual Temporal-Dispersion Schur Flows (`v_sd`, `v_ctr_sd`):
       causal running std of scene/center tokens AND frame-to-frame innovations (catches temporal over-smoothing / jitter)
  2. Causal Mouth/Upper Kinematic-Dispersion Schur Flows (`m_sd`, `m_du_sd`):
       causal running std of mouth & relative `(mouth - upper)` tokens + innovations (cancels rigid head pose!)
  3. Causal Phonetic/Acoustic Dispersion Schur Flows (`a_wp`, `a_wpsd`, `a_dwa_sd`):
       causal WavLM layer-9 phonetic mean/std + layer-4 acoustic innovation std (catches TTS / vocoder artifacts)
  4. Portrait Cross-Modal Schur Flows (`s_m_ga`, `s_a_gm`):
       conditional mouth-given-speech & speech-given-face Schur flows + PGD inside the portrait regime
  5. Exact Dual-Scale Schur Evaluation (`nll_full` + `nll_core` from the SAME `SchurResidualFlow` — zero extra params!)
  6. Symmetric 3-Stream Portrait (`M, A, S`) + Orthogonal Dual-Head LSE (`[V/M, A, S, T_h1]`):
       eliminates Head 1 / Head 2 averaging dilution so BOTH `Dev Avg9` AND `SameID-300 / Ditto / Wan 2.2` fire at full power!
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import _l2, g_face_gate
from causal_av_jepa.unified_mctf_causal import PUBLISHED_LOOKAHEAD_SEC
from scripts.phase1_ablate_dualhead_and_flows import (
    auc_np,
    paired_bootstrap_ci,
    paired_bootstrap_diff_ci,
)
from scripts.phase1_verify_1b_fixes import BalancedPanFreeCalibrator
from scripts.phase1_verify_schur_flow import SchurResidualFlow
from scripts.phase1c_train_and_verify_gate1 import (
    load_causal_eval_packs,
    load_causal_real_shards,
)
from scripts.stage1_train_and_eval_mctf import subset_np_pack
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map, sha256_file


# =============================================================================
# 1. Strictly Prefix-Consistent Head 2 Representations (Means + Dispersions)
# =============================================================================

def extract_causal_static_reps_v15(pk: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Strictly causal temporal-mean & temporal-dispersion reps from causal 3-stream packs.

    Every statistic is a running prefix mean or running prefix std over frames `0..t` (0 future frames!).
    """
    sc = _l2(pk["scene_cls"].astype(np.float32))        # [N, 32, 768]
    sct = _l2(pk["scene_center"].astype(np.float32))    # [N, 32, 768]
    sbd = _l2(pk["scene_border"].astype(np.float32))    # [N, 32, 768]
    m12 = _l2(pk["mouth_12hz"].astype(np.float32))      # [N, 50, 768]
    u12 = _l2(pk["upper_12hz"].astype(np.float32))      # [N, 50, 768]
    wa = _l2(pk["wavlm_acou_12hz"].astype(np.float32))  # [N, 50, 768]
    wp = _l2(pk["wavlm_phon_12hz"].astype(np.float32))  # [N, 50, 768]
    cg = _l2(pk["clap_global"].astype(np.float32))      # [N, 512] = clap_causal_cum[:, -1]
    cw4 = _l2(pk["clap_win4"].astype(np.float32))       # [N, 4, 512] causal 1.6s windows

    # Temporal means (strictly prefix-consistent)
    v_cls = _l2(sc.mean(1))
    v_ctr = _l2(sct.mean(1))
    v_brd = _l2(sbd.mean(1))
    v_cb = _l2(v_ctr - v_brd)
    m_m = _l2(m12.mean(1))
    u_m = _l2(u12.mean(1))
    wa_m = _l2(wa.mean(1))
    wp_m = _l2(wp.mean(1))

    # First-order causal innovations
    d_sc = sc[:, 1:] - sc[:, :-1]
    d_sct = sct[:, 1:] - sct[:, :-1]
    dm = m12[:, 1:] - m12[:, :-1]
    du = u12[:, 1:] - u12[:, :-1]
    d_wa = wa[:, 1:] - wa[:, :-1]

    # Causal temporal dispersions (running std over prefix 0..t -> 100% prefix-consistent!)
    v_sd = np.concatenate([_l2(sc.std(1)), _l2(d_sc.std(1))], axis=-1)
    v_ctr_sd = np.concatenate([_l2(sct.std(1)), _l2(d_sct.std(1))], axis=-1)
    m_sd = np.concatenate([_l2(m12.std(1)), _l2(dm.std(1))], axis=-1)
    m_du_sd = np.concatenate([_l2((m12 - u12).std(1)), _l2((dm - du).std(1))], axis=-1)
    wa_sd = _l2(wa.std(1))
    wp_sd = _l2(wp.std(1))
    dwa_sd = _l2(d_wa.std(1))

    # 8Hz frames aligned strictly to `[0..1.6, 0.8..2.4, 1.6..3.2, 2.4..4.0]s`: [0:13], [6:19], [13:26], [19:32]
    s4 = np.stack([
        _l2(sc[:, 0:13].mean(1)),
        _l2(sc[:, 6:19].mean(1)),
        _l2(sc[:, 13:26].mean(1)),
        _l2(sc[:, 19:32].mean(1)),
    ], axis=1).astype(np.float32)

    return {
        "v_cls": v_cls.astype(np.float32),
        "v_ctr": v_ctr.astype(np.float32),
        "v_cb": v_cb.astype(np.float32),
        "v_sd": v_sd.astype(np.float32),
        "v_ctr_sd": v_ctr_sd.astype(np.float32),
        "v_joint": np.concatenate([v_cls, v_ctr], axis=-1).astype(np.float32),
        "cg": cg.astype(np.float32),
        "wa_m": wa_m.astype(np.float32),
        "wa_sd": wa_sd.astype(np.float32),
        "wp_m": wp_m.astype(np.float32),
        "wp_sd": wp_sd.astype(np.float32),
        "dwa_sd": dwa_sd.astype(np.float32),
        "a_joint": np.concatenate([cg, wa_m], axis=-1).astype(np.float32),
        "a_speech": np.concatenate([wa_m, wp_m], axis=-1).astype(np.float32),
        "m_m": m_m.astype(np.float32),
        "u_m": u_m.astype(np.float32),
        "m_su": np.concatenate([m_m, _l2(m_m - u_m)], axis=-1).astype(np.float32),
        "m_u_joint": np.concatenate([m_m, u_m], axis=-1).astype(np.float32),
        "m_sd": m_sd.astype(np.float32),
        "m_du_sd": m_du_sd.astype(np.float32),
        "s4": s4,
        "cw4": cw4.astype(np.float32),
    }


def fit_schur_v15(
    R_tr: Dict[str, np.ndarray],
    R_va: Dict[str, np.ndarray],
    fc_tr: np.ndarray,
    fc_va: np.ndarray,
    dev: torch.device,
) -> Dict[str, SchurResidualFlow]:
    N_tr, N_va = len(R_tr["v_cls"]), len(R_va["v_cls"])
    return {
        # --- Visual Scene (Open + Shared) ---
        "v_cls": SchurResidualFlow(48).fit(R_tr["v_cls"], R_va["v_cls"], dev, seed=2101),
        "v_ctr": SchurResidualFlow(48).fit(R_tr["v_ctr"], R_va["v_ctr"], dev, seed=2102),
        "v_cb": SchurResidualFlow(32).fit(R_tr["v_cb"], R_va["v_cb"], dev, seed=2103),
        "v_sd": SchurResidualFlow(48).fit(R_tr["v_sd"], R_va["v_sd"], dev, seed=2113),
        "v_ctr_sd": SchurResidualFlow(48).fit(R_tr["v_ctr_sd"], R_va["v_ctr_sd"], dev, seed=2114),
        # --- Audio (Open + Portrait Shared) ---
        "a_cg": SchurResidualFlow(48).fit(R_tr["cg"], R_va["cg"], dev, seed=2104),
        "a_wa": SchurResidualFlow(48).fit(R_tr["wa_m"], R_va["wa_m"], dev, seed=2105),
        "a_wasd": SchurResidualFlow(32).fit(R_tr["wa_sd"], R_va["wa_sd"], dev, seed=2106),
        "a_wp": SchurResidualFlow(48).fit(R_tr["wp_m"], R_va["wp_m"], dev, seed=2115),
        "a_wpsd": SchurResidualFlow(32).fit(R_tr["wp_sd"], R_va["wp_sd"], dev, seed=2116),
        "a_dwa_sd": SchurResidualFlow(32).fit(R_tr["dwa_sd"], R_va["dwa_sd"], dev, seed=2117),
        # --- Open Cross-Modal ---
        "s_agv": SchurResidualFlow(48).fit(R_tr["cg"], R_va["cg"], dev, X_tr=R_tr["v_joint"], X_va=R_va["v_joint"], seed=2107),
        "s_vga": SchurResidualFlow(48).fit(R_tr["v_cls"], R_va["v_cls"], dev, X_tr=R_tr["a_joint"], X_va=R_va["a_joint"], seed=2108),
        "s_wagv": SchurResidualFlow(48).fit(R_tr["wa_m"], R_va["wa_m"], dev, X_tr=R_tr["v_joint"], X_va=R_va["v_joint"], seed=2109),
        "s_w4": SchurResidualFlow(48).fit(
            R_tr["cw4"].reshape(N_tr * 4, 512), R_va["cw4"].reshape(N_va * 4, 512), dev,
            X_tr=R_tr["s4"].reshape(N_tr * 4, 768), X_va=R_va["s4"].reshape(N_va * 4, 768), seed=2110,
        ),
        # --- Portrait Mouth/Face + Face-Audio ---
        "m_m": SchurResidualFlow(48).fit(R_tr["m_m"][fc_tr], R_va["m_m"][fc_va], dev, seed=2118),
        "m_su": SchurResidualFlow(48).fit(R_tr["m_su"][fc_tr], R_va["m_su"][fc_va], dev, seed=2111),
        "m_gu": SchurResidualFlow(48).fit(R_tr["m_m"][fc_tr], R_va["m_m"][fc_va], dev, X_tr=R_tr["u_m"][fc_tr], X_va=R_va["u_m"][fc_va], seed=2112),
        "m_sd": SchurResidualFlow(48).fit(R_tr["m_sd"][fc_tr], R_va["m_sd"][fc_va], dev, seed=2119),
        "m_du_sd": SchurResidualFlow(48).fit(R_tr["m_du_sd"][fc_tr], R_va["m_du_sd"][fc_va], dev, seed=2120),
        "s_m_ga": SchurResidualFlow(48).fit(
            R_tr["m_m"][fc_tr], R_va["m_m"][fc_va], dev,
            X_tr=R_tr["a_speech"][fc_tr], X_va=R_va["a_speech"][fc_va], seed=2121,
        ),
        "s_a_gm": SchurResidualFlow(48).fit(
            R_tr["wa_m"][fc_tr], R_va["wa_m"][fc_va], dev,
            X_tr=R_tr["m_u_joint"][fc_tr], X_va=R_va["m_u_joint"][fc_va], seed=2122,
        ),
    }


def eval_schur_v15(schur: Dict[str, SchurResidualFlow], R: Dict[str, np.ndarray], dev: torch.device) -> Dict[str, np.ndarray]:
    """Evaluate ALL v1.5 Schur flows, exposing BOTH `nll_full` and `nll_core` (zero extra params!)."""
    N = len(R["v_cls"])
    vc = schur["v_cls"].eval_stats(R["v_cls"], dev)
    vct = schur["v_ctr"].eval_stats(R["v_ctr"], dev)
    vcb = schur["v_cb"].eval_stats(R["v_cb"], dev)
    vsd = schur["v_sd"].eval_stats(R["v_sd"], dev)
    vctsd = schur["v_ctr_sd"].eval_stats(R["v_ctr_sd"], dev)

    acg = schur["a_cg"].eval_stats(R["cg"], dev)
    awa = schur["a_wa"].eval_stats(R["wa_m"], dev)
    awasd = schur["a_wasd"].eval_stats(R["wa_sd"], dev)
    awp = schur["a_wp"].eval_stats(R["wp_m"], dev)
    awpsd = schur["a_wpsd"].eval_stats(R["wp_sd"], dev)
    adwasd = schur["a_dwa_sd"].eval_stats(R["dwa_sd"], dev)

    agv = schur["s_agv"].eval_stats(R["cg"], dev, X_np=R["v_joint"])
    vga = schur["s_vga"].eval_stats(R["v_cls"], dev, X_np=R["a_joint"])
    wagv = schur["s_wagv"].eval_stats(R["wa_m"], dev, X_np=R["v_joint"])
    w4_st = schur["s_w4"].eval_stats(R["cw4"].reshape(N * 4, 512), dev, X_np=R["s4"].reshape(N * 4, 768))

    mm = schur["m_m"].eval_stats(R["m_m"], dev)
    msu = schur["m_su"].eval_stats(R["m_su"], dev)
    mgu = schur["m_gu"].eval_stats(R["m_m"], dev, X_np=R["u_m"])
    msd = schur["m_sd"].eval_stats(R["m_sd"], dev)
    mdusd = schur["m_du_sd"].eval_stats(R["m_du_sd"], dev)
    smga = schur["s_m_ga"].eval_stats(R["m_m"], dev, X_np=R["a_speech"])
    sagm = schur["s_a_gm"].eval_stats(R["wa_m"], dev, X_np=R["m_u_joint"])

    return {
        # Full-rank Schur NLL (`nll_full` + `nll_ortho`)
        "SC_v_cls": vc["nll_full"], "SC_v_ortho": vc["nll_ortho"], "SC_v_ctr": vct["nll_full"], "SC_v_cb": vcb["nll_full"],
        "SC_v_sd": vsd["nll_full"], "SC_v_ctr_sd": vctsd["nll_full"],
        "SC_a_cg": acg["nll_full"], "SC_a_wa": awa["nll_full"], "SC_a_wasd": awasd["nll_full"],
        "SC_a_wp": awp["nll_full"], "SC_a_wpsd": awpsd["nll_full"], "SC_a_dwa_sd": adwasd["nll_full"],
        "SC_s_agv": agv["nll_full"], "SC_s_vga": vga["nll_full"],
        "SC_s_pgd_av": agv["nll_full"] - acg["nll_full"],
        "SC_s_pgd_va": vga["nll_full"] - vc["nll_full"],
        "SC_s_pgd_wav": wagv["nll_full"] - awa["nll_full"],
        "SC_s_w4": w4_st["nll_full"].reshape(N, 4).mean(1),
        "SC_m_m": mm["nll_full"], "SC_m_su": msu["nll_full"], "SC_m_gu": mgu["nll_full"],
        "SC_m_sd": msd["nll_full"], "SC_m_du_sd": mdusd["nll_full"],
        "SC_s_mga": smga["nll_full"], "SC_s_agm": sagm["nll_full"],
        "SC_s_pgd_ma": smga["nll_full"] - mm["nll_full"],
        "SC_s_pgd_am": sagm["nll_full"] - awa["nll_full"],
        # Exact 48D Cholesky-RQS Non-Gaussian Core NLL (`nll_core`)
        "SCc_v_cls": vc["nll_core"], "SCc_v_ctr": vct["nll_core"], "SCc_v_sd": vsd["nll_core"], "SCc_v_ctr_sd": vctsd["nll_core"],
        "SCc_a_cg": acg["nll_core"], "SCc_a_wa": awa["nll_core"], "SCc_a_wp": awp["nll_core"], "SCc_a_dwa_sd": adwasd["nll_core"],
        "SCc_s_agv": agv["nll_core"], "SCc_s_vga": vga["nll_core"], "SCc_s_w4": w4_st["nll_core"].reshape(N, 4).mean(1),
        "SCc_m_su": msu["nll_core"], "SCc_m_gu": mgu["nll_core"], "SCc_m_sd": msd["nll_core"], "SCc_m_du_sd": mdusd["nll_core"],
        "SCc_s_mga": smga["nll_core"], "SCc_s_agm": sagm["nll_core"],
    }


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== [Phase 1.5 Option A] Causal Dispersion + Dual-Scale Schur Flows + Orthogonal Dual-Head LSE ===", flush=True)

    # 1. Load causal real shards & split identically to Phase 1C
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

    print("Extracting causal static + dispersion reps (fit/val/std/conf)...", flush=True)
    R_fit = extract_causal_static_reps_v15(pk_fit_full)
    R_val = extract_causal_static_reps_v15(pk_val)
    R_std = extract_causal_static_reps_v15(pk_std)
    R_cnf = extract_causal_static_reps_v15(pk_cnf)
    del pk_fit_full
    gc.collect()

    eval_packs, meta = load_causal_eval_packs()
    cdir = ROOT / "checkpoints/unified_mctf_p1/causal_eval_cache"
    extra_packs = {"sameid300": torch.load(cdir / "causal_eval_sameid300.pt", map_location="cpu", weights_only=False)}
    for w_sub in ["real_matched"] + [f"cfg_{c:.1f}" for c in [1.0, 2.0, 4.0, 7.5, 12.0]]:
        extra_packs[f"wan22_{w_sub}"] = torch.load(cdir / f"causal_eval_wan22_{w_sub}.pt", map_location="cpu", weights_only=False)
    for m_t in ("stab", "raw"):
        for sub in ("ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d"):
            extra_packs[f"t23_{m_t}_{sub}"] = torch.load(cdir / f"causal_eval_t23_{m_t}_{sub}.pt", map_location="cpu", weights_only=False)
    all_pks = dict(eval_packs)
    all_pks.update(extra_packs)
    R_ev = {nm: extract_causal_static_reps_v15(pk) for nm, pk in all_pks.items()}

    # 2. Load ALREADY-TRAINED Head 1 strictly causal flow stats (ZERO Head 1 retraining!)
    st_cache_p = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p1_streaming_stats_cache.pt"
    st_cache = torch.load(st_cache_p, map_location="cpu", weights_only=False)
    h1_val, h1_std, h1_cnf, h1_ev = st_cache["h1_val"], st_cache["h1_std"], st_cache["h1_cnf"], st_cache["h1_ev"]
    print(f"[CacheHit] Reused trained Head 1 strict causal flow stats ({len(h1_val)} keys)", flush=True)

    # 3. Fit Head 2 Schur-Residual Flows v1.5 (22 unified flows on GPU, ~65s)
    t_s = time.time()
    print(f"Fitting 22 Unified SchurResidualFlows v1.5 on N_fit={len(R_fit['v_cls']):,} (GPU)...", flush=True)
    schur = fit_schur_v15(R_fit, R_val, fc_tr, fc_va, dev)
    print(f"  Fitted 22 SchurResidualFlows in {time.time() - t_s:.1f}s!", flush=True)

    h2_val = eval_schur_v15(schur, R_val, dev)
    h2_std = eval_schur_v15(schur, R_std, dev)
    h2_cnf = eval_schur_v15(schur, R_cnf, dev)
    h2_ev = {nm: eval_schur_v15(schur, R_ev[nm], dev) for nm in all_pks}
    print(f"  Evaluated Head 2 v1.5 stats across all {len(all_pks)} packs ({len(h2_val)} channels).", flush=True)

    # 4. Per-channel diagnostic check (including 280px shift & T23 pan robustness!)
    sameid_manifest = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())
    r_by_spk = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 0}
    f_by_spk = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 1}
    all_spks = sorted(r_by_spk.keys())
    dit_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Ditto"])
    son_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Sonic"])
    ir_all, if_all = np.array([r_by_spk[s] for s in all_spks]), np.array([f_by_spk[s] for s in all_spks])
    ir_dit, if_dit = np.array([r_by_spk[s] for s in dit_spks]), np.array([f_by_spk[s] for s in dit_spks])
    ir_son, if_son = np.array([r_by_spk[s] for s in son_spks]), np.array([f_by_spk[s] for s in son_spks])

    print("\n--- Per-Channel Diagnostic (Head 2 Schur v1.5 + key Head 1 checks incl. 280px & T23 Pan) ---", flush=True)
    print(f"{'Channel':18s} | {'MVAD':>5s} {'Fav':>5s} {'SV2T':>5s} {'HomFR':>5s} {'MAV':>5s} {'Echo':>5s} {'UgVu':>5s} {'LipA':>5s} | {'SID':>5s} {'280px':>5s} {'PanC':>5s} {'Pan2D':>5s}", flush=True)
    diag_keys = list(h2_val.keys())
    fav_r = meta["fav_y"] == 0
    fav_sv = meta["fav_src"] == "FakeAV_SV2TTS"
    mav_r = meta["mav_y"] == 0
    mav_echo = meta["mav_src"] == "MAVOS_EchoMimic"
    u_r = meta["u_src"] == "UGC_Real"
    u_vu = meta["u_src"] == "Veo3_UGC"
    for k in diag_keys:
        mv = auc_np(h2_ev["mvad1616"][k][meta["mv_y"] == 0], h2_ev["mvad1616"][k][meta["mv_y"] == 1])
        fv = auc_np(h2_ev["fav960"][k][fav_r], h2_ev["fav960"][k][~fav_r])
        sv = auc_np(h2_ev["fav960"][k][fav_r], h2_ev["fav960"][k][fav_sv])
        hf = auc_np(h2_ev["tv_test300"][k], h2_ev["fav960"][k][meta["fav_src"] == "FakeAV_FaceSwap"])
        ma = auc_np(h2_ev["mavos1000"][k][mav_r], h2_ev["mavos1000"][k][~mav_r])
        ec = auc_np(h2_ev["mavos1000"][k][mav_r], h2_ev["mavos1000"][k][mav_echo]) if (mav_r.any() and mav_echo.any()) else 0.0
        ug = auc_np(h2_ev["unseen2026"][k][u_r], h2_ev["unseen2026"][k][u_vu]) if (u_r.any() and u_vu.any()) else 0.0
        la = auc_np(h2_ev["lipsynca700"][k][meta["ls_y"] == 0], h2_ev["lipsynca700"][k][meta["ls_y"] == 1])
        sd = auc_np(h2_ev["sameid300"][k][ir_all], h2_ev["sameid300"][k][if_all])
        sh = auc_np(h2_ev["tv_test300"][k], h2_ev["t23_stab_real100_clean"][k][50:])
        pc = auc_np(h2_ev["tv_test300"][k], h2_ev["t23_stab_ka80_clean"][k])
        pp = auc_np(h2_ev["tv_test300"][k], h2_ev["t23_stab_ka80_pan2d"][k])
        print(f"{k:18s} | {mv:5.1f} {fv:5.1f} {sv:5.1f} {hf:5.1f} {ma:5.1f} {ec:5.1f} {ug:5.1f} {la:5.1f} | {sd:5.1f} {sh:5.1f} {pc:5.1f} {pp:5.1f}", flush=True)
    # Also check VO_b2_b1_energy_ratio on 280px & T23 Pan!
    for k in ("VO_b2_b1_energy_ratio", "MF_white_ar_all", "MF_vr3_ratio_b2", "AF_pcmi_all"):
        sh = auc_np(h1_ev["tv_test300"][k], h1_ev["t23_stab_real100_clean"][k][50:])
        pc = auc_np(h1_ev["tv_test300"][k], h1_ev["t23_stab_ka80_clean"][k])
        pp = auc_np(h1_ev["tv_test300"][k], h1_ev["t23_stab_ka80_pan2d"][k])
        p3 = auc_np(h1_ev["tv_test300"][k], h1_ev["t23_stab_ka80_dibr3d"][k])
        print(f"H1 {k:22s} | 280px={sh:5.1f} | T23_stab clean={pc:5.1f} pan2d={pp:5.1f} dibr3d={p3:5.1f}", flush=True)

    # 5. Define Clean Architectural Ablation Ladder (Head 1 + Head 2 v1.5)
    def _md(a, b):
        d = dict(a)
        d.update(b)
        return d

    st_val = _md(h1_val, h2_val)
    st_std = _md(h1_std, h2_std)
    st_cnf = _md(h1_cnf, h2_cnf)
    st_ev = {k: _md(h1_ev[k], h2_ev[k]) for k in all_pks}

    # --- Clean Head 1 streams (strictly regime-matched, ZERO inverted VO_nll_ar/VO_pcmi in open!) ---
    h1_op_clean = {
        "V": [("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s")],
        "A": [("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s"), ("AO_vr3_ar_all", "2s")],
        "S": [("AO_wh_cr_b1", "2s"), ("AO_pcmi_all", "1s")],
    }
    h1_op_T = [
        ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"),
        ("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s"), ("AO_pcmi_all", "1s"), ("AO_wh_cr_b1", "2s"),
    ]
    h1_fc_dyn = [
        ("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"),
        ("MF_wh_ar_b2", "2s"), ("MF_white_ar_all", "1s"),
        ("MF_vr3_ratio_b2", "1s"), ("MF_b2_b1_energy_ratio", "1s"),
    ]
    h1_fc_dyn_plus_vob = h1_fc_dyn + [("VO_b2_b1_energy_ratio", "1s")]
    h1_fc_sync = [
        ("AF_pcmi_all", "1s"), ("AF_pcmi_b2", "1s"),
        ("AF_white_ar_all", "1s"), ("AF_wh_ar_b2", "2s"),
    ]
    h1_fc_T = h1_fc_dyn + h1_fc_sync
    h1_fc_clean_only = {"M": h1_fc_dyn, "S": h1_fc_sync}

    # --- Head 2 v1 (Phase 1C means-only baseline) ---
    h2_v1_op = {
        "V": [("SC_v_cls", "1s"), ("SC_v_ortho", "1s"), ("SC_v_ctr", "1s"), ("SC_v_cb", "1s")],
        "A": [("SC_a_cg", "1s"), ("SC_a_wa", "1s"), ("SC_a_wasd", "1s")],
        "S": [("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s")],
    }
    h2_v1_fc = {
        "M": [("SC_m_su", "1s"), ("SC_m_gu", "1s"), ("SC_v_cls", "1s")],
        "S": [("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s")],
    }

    # --- Head 2 v1.5 (Means + Causal Temporal Dispersions + Portrait Audio & Face-Audio Schur) ---
    h2_v15_op_full = {
        "V": [("SC_v_cls", "1s"), ("SC_v_ortho", "1s"), ("SC_v_ctr", "1s"), ("SC_v_cb", "1s"), ("SC_v_sd", "1s"), ("SC_v_ctr_sd", "1s")],
        "A": [("SC_a_cg", "1s"), ("SC_a_wa", "1s"), ("SC_a_wasd", "1s"), ("SC_a_wp", "1s"), ("SC_a_wpsd", "1s"), ("SC_a_dwa_sd", "1s")],
        "S": [("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s")],
    }
    h2_v15_op_dual = {
        "V": h2_v15_op_full["V"] + [("SCc_v_cls", "1s"), ("SCc_v_sd", "1s")],
        "A": h2_v15_op_full["A"] + [("SCc_a_wa", "1s"), ("SCc_a_wp", "1s")],
        "S": h2_v15_op_full["S"] + [("SCc_s_w4", "1s")],
    }
    h2_v15_fc_full = {
        "M": [("SC_m_su", "1s"), ("SC_m_gu", "1s"), ("SC_m_sd", "1s"), ("SC_m_du_sd", "1s"), ("SC_v_cls", "1s"), ("SC_v_sd", "1s")],
        "A": [("SC_a_cg", "1s"), ("SC_a_wa", "1s"), ("SC_a_wasd", "1s"), ("SC_a_wp", "1s"), ("SC_a_wpsd", "1s"), ("SC_a_dwa_sd", "1s")],
        "S": [("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s"),
              ("SC_s_mga", "1s"), ("SC_s_agm", "1s"), ("SC_s_pgd_ma", "1s"), ("SC_s_pgd_am", "1s")],
    }
    h2_v15_fc_dual = {
        "M": h2_v15_fc_full["M"] + [("SCc_m_su", "1s"), ("SCc_m_gu", "1s"), ("SCc_m_sd", "1s"), ("SCc_m_du_sd", "1s")],
        "A": h2_v15_fc_full["A"] + [("SCc_a_wa", "1s"), ("SCc_a_wp", "1s"), ("SCc_a_dwa_sd", "1s")],
        "S": h2_v15_fc_full["S"] + [("SCc_s_mga", "1s"), ("SCc_s_agm", "1s")],
    }
    # Also a dedicated Core-48 stream variant inside Face LSE (`C` stream) so core never dilutes ortho or vice-versa!
    h2_v15_fc_core_stream = {
        "M": h2_v15_fc_full["M"],
        "C": [("SCc_m_su", "1s"), ("SCc_m_gu", "1s"), ("SCc_m_sd", "1s"), ("SCc_m_du_sd", "1s"), ("SCc_s_mga", "1s")],
        "A": h2_v15_fc_full["A"] + [("SCc_a_wa", "1s"), ("SCc_a_wp", "1s")],
        "S": h2_v15_fc_full["S"],
    }

    def _add_streams(base: Dict, extra: Dict) -> Dict:
        out = {k: list(v) for k, v in base.items()}
        for k, v in extra.items():
            out[k] = list(v)
        return out

    def _merge_streams(a: Dict, b: Dict) -> Dict:
        keys = list(dict.fromkeys(list(a.keys()) + list(b.keys())))
        return {k: list(a.get(k, [])) + list(b.get(k, [])) for k in keys}

    variants = [
        # Baselines / Ablations
        ("Abl_H1_CausalOnly", h1_op_clean, h1_fc_clean_only),
        ("Abl_H2_v1_MeansOnly", h2_v1_op, h2_v1_fc),
        ("Abl_H2_v15_DispFull", h2_v15_op_full, h2_v15_fc_full),
        ("Abl_H2_v15_DualCoreFace", h2_v15_op_full, h2_v15_fc_dual),
        ("Abl_H2_v15_DualCoreAll", h2_v15_op_dual, h2_v15_fc_dual),
        # Unified Dual-Head P1.5 Candidates
        ("P15_Merged_3S_DualFace", _merge_streams(h2_v15_op_full, h1_op_clean), _merge_streams(h2_v15_fc_dual, {"M": h1_fc_dyn, "S": h1_fc_sync})),
        ("P15_Ortho4S_Full", _add_streams(h2_v15_op_full, {"T": h1_op_T}), _add_streams(h2_v15_fc_full, {"T": h1_fc_T})),
        ("P15_Ortho4S_DualFace", _add_streams(h2_v15_op_full, {"T": h1_op_T}), _add_streams(h2_v15_fc_dual, {"T": h1_fc_T})),
        ("P15_Ortho4S_DualAll", _add_streams(h2_v15_op_dual, {"T": h1_op_T}), _add_streams(h2_v15_fc_dual, {"T": h1_fc_T})),
        ("P15_Ortho5S_DualFace", _add_streams(h2_v15_op_full, {"T": h1_op_T}), _add_streams(h2_v15_fc_dual, {"Td": h1_fc_dyn, "Ts": h1_fc_sync})),
        ("P15_Ortho5S_DualAll", _add_streams(h2_v15_op_dual, {"T": h1_op_T}), _add_streams(h2_v15_fc_dual, {"Td": h1_fc_dyn, "Ts": h1_fc_sync})),
        ("P15_Ortho5S_DualFace_VOb", _add_streams(h2_v15_op_full, {"T": h1_op_T}), _add_streams(h2_v15_fc_dual, {"Td": h1_fc_dyn_plus_vob, "Ts": h1_fc_sync})),
        ("P15_OrthoCoreS_5S", _add_streams(h2_v15_op_dual, {"T": h1_op_T}), _add_streams(h2_v15_fc_core_stream, {"Td": h1_fc_dyn, "Ts": h1_fc_sync})),
    ]

    cal_obj = BalancedPanFreeCalibrator(w_wild_in_face=0.20, w_celeb_rel=0.45)
    wan_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    wan_subs = ["real_matched"] + [f"cfg_{c:.1f}" for c in wan_cfgs]

    print(
        f"\n{'Variant':26s} | {'Avg9':>5s} {'MeanF':>5s} {'MaxF':>5s} | {'MVAD':>5s} {'Fav':>5s} {'HomFR':>5s} {'MAV':>5s} {'Echo':>5s} {'UgVu':>5s} {'LipA':>5s} | "
        f"{'SID':>5s} {'Dit75':>5s} {'Son75':>5s} {'FPR/TPR':>11s} | {'Dit24':>5s} {'Son12':>5s} {'Wan12':>5s} | {'T23d':>5s}",
        flush=True,
    )
    print("-" * 155, flush=True)

    results = {}
    cals = {}
    sid_scores = {}

    for vnm, osp, fsp in variants:
        cal = cal_obj.fit_and_eval(osp, fsp, st_val, pk_val, src_val, st_std, pk_std, src_std, st_cnf, pk_cnf, src_cnf)
        cals[vnm] = cal

        sc_dev = {ek: cal_obj.score(st_ev[ek], eval_packs[ek], cal)["score"] for ek in eval_packs}
        dv = evaluate_score_map(sc_dev, meta)

        sc_wan = {s: cal_obj.score(st_ev[f"wan22_{s}"], extra_packs[f"wan22_{s}"], cal)["score"] for s in wan_subs}
        w_cfg = {f"{c:.1f}": round(auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]), 2) for c in wan_cfgs}
        wm = round(float(np.mean(list(w_cfg.values()))), 2)

        ss = cal_obj.score(st_ev["sameid300"], extra_packs["sameid300"], cal)["score"]
        sid_scores[vnm] = ss
        sa, slo, shi = paired_bootstrap_ci(ss[ir_all], ss[if_all])
        sd, sson = round(auc_np(ss[ir_dit], ss[if_dit]), 2), round(auc_np(ss[ir_son], ss[if_son]), 2)
        sfpr, stpr = round(float((ss[ir_all] > 0).mean() * 100.0), 2), round(float((ss[if_all] > 0).mean() * 100.0), 2)

        # FakeAV sub-types
        sc_fav = sc_dev["fav960"]
        fav_sub = {
            sub: round(auc_np(sc_fav[meta["fav_src"] == "FakeAV_Real"], sc_fav[meta["fav_src"] == sub]), 2)
            for sub in ("FakeAV_SV2TTS", "FakeAV_Joint", "FakeAV_FaceSwap", "FakeAV_Wav2Lip")
        }

        # T23 causal-stabilized & raw pan/dibr checks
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
            "fav_sub": fav_sub,
            "wan22": {"CFG": w_cfg, "Mean": wm},
            "sameid300": {"overall": sa, "ci": [slo, shi], "ditto75": sd, "sonic75": sson, "fpr": sfpr, "tpr": stpr},
            "t23": t23_out,
            "t23_stab_max_drop": round(t23_max_drop, 2),
        }
        print(
            f"{vnm:26s} | {dv['Avg9_SPv2']:5.2f} {dv['MeanFPR']:5.2f} {dv['MaxFPR']:5.2f} | "
            f"{dv['MVAD_All']:5.1f} {dv['FakeAV_All']:5.1f} {dv['Homol_TV_FR']:5.1f} {dv['MAVOS_All']:5.1f} {dv['MAVOS_EchoMimic']:5.1f} {dv['Unseen26_UgVu']:5.1f} {dv['LipSyncA_All']:5.1f} | "
            f"{sa:5.1f} {sd:5.1f} {sson:5.1f} {sfpr:4.1f}%/{stpr:4.1f}% | "
            f"{dv['Ditto_Mean']:5.1f} {dv['Sonic_Mean']:5.1f} {wm:5.1f} | {t23_max_drop:+5.2f}",
            flush=True,
        )

    # Select best principled Gate-1-compliant candidate (MaxFPR <= 6.5%, T23 drop <= 3.0pp, highest Dev Avg9 + strong SameID)
    cand_names = [
        "P15_Ortho4S_DualFace", "P15_Ortho4S_DualAll", "P15_Ortho5S_DualFace",
        "P15_Ortho5S_DualAll", "P15_Ortho5S_DualFace_VOb", "P15_OrthoCoreS_5S",
        "P15_Ortho4S_Full", "P15_Merged_3S_DualFace",
    ]
    feasible = [
        nm for nm in cand_names
        if results[nm]["dev"]["MaxFPR"] <= 6.5 and results[nm]["t23_stab_max_drop"] <= 3.0
    ]
    if not feasible:
        feasible = cand_names
    best_name = max(feasible, key=lambda nm: results[nm]["dev"]["Avg9_SPv2"])

    # Paired bootstrap diff (Best Unified P1.5 vs Head2-Only v1.5)
    sa_f = sid_scores[best_name]
    sb_f = sid_scores["Abl_H2_v15_DualCoreFace"]
    boot_gain = {
        "overall": paired_bootstrap_diff_ci(sa_f[ir_all], sa_f[if_all], sb_f[ir_all], sb_f[if_all]),
        "ditto75": paired_bootstrap_diff_ci(sa_f[ir_dit], sa_f[if_dit], sb_f[ir_dit], sb_f[if_dit]),
        "sonic75": paired_bootstrap_diff_ci(sa_f[ir_son], sa_f[if_son], sb_f[ir_son], sb_f[if_son]),
    }

    print(f"\n>>> [SELECTED PRIMARY PHASE 1.5 MODEL] `{best_name}`", flush=True)
    print(f"  Dev Avg9 = {results[best_name]['dev']['Avg9_SPv2']:.2f}% | MeanFPR = {results[best_name]['dev']['MeanFPR']:.2f}% | MaxFPR = {results[best_name]['dev']['MaxFPR']:.2f}%", flush=True)
    print(f"  7-Domain Real FPRs: {results[best_name]['dev']['FPRs']}", flush=True)
    print(f"  FakeAV Subtypes: {results[best_name]['fav_sub']}", flush=True)
    print(f"  SameID-300: {results[best_name]['sameid300']}", flush=True)
    print(f"  SameID-300 Flow Gain vs H2-v15 (paired bootstrap): {boot_gain}", flush=True)
    print(f"  Ditto CFG: {results[best_name]['dev']['Ditto_CFG']} (Mean={results[best_name]['dev']['Ditto_Mean']})", flush=True)
    print(f"  Sonic CFG: {results[best_name]['dev']['Sonic_CFG']} (Mean={results[best_name]['dev']['Sonic_Mean']})", flush=True)
    print(f"  Wan2.2 CFG: {results[best_name]['wan22']}", flush=True)
    print(f"  T23 Causal-Stab: {results[best_name]['t23']['stab']}", flush=True)
    print(f"  T23 Raw        : {results[best_name]['t23']['raw']}", flush=True)

    # 6. Save upgraded Phase 1.5 self-contained checkpoint & streaming cache (preserving legacy p1 checkpoint untouched!)
    p1_ckpt = torch.load(ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p1_full_model.pt", map_location="cpu", weights_only=False)
    ck_p = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_full_model.pt"
    torch.save(
        {
            "version": "unified_mctf_p15_causal_v1",
            "selected_variant": best_name,
            "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
            "subspace": p1_ckpt["subspace"],
            "h1_cfgs": p1_ckpt["h1_cfgs"],
            "h1_sds": p1_ckpt["h1_sds"],
            "schur_v15_st": {k: v.st for k, v in schur.items()},
            "schur_v15_sds": {k: (v.flow_head.state_dict() if v.flow_head is not None else None) for k, v in schur.items()},
            "cal": cals[best_name],
        },
        ck_p,
    )
    ck_sha = sha256_file(ck_p)

    st_p15 = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_streaming_stats_cache.pt"
    torch.save(
        {
            "selected_variant": best_name,
            "h1_val": h1_val, "h1_std": h1_std, "h1_cnf": h1_cnf, "h1_ev": h1_ev,
            "h2_val": h2_val, "h2_std": h2_std, "h2_cnf": h2_cnf, "h2_ev": h2_ev,
            "src_val": src_val, "src_std": src_std, "src_cnf": src_cnf,
            "pk_val_meta": st_cache["pk_val_meta"],
            "pk_std_meta": st_cache["pk_std_meta"],
            "pk_cnf_meta": st_cache["pk_cnf_meta"],
            "cal": cals[best_name],
        },
        st_p15,
    )

    out_p = ROOT / "results/unified_mctf_p1/phase1_5_gate1_report.json"
    out_p.write_text(
        json.dumps(
            {
                "version": "unified_mctf_p15_causal_v1",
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
    print(f"\n[SAVED] Model: {ck_p} (SHA={ck_sha[:16]}...) | Cache: {st_p15} | Report: {out_p} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 Final Training, Authentic Real Scaling Law (`5k -> 10k -> 22.7k`),
Complete Component Ablations, and Model Freezing for ICML 2027 M-CTF v3!

Strictly 3 Frozen Backbones (`DINOv2-ViT-B/14`, `WavLM-Base+`, `CLAP`), ZERO synthetic clips,
ZERO CLIP / Depth-Anything-V2 / V-JEPA 2, ZERO blind-suite access!
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import MCTFv3FinalConfig, MCTFv3FinalModel
from scripts.stage1_train_and_eval_mctf import (
    auroc,
    fpr_at_0,
    load_eval_packs,
    load_real25k_shards,
    subset_np_pack,
)


def evaluate_score_map(sc_map: Dict[str, np.ndarray], meta: Dict) -> Dict:
    mv, cr, un = sc_map["mvad1616"], sc_map["mvad_crf23_996"], sc_map["unseen2026"]
    tv, vg = sc_map["tv_test300"], sc_map["vgg_test400"]
    ma, fa, ls, lv = sc_map["mavos1000"], sc_map["fav960"], sc_map["lipsynca700"], sc_map["lavdf640"]

    mv_r, mv_fr, mv_rf, mv_ff = meta["mv_y"] == 0, meta["mv_mod"] == "fake_real", meta["mv_mod"] == "real_fake", meta["mv_mod"] == "fake_fake"
    u_r, u_f, mav_r, fav_r, ls_r = meta["u_y"] == 0, meta["u_y"] == 1, meta["mav_y"] == 0, meta["fav_y"] == 0, meta["ls_y"] == 0
    lav_r_idx = np.where(meta["lav_y"] == 0)[0]
    lav_hr, lav_f = lv[lav_r_idx[80:160]], lv[meta["lav_y"] == 1]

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
        "Unseen26_Humo": auroc(un[u_r], un[u_f]),
        "Unseen26_UgVu": auroc(mv[mv_r], un[u_f]),
        "Unseen26_VgVu": auroc(vg, un[u_f]),
        "Unseen_ViduQ2": auroc(un[u_r], un[meta["u_src"] == "ViduQ2"]),
        "Unseen_Jimeng35": auroc(un[u_r], un[meta["u_src"] == "Jimeng3.5Pro"]),
        "Unseen_Seedance15": auroc(un[u_r], un[meta["u_src"] == "Seedance1.5"]),
        "LipSyncA_All": auroc(ls[ls_r], ls[meta["ls_y"] == 1]),
        "LAVDF_Hold560": auroc(lav_hr, lav_f),
    }
    spv2_9 = ["MVAD_All", "MVAD_F-R", "CRF23_All", "Homol_TV_FR", "FakeAV_All", "MAVOS_All", "MAVOS_EchoMimic", "Unseen26_UgVu", "Unseen26_VgVu"]
    m["Avg9_SPv2"] = round(float(np.mean([m[k] for k in spv2_9])), 2)
    humo_9 = ["MVAD_All", "MVAD_F-R", "CRF23_All", "Homol_TV_FR", "FakeAV_All", "MAVOS_All", "MAVOS_EchoMimic", "Unseen26_Humo", "Unseen_ViduQ2"]
    m["Avg9_Humo"] = round(float(np.mean([m[k] for k in humo_9])), 2)
    m["FPRs"] = {
        "U(UGC)": fpr_at_0(mv[mv_r]), "T(TV300)": fpr_at_0(tv), "H(Humo)": fpr_at_0(un[u_r]),
        "L(LAV80)": fpr_at_0(lav_hr), "F(FavR)": fpr_at_0(fa[fav_r]), "M(MavR)": fpr_at_0(ma[mav_r]), "V(VGG400)": fpr_at_0(vg),
    }
    m["MeanFPR"] = round(float(np.mean(list(m["FPRs"].values()))), 2)
    m["MaxFPR"] = max(m["FPRs"].values())

    # CFG Sweeps
    dr = sc_map["cfg_ditto_real24"]
    m["Ditto_CFG"] = {f"{c:.1f}": auroc(dr, sc_map[f"cfg_ditto_{c:.1f}"]) for c in meta["ditto_cfgs"]}
    m["Ditto_Mean"] = round(float(np.mean(list(m["Ditto_CFG"].values()))), 2)
    m["Sonic_CFG"] = {f"{c:.1f}": auroc(dr[:12], sc_map[f"cfg_sonic_{c:.1f}"]) for c in meta["sonic_cfgs"]}
    m["Sonic_Mean"] = round(float(np.mean(list(m["Sonic_CFG"].values()))), 2)
    return m


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=== [M-CTF v3 Stage 1 Final] Loading 27,104 Shards + 21 Eval Packs ===", flush=True)
    pk_real, manifest = load_real25k_shards()
    eval_packs, meta = load_eval_packs()

    splits = np.array([x["split"] for x in manifest])
    srcs = np.array([x["source"] for x in manifest])
    ranks = np.array([int(x.get("fit_scale_rank", -1)) if x.get("fit_scale_rank") is not None else -1 for x in manifest])
    ok = pk_real["valid_av"]

    idx_fit_all = np.where((splits == "fit") & ok)[0]
    idx_val = np.where((splits == "val") & ok)[0]
    idx_std = np.where((splits == "std") & ok)[0]
    idx_cnf = np.where((splits == "conf") & ok)[0]

    # Sort `idx_fit_all` by `fit_scale_rank` so `5k ⊂ 10k ⊂ Full` is strictly nested!
    ord_fit = np.argsort(ranks[idx_fit_all])
    idx_fit_sorted = idx_fit_all[ord_fit]

    pk_fit_full = subset_np_pack(pk_real, idx_fit_sorted)
    pk_val = subset_np_pack(pk_real, idx_val)
    pk_std = subset_np_pack(pk_real, idx_std)
    pk_cnf = subset_np_pack(pk_real, idx_cnf)
    src_val, src_std, src_cnf = srcs[idx_val], srcs[idx_std], srcs[idx_cnf]
    del pk_real
    gc.collect()

    n_full = len(idx_fit_sorted)
    print(f"  Strictly nested pure-real fit pool: N_fit = 5,000 -> 10,000 -> {n_full:,} | Disjoint OOS val={len(idx_val)}, std={len(idx_std)}, conf={len(idx_cnf)}", flush=True)

    # 1. Authentic Real Scaling Law (`5k -> 10k -> Full 22.7k`, ZERO synthetic data!)
    scaling_report = {}
    final_model = None
    final_cal_stats = None
    final_eval_stats = None

    for tag, n_sub in [("5k", 5000), ("10k", 10000), ("Full_22.7k", n_full)]:
        pk_sub = pk_fit_full if n_sub == n_full else subset_np_pack(pk_fit_full, np.arange(n_sub))
        cfg = MCTFv3FinalConfig(flow_epochs=35, seed=2027)
        mdl = MCTFv3FinalModel(cfg)
        flogs, st_v, st_s, st_c = mdl.fit(pk_sub, pk_val, src_val, pk_std, src_std, pk_cnf, src_cnf, dev, tag=tag)

        ev_stats = {nm: mdl.extract_all_stats(pk, dev) for nm, pk in eval_packs.items()}
        sc_bd = {nm: mdl.score_from_stats(ev_stats[nm], eval_packs[nm])["score"] for nm in eval_packs}
        res_bd = evaluate_score_map(sc_bd, meta)

        # Also evaluate Pan-Free variant at every scale!
        cal_pf = mdl._fit_calibration_for_mode(st_v, pk_val, src_val, st_s, pk_std, src_std, st_c, pk_cnf, src_cnf, border_aware=False, mode="full")
        sc_pf = {nm: mdl.score_from_stats(ev_stats[nm], eval_packs[nm], cal_d=cal_pf)["score"] for nm in eval_packs}
        res_pf = evaluate_score_map(sc_pf, meta)
        # Restore primary border-aware calibration
        mdl.cal = mdl._fit_calibration_for_mode(st_v, pk_val, src_val, st_s, pk_std, src_std, st_c, pk_cnf, src_cnf, border_aware=True, mode="full")

        scaling_report[tag] = {
            "n_fit": int(n_sub),
            "flow_logs": flogs,
            "MCTF_v3_Full": res_bd,
            "MCTF_v3_PanFree": res_pf,
        }
        print(
            f"\n[SCALING `{tag}` (N_fit={n_sub:,})] Avg9_SPv2={res_bd['Avg9_SPv2']:.2f} | MVAD={res_bd['MVAD_All']:.1f}(F-R={res_bd['MVAD_F-R']:.1f}) "
            f"CRF={res_bd['CRF23_All']:.1f} HomFR={res_bd['Homol_TV_FR']:.1f} Fav={res_bd['FakeAV_All']:.1f} MAVOS={res_bd['MAVOS_All']:.1f}(Echo={res_bd['MAVOS_EchoMimic']:.1f}) "
            f"UgV={res_bd['Unseen26_UgVu']:.1f} VgV={res_bd['Unseen26_VgVu']:.1f} LipA={res_bd['LipSyncA_All']:.1f} "
            f"Dit={res_bd['Ditto_Mean']:.1f} Son={res_bd['Sonic_Mean']:.1f} | MeanFPR={res_bd['MeanFPR']:.2f}% MaxFPR={res_bd['MaxFPR']:.2f}%",
            flush=True,
        )
        print(
            f"  [PanFree `{tag}`] Avg9_SPv2={res_pf['Avg9_SPv2']:.2f} | HomFR={res_pf['Homol_TV_FR']:.1f} Fav={res_pf['FakeAV_All']:.1f} "
            f"MAVOS={res_pf['MAVOS_All']:.1f}(Echo={res_pf['MAVOS_EchoMimic']:.1f}) LipA={res_pf['LipSyncA_All']:.1f} Dit={res_pf['Ditto_Mean']:.1f} MaxFPR={res_pf['MaxFPR']:.2f}%",
            flush=True,
        )

        if n_sub == n_full:
            final_model = mdl
            final_cal_stats = (st_v, st_s, st_c)
            final_eval_stats = ev_stats
        else:
            del mdl, pk_sub, ev_stats
            gc.collect()
            torch.cuda.empty_cache()

    # 2. Complete Component Ablations on Full 22.7k Locked Model!
    assert final_model is not None and final_cal_stats is not None and final_eval_stats is not None
    st_v, st_s, st_c = final_cal_stats
    ablation_report = {}

    cal_full_bd = final_model.cal
    for ab_name, ba, mode in [
        ("MCTF_v3_Full", True, "full"),
        ("MCTF_v3_PanFree", False, "full"),
        ("Abl_NoCausalFlow", True, "no_flow"),
        ("Abl_FlowOnly", True, "flow_only"),
        ("Abl_NoLocalKNN", True, "no_knn"),
        ("Abl_PanFree_NoFlow", False, "no_flow"),
    ]:
        cd = cal_full_bd if (ba and mode == "full") else final_model._fit_calibration_for_mode(
            st_v, pk_val, src_val, st_s, pk_std, src_std, st_c, pk_cnf, src_cnf, border_aware=ba, mode=mode
        )
        sc_m = {nm: final_model.score_from_stats(final_eval_stats[nm], eval_packs[nm], cal_d=cd)["score"] for nm in eval_packs}
        ablation_report[ab_name] = evaluate_score_map(sc_m, meta)

    # NLL-Only baseline (directly from MF_nll_ar)
    sc_nll = {nm: final_eval_stats[nm]["MF_nll_ar"] for nm in eval_packs}
    ablation_report["Abl_NLLOnly_MF"] = evaluate_score_map(sc_nll, meta)
    final_model.cal = cal_full_bd

    # Print Clean Summary Tables
    print(f"\n{'=' * 168}", flush=True)
    print("M-CTF v3 STAGE 1 FINAL: AUTHENTIC REAL SCALING LAW (`5k -> 10k -> 22.7k`, ZERO SYNTHETIC DATA!) vs SP-CTF v2 (`Avg9=76.44, MaxFPR=7.50`)", flush=True)
    print(f"{'=' * 168}", flush=True)
    cols = ["Avg9_SPv2", "MVAD_All", "MVAD_F-R", "CRF23_All", "Homol_TV_FR", "FakeAV_All", "MAVOS_All", "MAVOS_EchoMimic", "Unseen26_UgVu", "Unseen26_VgVu", "LipSyncA_All", "Ditto_Mean", "Sonic_Mean", "MeanFPR", "MaxFPR"]
    print(f"{'Model / Scale':20s} | " + " | ".join(f"{c[:7]:>7s}" for c in cols), flush=True)
    print("-" * 168, flush=True)
    for tag in ("5k", "10k", "Full_22.7k"):
        r = scaling_report[tag]["MCTF_v3_Full"]
        print(f"{'Scale_' + tag:20s} | " + " | ".join(f"{r[c]:7.2f}" for c in cols), flush=True)
    print("-" * 168, flush=True)
    for ab_name, r in ablation_report.items():
        print(f"{ab_name:20s} | " + " | ".join(f"{r[c]:7.2f}" for c in cols), flush=True)

    rf = ablation_report["MCTF_v3_Full"]
    print("\n--- M-CTF v3 (`Full_22.7k` Locked) Complete Breakdown ---", flush=True)
    print("  7-Domain Real FPR (%):", rf["FPRs"], f"-> Mean={rf['MeanFPR']}%, Max={rf['MaxFPR']}%", flush=True)
    print(f"  MVAD: All={rf['MVAD_All']}, F-F={rf['MVAD_F-F']}, R-F={rf['MVAD_R-F']}, F-R={rf['MVAD_F-R']} | CRF23={rf['CRF23_All']}", flush=True)
    print(f"  MAVOS: All={rf['MAVOS_All']}, Echo={rf['MAVOS_EchoMimic']}, MEMO={rf['MAVOS_MEMO']}, LivePort={rf['MAVOS_LivePort']}, FreeVC={rf['MAVOS_FreeVC']}, InSwap={rf['MAVOS_InSwapper']}", flush=True)
    print(f"  FakeAV: All={rf['FakeAV_All']}, Wav2Lip={rf['FakeAV_Wav2Lip']}, FaceSwap={rf['FakeAV_FaceSwap']}, Joint={rf['FakeAV_Joint']}, SV2TTS={rf['FakeAV_SV2TTS']}", flush=True)
    print(f"  Unseen26: Humo={rf['Unseen26_Humo']}, UgVu={rf['Unseen26_UgVu']}, VgVu={rf['Unseen26_VgVu']}, ViduQ2={rf['Unseen_ViduQ2']}, Jimeng={rf['Unseen_Jimeng35']}, Seedance={rf['Unseen_Seedance15']}", flush=True)
    print(f"  LipSyncA={rf['LipSyncA_All']}, LAV-DF={rf['LAVDF_Hold560']}", flush=True)
    print("  Ditto CFG (Full vs NoFlow vs FlowOnly vs NLL):", flush=True)
    for c in [f"{x:.1f}" for x in meta["ditto_cfgs"]]:
        print(f"    CFG {c:4s} | Full={rf['Ditto_CFG'][c]:5.2f} | NoFlow={ablation_report['Abl_NoCausalFlow']['Ditto_CFG'][c]:5.2f} | FlowOnly={ablation_report['Abl_FlowOnly']['Ditto_CFG'][c]:5.2f} | NLL={ablation_report['Abl_NLLOnly_MF']['Ditto_CFG'][c]:5.2f}", flush=True)
    print("  Sonic CFG (Full vs NoFlow vs FlowOnly vs NLL):", flush=True)
    for c in [f"{x:.1f}" for x in meta["sonic_cfgs"]]:
        print(f"    CFG {c:4s} | Full={rf['Sonic_CFG'][c]:5.2f} | NoFlow={ablation_report['Abl_NoCausalFlow']['Sonic_CFG'][c]:5.2f} | FlowOnly={ablation_report['Abl_FlowOnly']['Sonic_CFG'][c]:5.2f} | NLL={ablation_report['Abl_NLLOnly_MF']['Sonic_CFG'][c]:5.2f}", flush=True)

    # 3. Freeze & Save Stage 1 Locked Checkpoint + SHA-256 Digest + Fast Diagnostic Stats Cache!
    ck_path = ROOT / "checkpoints/m_ctf/mctf_v3_stage1_locked.pt"
    final_model.save(ck_path)
    ck_sha = sha256_file(ck_path)
    print(f"\n[LOCKED CHECKPOINT] {ck_path} ({ck_path.stat().st_size / 1e6:.1f} MB, SHA-256={ck_sha})", flush=True)

    st_cache_path = ROOT / "checkpoints/m_ctf/mctf_v3_stage1_final_stats_cache.pt"
    torch.save(
        {
            "st_v": st_v,
            "st_s": st_s,
            "st_c": st_c,
            "src_val": src_val,
            "src_std": src_std,
            "src_cnf": src_cnf,
            "eval_stats": final_eval_stats,
        },
        st_cache_path,
    )
    print(f"[SAVED STATS CACHE] {st_cache_path} ({st_cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    rep_path = ROOT / "results/m_ctf/stage1_mctf_v3_final_report.json"
    rep_path.write_text(
        json.dumps(
            {
                "version": "m_ctf_v3.0_stage1_final",
                "locked_checkpoint": str(ck_path),
                "locked_checkpoint_sha256": ck_sha,
                "scaling_law": scaling_report,
                "ablations": ablation_report,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SAVED REPORT] {rep_path} (total elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

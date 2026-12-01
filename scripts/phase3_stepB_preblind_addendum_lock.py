#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 3 Step B: Pre-Blind Protocol Addendum, Dependency Snapshot & RFC-3161 Lock.

Executed AFTER Step A post-lock Dev diagnostics complete and STRICTLY BEFORE downloading,
generating, or evaluating ANY clip of `Hallo3` or `LTX-2`!

Verifies:
  1. All 15 SHA-256 digests from Gate 2 Pre-Lock (`0x0AD3CCC7`) remain 100% bit-exact.
  2. ZERO `Hallo3` or `LTX-2` files exist anywhere in `data/`, `cache/`, `checkpoints/`, or `results/`.
  3. Hashes Step A diagnostics report, Theorem-2-exact excess streaming calibrator `v2`, and all
     imported runtime module dependencies (`m_ctf.py`, `m_ctf_v3.py`, `m_ctf_final.py`, `ego_stabilizer.py`,
     `rq_spline_ctf.py`, `face_detection_yunet_2023mar.onnx`) + exact Python/PyTorch/Transformers versions.
  4. Pre-registers exact Phase 3 sample sizes, speaker/source matching, codec harmonization, operating
     thresholds (`alpha=5%` primary, `alpha=10%` secondary, `M4a_ConstOrderStat`, `M4b_ExcessOrderStat`),
     and external baselines (`ReStraV`, `AVH-Align`, `SpeechForensics`, `AVAD`, `D3`, `DeMamba`, `Open-AVFF`),
     and seals the addendum with an official RFC-3161 timestamp receipt.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import transformers

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import TAU_95, _sp
from scripts.phase2_t24_gate2_prelock import request_rfc3161_timestamp, sha256_file

OUT_DIR = ROOT / "results/unified_mctf_p1"
Z_90 = 1.2815515655446004
THR_ALPHA_10 = float(_sp(np.array([Z_90]))[0] - _sp(np.array([TAU_95]))[0])


def audit_full_quarantine() -> Dict:
    forbidden = ("hallo3", "ltx2", "ltx_2", "ltx-2")
    dirs = [ROOT / "data", ROOT / "cache", ROOT / "checkpoints", ROOT / "results"]
    hits: List[str] = []
    scanned = 0
    for d in dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            scanned += 1
            nm = p.name.lower()
            if "prelock" in nm or "preblind_addendum" in nm:
                continue
            if any(tok in nm for tok in forbidden):
                hits.append(str(p))
    assert len(hits) == 0, f"Quarantine violated before Step B Addendum: {hits}"
    return {"scanned_paths": scanned, "hits": 0, "quarantine_intact": True}


def main() -> None:
    print("=== [Phase 3 Step B] Pre-Blind Protocol Addendum & Dependency Snapshot Lock ===", flush=True)

    # 1. Verify original Gate 2 manifest (15/15 files bit-exact!)
    g2_man_path = OUT_DIR / "unified_mctf_v2_gate2_prelock_manifest.json"
    g2_man = json.loads(g2_man_path.read_text())
    for rel, expected_sha in g2_man["files_sha256"].items():
        cur_sha = sha256_file(ROOT / rel)
        assert cur_sha == expected_sha, f"Gate 2 locked file modified! {rel}: {cur_sha} != {expected_sha}"
    print(f"[PASS Gate 2 Continuity] All {len(g2_man['files_sha256'])}/15 Gate 2 pre-locked files are 100% bit-identical!", flush=True)

    # 2. Full Quarantine Check (including `data/`)
    q_info = audit_full_quarantine()
    print(f"[PASS Full Quarantine] Scanned {q_info['scanned_paths']} paths across data/cache/checkpoints/results -> 0 Hallo3/LTX-2 contact!", flush=True)

    # 3. Verify Step A Outputs Exist & Hash Additional Dependencies
    stepA_json = OUT_DIR / "phase2_stepA_postlock_diagnostics_report.json"
    stream_v2_ckpt = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p2_streaming_calibrator_v2_excess.pt"
    assert stepA_json.exists() and stream_v2_ckpt.exists(), "Step A outputs missing!"
    stepA_data = json.loads(stepA_json.read_text())

    dep_files = [
        "results/unified_mctf_p1/unified_mctf_v2_gate2_prelock_manifest.json",
        "results/unified_mctf_p1/unified_mctf_v2_gate2_prelock_manifest.tsr",
        "results/unified_mctf_p1/phase2_stepA_postlock_diagnostics_report.json",
        "checkpoints/unified_mctf_p1/unified_mctf_p2_streaming_calibrator_v2_excess.pt",
        "scripts/phase2_stepA_postlock_diagnostics_and_5k.py",
        "causal_av_jepa/m_ctf.py",
        "causal_av_jepa/m_ctf_v3.py",
        "causal_av_jepa/m_ctf_final.py",
        "causal_av_jepa/ego_stabilizer.py",
        "causal_av_jepa/rq_spline_ctf.py",
        "models/face_detection_yunet_2023mar.onnx",
        "models/dinov2-base/config.json",
        "models/wavlm-base-plus/config.json",
        "models/larger_clap_general/config.json",
        "data/mctf_stage1_real_pool/real_pool_manifest.json",
    ]
    dep_sha256 = {rel: sha256_file(ROOT / rel) for rel in dep_files}

    t22_th = stepA_data["stepA2_t22_theorem2_excess_and_lavdf_changepoint"]["thresholds"]

    addendum = {
        "version": "unified_mctf_v2_phase3_preblind_addendum_v1",
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "parent_gate2_manifest_sha256": sha256_file(g2_man_path),
        "quarantine_audit_including_data": q_info,
        "runtime_environment_snapshot": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "preregistered_blind_suites": {
            "P3_T1A_Hallo3_SameID_Blind_100": {
                "generator_repo": "fudan-generative-ai/hallo3 (CogVideoX-5B-I2V Video DiT)",
                "n_speakers": 50,
                "n_total_clips": 100,
                "pairing_design": "50 brand-new CelebV-HQ speakers (seed=20270301, 0 YouTube-ID overlap with Fit/Val/Std/Conf, SameID-300, THB-600, and CFG-Sweep); each speaker paired 1:1 with Hallo3 driven by exact speaker Frame-0 PNG + exact speaker 16kHz speech WAV.",
                "codec_standardization": "Both real and fake symmetrically normalized to 512x512, 25fps, 4.0s, H.264 CRF=23 yuv420p, 16kHz mono AAC 96k.",
                "primary_hypotheses": [
                    "H1: Speaker-paired AUROC difference (Unified_MCTF_v2 - Head2_SchurOnly) via 10,000 speaker-cluster bootstrap.",
                    "H2: Overall AUROC & frozen-threshold FPR/TPR vs real-only external baselines (ReStraV, AVH-Align, SpeechForensics, AVAD, D3) and supervised references (DeMamba, Open-AVFF).",
                ],
            },
            "P3_T1B_LTX2_JointAV_Blind_120": {
                "generator_repo": "diffusers/LTX-2.3-Diffusers (LTX2Pipeline native joint audio-video DiT)",
                "n_fakes": 60,
                "n_reals": 60,
                "n_total_clips": 120,
                "composition": "30 native joint AV human-speech/talking prompts (seed=20270400+i) + 30 native joint AV open-scene physical/acoustic prompts (seed=20270500+i), paired 1:1 against 30 unseen CelebV-HQ talking reals + 30 unseen VGGSound/HarmonySet open-scene reals (0 overlap with Fit/Val/Std/Conf/Dev).",
                "codec_standardization": "All 120 clips symmetrically encoded to 512x512, 25fps, 4.0s, H.264 CRF=23 yuv420p, 16kHz mono AAC 96k.",
            },
            "P3_T2_Lineage_Tagged_Prior_Locked_Blinds": [
                {"suite": "Open-T2AV-Blind-600", "n": 600, "lineage_note": "Prior-locked Stage 4 suite; report real-source lineage explicitly."},
                {"suite": "Homol-Avatar-Blind-600", "n": 600, "lineage_note": "Prior-locked Stage 4 avatar suite; report real-source lineage explicitly."},
                {"suite": "Unseen-T2AV-2026-Blind-300", "n": 300, "lineage_note": "Prior-locked v3 2026 T2AV suite."},
                {"suite": "DFDC-Blind-600", "n": 600, "lineage_note": "Prior-locked wild face-swap/synthesis suite."},
            ],
        },
        "locked_evaluation_operating_points": {
            "offline_primary_alpha05_threshold": 0.0,
            "offline_secondary_alpha10_threshold": round(THR_ALPHA_10, 6),
            "streaming_4s_const_orderstat_alpha05": t22_th["q4_const_orderstat_596"],
            "streaming_4s_excess_orderstat_alpha05": t22_th["delta4_excess_orderstat_596"],
            "streaming_4s_inner_tau_base": {
                "q_in_open": t22_th["q_in_open_inner893"],
                "q_in_face": t22_th["q_in_face_inner893"],
            },
        },
        "dependencies_sha256": dep_sha256,
    }

    add_path = OUT_DIR / "unified_mctf_v2_phase3_preblind_addendum.json"
    tsq_path = OUT_DIR / "unified_mctf_v2_phase3_preblind_addendum.tsq"
    tsr_path = OUT_DIR / "unified_mctf_v2_phase3_preblind_addendum.tsr"
    add_path.write_text(json.dumps(addendum, indent=2, sort_keys=True))
    add_sha = sha256_file(add_path)
    tsa_info = request_rfc3161_timestamp(add_path, tsq_path, tsr_path)
    (OUT_DIR / "unified_mctf_v2_phase3_preblind_addendum_verification.json").write_text(
        json.dumps({"addendum_sha256": add_sha, "rfc3161_receipt": tsa_info}, indent=2)
    )
    print(
        f"\n=== [STEP B PRE-BLIND ADDENDUM LOCKED] ===\n"
        f"  Addendum SHA256        : {add_sha}\n"
        f"  RFC-3161 TSA Authority : {tsa_info['tsa_authority']} ({tsa_info['timestamp_line']} | {tsa_info['serial_line']})\n"
        f"  Receipt File           : {tsr_path} ({tsa_info['tsr_size_bytes']} bytes)",
        flush=True,
    )


if __name__ == "__main__":
    main()

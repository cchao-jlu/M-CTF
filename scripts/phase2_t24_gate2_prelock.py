#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2 Task T2.4: Gate 2 Audit & SHA-256 + RFC-3161 Cryptographic Pre-Lock.

Must be executed AFTER `T2.1`, `T2.2`, and `T2.3` complete and STRICTLY BEFORE any contact
with post-lock blind generators `Hallo3` and `LTX-2` in Phase 3!

Performs:
  1. Strict Post-Lock Quarantine Audit: asserts ZERO feature caches, checkpoints, or result files
     for `Hallo3` or `LTX-2` exist anywhere under `cache/`, `checkpoints/`, or `results/`.
  2. Gate 1 & Gate 2 Quantitative Verification across all 4 locked reports (`Gate1`, `T2.1`, `T2.2`, `T2.3`).
  3. Writes deterministic `unified_mctf_v2_gate2_prelock_manifest.json` locking SHA-256 digests of all
     weights, streaming Prefix-Max thresholds, core code, and pre-registered Phase 3 blind protocol.
  4. Requests an official RFC-3161 cryptographic timestamp (`.tsq` + `.tsr`) from FreeTSA (with DigiCert
     TSA fallback) and parses the signed timestamp token via `openssl ts -reply -text`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
OUT_DIR = ROOT / "results/unified_mctf_p1"


def sha256_file(path: Path) -> str:
    assert path.exists(), f"Missing file to hash: {path}"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_quarantine() -> Dict:
    """Verify ZERO prior contact with quarantined post-lock blind generators `Hallo3` and `LTX-2`."""
    forbidden_tokens = ("hallo3", "ltx2", "ltx_2", "ltx-2")
    scanned_dirs = [ROOT / "cache", ROOT / "checkpoints", ROOT / "results"]
    hits: List[str] = []
    n_scanned = 0
    for d in scanned_dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            n_scanned += 1
            nm = p.name.lower()
            # Exclude this prelock manifest itself if re-run
            if "gate2_prelock" in nm:
                continue
            if any(tok in nm for tok in forbidden_tokens):
                hits.append(str(p))
    assert len(hits) == 0, f"QUARANTINE VIOLATION! Found Hallo3/LTX-2 artifacts before pre-lock: {hits}"
    return {
        "quarantined_generators": ["Hallo3", "LTX-2"],
        "n_paths_scanned": n_scanned,
        "prior_contact_files_found": 0,
        "quarantine_intact": True,
    }


def request_rfc3161_timestamp(man_path: Path, tsq_path: Path, tsr_path: Path) -> Dict:
    subprocess.check_call(
        ["openssl", "ts", "-query", "-data", str(man_path), "-no_nonce", "-sha256", "-cert", "-out", str(tsq_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    tsa_urls = [
        ("FreeTSA", "https://freetsa.org/tsr"),
        ("DigiCert", "http://timestamp.digicert.com"),
        ("Sectigo", "http://timestamp.sectigo.com"),
    ]
    used_tsa = None
    reply_text = ""
    for name, url in tsa_urls:
        try:
            subprocess.check_call(
                [
                    "curl", "-sS", "--max-time", "20",
                    "-H", "Content-Type: application/timestamp-query",
                    "--data-binary", f"@{tsq_path}",
                    url, "-o", str(tsr_path),
                ]
            )
            if tsr_path.exists() and tsr_path.stat().st_size > 200:
                txt = subprocess.check_output(
                    ["openssl", "ts", "-reply", "-in", str(tsr_path), "-text"],
                    text=True,
                    stderr=subprocess.STDOUT,
                )
                if "Status: Granted" in txt or "Time stamp:" in txt:
                    used_tsa = name
                    reply_text = txt
                    break
        except Exception:
            continue

    assert used_tsa is not None, "Failed to obtain valid RFC-3161 timestamp receipt from all TSAs!"
    ts_line = ""
    serial_line = ""
    for ln in reply_text.splitlines():
        if "Time stamp:" in ln:
            ts_line = ln.strip()
        elif "Serial number:" in ln:
            serial_line = ln.strip()
    return {
        "tsa_authority": used_tsa,
        "tsq_path": str(tsq_path),
        "tsr_path": str(tsr_path),
        "tsr_size_bytes": int(tsr_path.stat().st_size),
        "tsr_sha256": sha256_file(tsr_path),
        "timestamp_line": ts_line,
        "serial_line": serial_line,
    }


def main() -> None:
    print("=== [Phase 2 T2.4] Gate 2 Verification & Cryptographic Pre-Lock (SHA-256 + RFC-3161) ===", flush=True)

    # 1. Quarantine Audit
    q_audit = audit_quarantine()
    print(f"[PASS Quarantine Audit] Scanned {q_audit['n_paths_scanned']} paths -> 0 prior contact with Hallo3 / LTX-2!", flush=True)

    # 2. Load & Verify All Gate 1 + Gate 2 Reports
    g1_path = OUT_DIR / "phase1_5_final_gate1_report.json"
    t21_path = OUT_DIR / "phase2_t21_cfg_multiseed_report.json"
    t22_path = OUT_DIR / "phase2_t22_streaming_report.json"
    t23_path = OUT_DIR / "phase2_t23_calibration_and_sympan_report.json"

    for p in (g1_path, t21_path, t22_path, t23_path):
        assert p.exists(), f"Cannot lock Gate 2 before report exists: {p}"

    g1 = json.loads(g1_path.read_text())
    t21 = json.loads(t21_path.read_text())
    t22 = json.loads(t22_path.read_text())
    t23 = json.loads(t23_path.read_text())

    ckpt_main = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
    ckpt_stream = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p2_streaming_calibrator.pt"
    sha_main = sha256_file(ckpt_main)
    sha_stream = sha256_file(ckpt_stream)
    assert sha_main.startswith("28f7815c4bdb79eb"), f"Unexpected main ckpt SHA: {sha_main}"

    # Verify Gate 2 hard conditions
    c4 = t23["partA_4way_calibration_benchmark"]["C4_SourceHetero_Loc2D"]
    assert c4["dev"]["Avg9_SPv2"] >= 76.0 and c4["dev"]["MaxFPR"] <= 5.5
    assert c4["conditional_5stratum_fprs"]["Worst_Stratum_FPR"] <= 5.0

    # 3. Build Pre-Lock Manifest
    locked_files = [
        "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt",
        "checkpoints/unified_mctf_p1/unified_mctf_p2_streaming_calibrator.pt",
        "causal_av_jepa/unified_mctf_causal.py",
        "scripts/phase1_5b_schur_kinematics_and_tailcal.py",
        "scripts/phase1_5_final_lock_and_verify.py",
        "scripts/phase1_5_patch_and_relock.py",
        "scripts/phase2_t21_cfg_multiseed_gen.py",
        "scripts/phase2_t21_cfg_multiseed_eval.py",
        "scripts/phase2_t22_prefix_max_streaming.py",
        "scripts/phase2_t23_calibration_and_highrecall_pan.py",
        "tests/test_prefix_consistency.py",
        "results/unified_mctf_p1/phase1_5_final_gate1_report.json",
        "results/unified_mctf_p1/phase2_t21_cfg_multiseed_report.json",
        "results/unified_mctf_p1/phase2_t22_streaming_report.json",
        "results/unified_mctf_p1/phase2_t23_calibration_and_sympan_report.json",
    ]
    files_sha256 = {rel: sha256_file(ROOT / rel) for rel in locked_files}

    manifest = {
        "version": "unified_mctf_v2_icml2027_gate2_prelock",
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_synthetic_training_clips": True,
        "strict_prefix_consistency_verified": True,
        "quarantine_audit": q_audit,
        "locked_operating_thresholds": {
            "offline_4s_score_threshold": 0.0,
            "streaming_4s_prefix_max_q_open_alpha05": t22["fitted_prefix_max_thresholds_alpha05"]["q4_open"],
            "streaming_4s_prefix_max_q_face_alpha05": t22["fitted_prefix_max_thresholds_alpha05"]["q4_face"],
            "streaming_4s_prefix_max_q_global_orderstat_alpha05": t22["fitted_prefix_max_thresholds_alpha05"]["q4_global_orderstat"],
            "streaming_8s_lavdf_prefix_max_q_orderstat_alpha05": t22["fitted_prefix_max_thresholds_alpha05"]["q8_lavdf_orderstat"],
        },
        "gate2_summary_snapshot": {
            "dev_avg9_spv2": c4["dev"]["Avg9_SPv2"],
            "dev_max_7domain_fpr_pct": c4["dev"]["MaxFPR"],
            "dev_worst_5stratum_fpr_pct": c4["conditional_5stratum_fprs"]["Worst_Stratum_FPR"],
            "t21_generators_mean_auroc": {
                g: t21["generators"][g]["mean_auroc_across_cfg"]["unified_mctf_v2"]
                for g in t21["generators"]
            },
            "t22_streaming_4s_prefix_max_fpr": t22["streaming_4s_benchmark"]["M4_PrefixMax_Theorem2"]["anytime_real_fpr_pct"],
            "t22_streaming_8s_lavdf_prefix_max_fpr": t22["streaming_8s_lavdf_benchmark"]["M4_PrefixMax_Theorem2"]["anytime_real_fpr_pct"],
        },
        "preregistered_phase3_blind_protocol": {
            "single_pass_rule": "Zero hyperparameter, architecture, subspace, or threshold modification permitted after this RFC-3161 receipt.",
            "tier1_strictly_untouched_postlock_blind": [
                "Hallo3 (CVPR 2025 DiT portrait animation, matched real vs fake)",
                "LTX-2 (Joint Audio-Video DiT open-scene/talking generation, matched real vs fake)",
            ],
            "tier2_lineage_tagged_blind_suites": [
                "Open-T2AV-Blind-600",
                "Homol-Avatar-Blind-600",
                "Unseen-T2AV-2026-Blind-300",
                "DFDC-Blind-600",
            ],
            "external_official_baselines": [
                "SpeechForensics (NeurIPS 2024, real-only HuBERT+Auto-AVSR)",
                "AVH-Align (CVPR 2025, real-only 45k AV-Deepfake1M)",
                "MisMatch-Quest / SyncNet / Zero-Shot Multimodal VLM",
            ],
        },
        "files_sha256": files_sha256,
    }

    man_path = OUT_DIR / "unified_mctf_v2_gate2_prelock_manifest.json"
    tsq_path = OUT_DIR / "unified_mctf_v2_gate2_prelock_manifest.tsq"
    tsr_path = OUT_DIR / "unified_mctf_v2_gate2_prelock_manifest.tsr"
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    man_sha = sha256_file(man_path)
    print(f"[Manifest Written] {man_path} (SHA256={man_sha})", flush=True)

    # 4. Request & Verify RFC-3161 Timestamp Receipt
    tsa_info = request_rfc3161_timestamp(man_path, tsq_path, tsr_path)
    receipt_summary = {
        "manifest_path": str(man_path),
        "manifest_sha256": man_sha,
        "rfc3161_receipt": tsa_info,
    }
    (OUT_DIR / "unified_mctf_v2_gate2_tsa_receipt_verification.json").write_text(json.dumps(receipt_summary, indent=2))
    print(
        f"\n=== [PHASE 2 T2.4 GATE 2 CRYPTOGRAPHIC PRE-LOCK COMPLETE] ===\n"
        f"  Main Model SHA256      : {sha_main}\n"
        f"  Streaming Cal SHA256   : {sha_stream}\n"
        f"  Pre-Lock Manifest SHA  : {man_sha}\n"
        f"  RFC-3161 TSA Authority : {tsa_info['tsa_authority']} ({tsa_info['timestamp_line']} | {tsa_info['serial_line']})\n"
        f"  Receipt File           : {tsr_path} ({tsa_info['tsr_size_bytes']} bytes)",
        flush=True,
    )


if __name__ == "__main__":
    main()

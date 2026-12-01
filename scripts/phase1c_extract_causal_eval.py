#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1 Milestone 1C: Strictly Prefix-Consistent 3-Stream Extraction for ALL Dev,
Historical, Controlled CFG-Sweep, SameID-300, Wan 2.2, and T23 Suites.

ZERO contact with post-lock blind models (`Hallo3`, `LTX-2`, etc.)!
Writes to separate `checkpoints/unified_mctf_p1/causal_eval_cache/`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List

import h5py
import numpy as np
import torch
from transformers import AutoModel, ClapModel, ClapProcessor

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.unified_mctf_causal import extract_unified_causal_3stream_pack
from scripts.run_mctf_stage0_mvp import resolve_tv_test300_paths
from scripts.run_r3_step2_complete_suite import fetch_untouched_fakeavceleb_1280
from scripts.stage1_extract_eval_3stream import resolve_vgg400_paths


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cache_dir = ROOT / "checkpoints/unified_mctf_p1/causal_eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    dinov2_dir = ROOT / "models/dinov2-base"
    wavlm_dir = ROOT / "models/wavlm-base-plus"
    clap_dir = ROOT / "models/larger_clap_general"
    yunet_onnx = ROOT / "models/face_detection_yunet_2023mar.onnx"

    print("=== [P1C Causal Eval Extraction] Loading 3 Frozen Backbones (bf16) ===", flush=True)
    models = {
        "dino": AutoModel.from_pretrained(str(dinov2_dir)).to(dev, dtype=torch.bfloat16).eval(),
        "wavlm": AutoModel.from_pretrained(str(wavlm_dir)).to(dev, dtype=torch.bfloat16).eval(),
        "clap": ClapModel.from_pretrained(str(clap_dir)).to(dev).eval(),
        "clap_proc": ClapProcessor.from_pretrained(str(clap_dir)),
    }

    def _run(tag: str, paths: List[str], crf23: bool = False, ego_stab: bool = True):
        print(f"\n>>> Extracting causal_{tag} (N={len(paths)}, crf23={crf23}, stab={ego_stab})...", flush=True)
        extract_unified_causal_3stream_pack(
            paths, cache_dir / f"causal_eval_{tag}.pt",
            dinov2_dir, wavlm_dir, clap_dir, yunet_onnx, dev,
            bs=16, workers=24, crf23=crf23, models=models, ego_stabilize=ego_stab,
        )

    # 1. MVAD-1616 & MVAD-CRF23-996
    with h5py.File(ROOT / "features/test_mvad.h5", "r") as f:
        mvad_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
    with h5py.File(ROOT / "features/test_mvad_crf23.h5", "r") as f:
        crf_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
    _run("mvad1616", mvad_paths, crf23=False)
    _run("mvad_crf23_996", crf_paths, crf23=True)

    # 2. Unseen-2026
    u_meta = json.loads((ROOT / "checkpoints/m_ctf/stage1_eval_cache/unseen2026_meta.json").read_text())
    _run("unseen2026", [x["path"] for x in u_meta])

    # 3. Held-out Real FPR suites
    _run("tv_test300", resolve_tv_test300_paths())
    _run("vgg_test400", resolve_vgg400_paths())

    # 4. MAVOS-DD-1000
    mavos_it = json.load(open(ROOT / "data/mavos_dd_1000/mavos_dd_1000_manifest.json"))
    _run("mavos1000", [x["path"] for x in mavos_it])

    # 5. FakeAV-New-960
    f1280, n0 = fetch_untouched_fakeavceleb_1280(str(ROOT), n_target_pairs=320, seed=20270520)
    _run("fav960", [x["path"] for x in f1280[n0:]])

    # 6. LipSync-A-700
    ls_it = json.load(open(ROOT / "data/lipsynca_blind_700/lipsynca_blind_700_manifest.json"))
    _run("lipsynca700", [x["path"] for x in ls_it])

    # 7. LAV-DF-640
    lav_items = json.loads((ROOT / "checkpoints/m_ctf/stage1_eval_cache/lavdf640_meta.json").read_text())
    _run("lavdf640", [x["path"] for x in lav_items])

    # 8. Controlled CFG Sweeps (Ditto 24, Sonic 12, Wan 2.2 12) + SameID-300
    ditto_dir = ROOT / "data/v3_stage2b_ditto_cfg_sweep"
    sonic_dir = ROOT / "data/v3_stage2b_sonic_cfg_sweep"
    _run("cfg_ditto_real24", [str(ditto_dir / "real_matched" / f"spk_{i:02d}.mp4") for i in range(24)])
    for c in [0.5, 1.0, 2.0, 4.0, 7.0, 12.0]:
        _run(f"cfg_ditto_{c:.1f}", [str(ditto_dir / f"cfg_{c:.1f}" / f"spk_{i:02d}.mp4") for i in range(24)])
    for c in [1.0, 2.0, 4.0, 7.5, 12.0]:
        _run(f"cfg_sonic_{c:.1f}", [str(sonic_dir / f"cfg_{c:.1f}" / f"spk_{i:02d}.mp4") for i in range(12)])

    sameid_mf = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())
    _run("sameid300", [x["path"] for x in sameid_mf])

    wan_dir = ROOT / "data/probe_v3_stage0_wan22_cfg"
    for w_sub in ["real_matched"] + [f"cfg_{c:.1f}" for c in [1.0, 2.0, 4.0, 7.5, 12.0]]:
        _run(f"wan22_{w_sub}", [str(p) for p in sorted((wan_dir / w_sub).glob("*.mp4"))])

    # 9. T23 Pan2D & DIBR-3D Stress (Causal Stabilized & Raw comparison)
    t23_dir = ROOT / "data/v2_t23_parallax_clips"
    for sub in ["ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d"]:
        paths = [str(p) for p in sorted((t23_dir / sub).glob("*.mp4"))]
        _run(f"t23_stab_{sub}", paths, crf23=False, ego_stab=True)
        _run(f"t23_raw_{sub}", paths, crf23=False, ego_stab=False)

    print(f"\n=== ALL P1C CAUSAL EVAL EXTRACTIONS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

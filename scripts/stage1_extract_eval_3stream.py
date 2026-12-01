#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M-CTF Stage 1 Step 2 (`stage1_extract_eval_3stream.py`):
Extracts complete 3-Stream M-CTF v3 features (`DINOv2-ViT-B/14` full-frame 8Hz + tracked 12.5/25Hz
mouth/upper + `WavLM-Base+` + `CLAP larger_clap_general`) for ALL Dev / Historical / Cross-Bench /
Controlled CFG-Sweep suites (ZERO pre-locked blind contact!).

Runs concurrently on GPU (`workers=48`) while `stage1_expand_real_pool.py` downloads the 25k real pool!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import torch
from transformers import AutoModel, ClapModel, ClapProcessor

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_v3 import extract_mctf_3stream_pack
from scripts.run_mctf_stage0_mvp import resolve_tv_test300_paths
from scripts.run_r3_step2_complete_suite import fetch_untouched_fakeavceleb_1280


def resolve_vgg400_paths() -> List[str]:
    feat_dir = ROOT / "features"
    dc = torch.load(feat_dir / "p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    splits = dc["splits"]
    with h5py.File(feat_dir / "train_real.h5", "r") as f:
        r1 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
    vg_hold = np.sort(np.concatenate([splits["vg_dev"], splits["vg_cal"]]))
    return [r1[int(i)] for i in vg_hold]


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cache_dir = ROOT / "checkpoints/m_ctf/stage1_eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    dinov2_dir = ROOT / "models/dinov2-base"
    wavlm_dir = ROOT / "models/wavlm-base-plus"
    clap_dir = ROOT / "models/larger_clap_general"
    yunet_onnx = ROOT / "models/face_detection_yunet_2023mar.onnx"

    print("=== [Stage 1 Eval Extraction] Loading 3 Frozen Backbones (DINOv2-B/14 + WavLM-Base+ + CLAP) ===", flush=True)
    models = {
        "dino": AutoModel.from_pretrained(str(dinov2_dir)).to(dev, dtype=torch.bfloat16).eval(),
        "wavlm": AutoModel.from_pretrained(str(wavlm_dir)).to(dev, dtype=torch.bfloat16).eval(),
        "clap": ClapModel.from_pretrained(str(clap_dir)).to(dev).eval(),
        "clap_proc": ClapProcessor.from_pretrained(str(clap_dir)),
    }

    def _run(tag: str, paths: List[str], crf23: bool = False):
        print(f"\n>>> Extracting {tag} (N={len(paths)}, crf23={crf23})...", flush=True)
        extract_mctf_3stream_pack(
            paths, cache_dir / f"v3_eval_{tag}.pt",
            dinov2_dir, wavlm_dir, clap_dir, yunet_onnx, dev,
            bs=16, workers=32, crf23=crf23, models=models,
        )

    # 1. MVAD-1616 & MVAD-CRF23-996
    with h5py.File(ROOT / "features/test_mvad.h5", "r") as f:
        mvad_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
    with h5py.File(ROOT / "features/test_mvad_crf23.h5", "r") as f:
        crf_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
    _run("mvad1616", mvad_paths, crf23=False)
    _run("mvad_crf23_996", crf_paths, crf23=True)

    # 2. Unseen-2026 (strictly from local disk folders)
    u_dir = ROOT / "data/cross_unseen2026"
    u_meta = []
    for sub_n in ["HumoSet_Real", "ViduQ2", "Jimeng3.5Pro", "Seedance1.5", "Kling2.5Turbo", "HunyuanAvatar"]:
        d = u_dir / sub_n
        if not d.exists():
            continue
        for p in sorted(d.glob("*.mp4")):
            u_meta.append({"path": str(p), "source": sub_n, "label": 0 if sub_n == "HumoSet_Real" else 1})
    (cache_dir / "unseen2026_meta.json").write_text(json.dumps(u_meta, indent=2), encoding="utf-8")
    _run("unseen2026", [x["path"] for x in u_meta])

    # 3. Held-out Real FPR suites: TalkVid-Test-300 & VGG-Test-400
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

    # 7. LAV-DF-640 (held-out real80 + forged480 via exact unpack order)
    from scripts.phase4_baselines_and_cross_bench import unpack_lavdf_subset
    lav_items = unpack_lavdf_subset(str(ROOT / "data/lavdf_raw"), str(ROOT / "data/lavdf_videos"), per_quad=160, seed=3072)
    (cache_dir / "lavdf640_meta.json").write_text(json.dumps(lav_items, indent=2), encoding="utf-8")
    _run("lavdf640", [x["path"] for x in lav_items])

    # 8. Controlled Same-ID CFG Sweeps: Ditto (24 spk) & Sonic (12 spk)
    ditto_dir = ROOT / "data/v3_stage2b_ditto_cfg_sweep"
    sonic_dir = ROOT / "data/v3_stage2b_sonic_cfg_sweep"
    _run("cfg_ditto_real24", [str(ditto_dir / "real_matched" / f"spk_{i:02d}.mp4") for i in range(24)])
    for c in [0.5, 1.0, 2.0, 4.0, 7.0, 12.0]:
        _run(f"cfg_ditto_{c:.1f}", [str(ditto_dir / f"cfg_{c:.1f}" / f"spk_{i:02d}.mp4") for i in range(24)])
    for c in [1.0, 2.0, 4.0, 7.5, 12.0]:
        _run(f"cfg_sonic_{c:.1f}", [str(sonic_dir / f"cfg_{c:.1f}" / f"spk_{i:02d}.mp4") for i in range(12)])

    print(f"\n=== ALL DEV & CFG-SWEEP 3-STREAM EXTRACTIONS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

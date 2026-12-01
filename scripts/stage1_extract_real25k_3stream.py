#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M-CTF Stage 1 Step 3 (`stage1_extract_real25k_3stream.py`):
Resumable sharded 3-Stream extraction (`2,000` clips/shard) across the entire
verified `MCTF-Real-25k` pure-real multi-source pool (`real_pool_manifest.json`).
Uses 48 CPU workers + RTX PRO 6000 Blackwell bf16 (`~12-15 min` total for 24k clips!).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, ClapModel, ClapProcessor

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_v3 import extract_mctf_3stream_pack

SHARD_SIZE = 2000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--cpu-workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    manifest_p = ROOT / "data/mctf_stage1_real_pool/real_pool_manifest.json"
    items = json.load(open(manifest_p))
    N = len(items)
    n_shards = (N + SHARD_SIZE - 1) // SHARD_SIZE

    shard_dir = ROOT / "checkpoints/m_ctf/stage1_real_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    dinov2_dir = ROOT / "models/dinov2-base"
    wavlm_dir = ROOT / "models/wavlm-base-plus"
    clap_dir = ROOT / "models/larger_clap_general"
    yunet_onnx = ROOT / "models/face_detection_yunet_2023mar.onnx"

    my_shards = [si for si in range(n_shards) if si % args.num_workers == args.worker_id]
    print(
        f"=== [Stage 1 Real-25k 3-Stream Worker {args.worker_id}/{args.num_workers}] "
        f"N={N} clips -> total {n_shards} shards, mine={my_shards} ===",
        flush=True,
    )
    models = {
        "dino": AutoModel.from_pretrained(str(dinov2_dir)).to(dev, dtype=torch.bfloat16).eval(),
        "wavlm": AutoModel.from_pretrained(str(wavlm_dir)).to(dev, dtype=torch.bfloat16).eval(),
        "clap": ClapModel.from_pretrained(str(clap_dir)).to(dev).eval(),
        "clap_proc": ClapProcessor.from_pretrained(str(clap_dir)),
    }

    for si in my_shards:
        s0 = si * SHARD_SIZE
        s1 = min(N, s0 + SHARD_SIZE)
        sub_items = items[s0:s1]
        out_pt = shard_dir / f"real_shard_{si:02d}.pt"
        ts = time.time()
        print(f"\n>>> [W{args.worker_id}] Shard {si:02d}/{n_shards-1:02d} [{s0}:{s1}] ({len(sub_items)} clips)...", flush=True)
        extract_mctf_3stream_pack(
            [x["path"] for x in sub_items],
            out_pt, dinov2_dir, wavlm_dir, clap_dir, yunet_onnx, dev,
            bs=16, workers=args.cpu_workers, crf23=False, models=models,
        )
        print(f"    [W{args.worker_id}] Shard {si:02d} ready ({time.time() - ts:.1f}s, total {time.time() - t0:.1f}s)", flush=True)

    print(f"\n=== [W{args.worker_id}] ASSIGNED SHARDS COMPLETE ({len(my_shards)} shards in {time.time() - t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()

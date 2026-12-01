#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1 Milestone 1C: Parallel Sharded End-to-End Prefix-Consistent 3-Stream Extraction
for the Pure-Real Pool (`real_pool_manifest.json`, 27,104 clips -> 14 shards).

Uses ONLY the unit-tested strictly causal pipeline (`extract_unified_causal_3stream_pack`):
  - 0-lookahead causal ego-stabilizer (`causal_stabilize_frames`)
  - 0-lookahead online YuNet face tracker (`causal_online_face_track`)
  - 0.40s-hop causal WavLM-Base+ (`causal_encode_wavlm_batch`)
  - 5 independent causal CLAP windows ending at {0.8, 1.6, 2.4, 3.2, 4.0}s
  - Strictly frame-wise DINOv2-ViT-B/14
Writes to separate `checkpoints/unified_mctf_p1/causal_real_shards/` (NEVER touches legacy shards!).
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

from causal_av_jepa.unified_mctf_causal import extract_unified_causal_3stream_pack

SHARD_SIZE = 2000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--cpu-workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    items = json.load(open(ROOT / "data/mctf_stage1_real_pool/real_pool_manifest.json"))
    N = len(items)
    n_shards = (N + SHARD_SIZE - 1) // SHARD_SIZE

    shard_dir = ROOT / "checkpoints/unified_mctf_p1/causal_real_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    dinov2_dir = ROOT / "models/dinov2-base"
    wavlm_dir = ROOT / "models/wavlm-base-plus"
    clap_dir = ROOT / "models/larger_clap_general"
    yunet_onnx = ROOT / "models/face_detection_yunet_2023mar.onnx"

    my_shards = [si for si in range(n_shards) if si % args.num_workers == args.worker_id]
    print(f"=== [P1C Causal Real Worker {args.worker_id}/{args.num_workers}] N={N} -> shards={my_shards} ===", flush=True)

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
        print(f"\n>>> [W{args.worker_id}] Causal Shard {si:02d}/{n_shards-1:02d} [{s0}:{s1}] ({len(sub_items)} clips)...", flush=True)
        extract_unified_causal_3stream_pack(
            [x["path"] for x in sub_items],
            out_pt, dinov2_dir, wavlm_dir, clap_dir, yunet_onnx, dev,
            bs=16, workers=args.cpu_workers, crf23=False, models=models, ego_stabilize=True,
        )
        print(f"    [W{args.worker_id}] Shard {si:02d} done ({time.time() - ts:.1f}s, total {time.time() - t0:.1f}s)", flush=True)

    print(f"\n=== [W{args.worker_id}] ALL ASSIGNED CAUSAL SHARDS COMPLETE ({time.time() - t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()

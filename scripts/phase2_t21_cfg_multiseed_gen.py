#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2 Task T2.1 (Part 1 — Generation): Multi-Random-Seed `CFG-Mechanism-Lab`.

Runs in `/root/autodl-tmp/envs/gen/bin/python` across the 3 pre-exposed Dev generators
(STRICTLY ZERO contact with quarantined post-lock generators `Hallo3` and `LTX-2`!):
  1. `Ditto` (HuBERT 3D LMDM): 8 speakers (`spk_00..spk_07`) x 6 CFG scales `{0.5, 1.0, 2.0, 4.0, 7.0, 12.0}` x 4 seeds
  2. `Sonic` (SVD-XT Pixel Diffusion + Whisper): 6 speakers (`spk_00..spk_05`) x 5 CFG scales `{1.0, 2.0, 4.0, 7.5, 12.0}` x 4 seeds
  3. `Wan 2.2 TI2V-5B` (Image+Text Video Diffusion): 6 speakers (`spk_00..spk_05`) x 5 CFG scales `{1.0, 2.0, 4.0, 7.5, 12.0}` x 4 seeds

Controls:
  - Holds speaker identity, frame-0 image, exact original speech audio, prompt, and codec (`512x512`, H.264 CRF=23, 16kHz AAC 96k)
    100% FIXED while varying ONLY `(cfg_scale, seed_idx in {0, 1, 2, 3})` (`seed = 202700 + i + 1000 * seed_idx`).
  - Seed `s0` (`seed_idx=0`) reuses the already-generated `202700 + i` clips via symlink/copy (0 wasted compute!).
  - Explicitly verifies pixel-level cross-seed non-degeneracy (`s0 != s1`) on `spk_00` for every generator!
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
LAB_DIR = ROOT / "data/phase2_cfg_multiseed_lab"

DITTO_CFGS = [0.5, 1.0, 2.0, 4.0, 7.0, 12.0]
SONIC_CFGS = [1.0, 2.0, 4.0, 7.5, 12.0]
WAN_CFGS = [1.0, 2.0, 4.0, 7.5, 12.0]
N_SEEDS = 4


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_cmd(cmd: List[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDERR: {res.stderr[-500:]}")


def decode_mid_frame_rgb(mp4_path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-ss", "1.5", "-i", str(mp4_path),
            "-frames:v", "1", "-vf", "scale=128:128", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        stderr=subprocess.DEVNULL,
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape(128, 128, 3).astype(np.float32)


def generate_ditto_multiseed(n_spk: int = 8) -> None:
    import librosa
    ditto_repo = Path("/root/autodl-tmp/v3_generators/ditto-talkinghead")
    if str(ditto_repo) not in sys.path:
        sys.path.insert(0, str(ditto_repo))
    from stream_pipeline_offline import StreamSDK

    src_dir = ROOT / "data/v3_stage2b_ditto_cfg_sweep"
    out_dir = LAB_DIR / "ditto"
    tmp_dir = out_dir / "tmp_raw"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Copy/link real_matched for spk_00..spk_{n_spk-1}
    real_dst = out_dir / "real_matched"
    real_dst.mkdir(parents=True, exist_ok=True)
    for i in range(n_spk):
        sid = f"spk_{i:02d}"
        rp = real_dst / f"{sid}.mp4"
        if not rp.exists():
            shutil.copy2(src_dir / "real_matched" / f"{sid}.mp4", rp)

    todo = []
    for i in range(n_spk):
        sid = f"spk_{i:02d}"
        for cfg in DITTO_CFGS:
            for s in range(N_SEEDS):
                dst = out_dir / f"cfg_{cfg:.1f}" / f"seed_{s}" / f"{sid}.mp4"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists() and dst.stat().st_size > 10_000:
                    continue
                if s == 0:
                    s0_src = src_dir / f"cfg_{cfg:.1f}" / f"{sid}.mp4"
                    if s0_src.exists() and s0_src.stat().st_size > 10_000:
                        shutil.copy2(s0_src, dst)
                        continue
                todo.append((i, sid, cfg, s, dst))

    print(f"[Ditto MultiSeed] Remaining clips to generate: {len(todo)}", flush=True)
    if todo:
        cfg_pkl = str(ditto_repo / "checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl")
        data_root = str(ditto_repo / "checkpoints/ditto_pytorch")
        SDK = StreamSDK(cfg_pkl, data_root)
        # Check if SDK.audio2motion.lmdm uses a fixed generator or torch.randn
        aud_cache = {}
        for idx_job, (i, sid, cfg, s, dst) in enumerate(todo, 1):
            ts = time.time()
            img_path = str(src_dir / "frames" / f"{sid}.png")
            wav_path = str(src_dir / "audio" / f"{sid}.wav")
            if sid not in aud_cache:
                audio, _ = librosa.core.load(wav_path, sr=16000)
                num_f = math.ceil(len(audio) / 16000 * 25)
                aud_cache[sid] = (SDK.wav2feat.wav2feat(audio), num_f)
            aud_feat, num_f = aud_cache[sid]

            seed_val = 202700 + i + 1000 * s
            seed_everything(seed_val)
            # Force LMDM._setup_np() to redraw per-step noise_list under seed_val (prevents cached noise_list reuse!)
            if hasattr(SDK.audio2motion, "seed"):
                SDK.audio2motion.seed = seed_val
            if hasattr(SDK.audio2motion.lmdm, "seed"):
                SDK.audio2motion.lmdm.seed = seed_val
            if hasattr(SDK.audio2motion.lmdm, "sampling_timesteps"):
                SDK.audio2motion.lmdm.sampling_timesteps = None
            SDK.audio2motion.lmdm.model.guidance_weight = float(cfg)

            raw_out = str(tmp_dir / f"{sid}_cfg_{cfg:.1f}_s{s}.mp4")
            SDK.setup(img_path, raw_out, sampling_timesteps=50)
            seed_everything(seed_val)  # Re-seed right after setup() so both _setup_np and initial x use seed_val!
            if hasattr(SDK.audio2motion.lmdm, "sampling_timesteps"):
                SDK.audio2motion.lmdm.sampling_timesteps = None
            SDK.setup_Nd(N_d=num_f, fade_in=-1, fade_out=-1, ctrl_info={})
            SDK.audio2motion_queue.put(aud_feat)
            SDK.close()

            run_cmd([
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(SDK.tmp_output_path), "-i", wav_path,
                "-map", "0:v:0", "-map", "1:a:0", "-t", "4.0",
                "-vf", "scale=512:512:force_original_aspect_ratio=increase,crop=512:512,fps=25,format=yuv420p",
                "-c:v", "libx264", "-crf", "23", "-preset", "medium",
                "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "96k", "-shortest", str(dst),
            ])
            Path(SDK.tmp_output_path).unlink(missing_ok=True)
            if idx_job % 12 == 0 or idx_job == len(todo) or idx_job == 1:
                print(f"  [Ditto {idx_job:03d}/{len(todo)}] {sid} cfg={cfg:.1f} s={s} ({time.time() - ts:.1f}s)", flush=True)
        del SDK
        gc.collect()
        torch.cuda.empty_cache()

    # Non-degeneracy check between seed_0 and seed_1 on spk_00 cfg=2.0
    f0 = decode_mid_frame_rgb(out_dir / "cfg_2.0/seed_0/spk_00.mp4")
    f1 = decode_mid_frame_rgb(out_dir / "cfg_2.0/seed_1/spk_00.mp4")
    mad = float(np.mean(np.abs(f0 - f1)))
    print(f"  [Ditto Verify] Cross-seed pixel MAD (spk_00, cfg=2.0, s0 vs s1) = {mad:.3f}", flush=True)
    assert mad > 0.2, f"Ditto cross-seed clips are identical (MAD={mad})! Check internal RNG reset!"


def generate_sonic_multiseed(n_spk: int = 6) -> None:
    sonic_repo = Path("/root/autodl-tmp/v3_generators/Sonic")
    if str(sonic_repo) not in sys.path:
        sys.path.insert(0, str(sonic_repo))
    from sonic import Sonic

    src_ditto = ROOT / "data/v3_stage2b_ditto_cfg_sweep"
    src_sonic = ROOT / "data/v3_stage2b_sonic_cfg_sweep"
    out_dir = LAB_DIR / "sonic"
    tmp_dir = out_dir / "tmp_raw"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    real_dst = out_dir / "real_matched"
    real_dst.mkdir(parents=True, exist_ok=True)
    for i in range(n_spk):
        sid = f"spk_{i:02d}"
        rp = real_dst / f"{sid}.mp4"
        if not rp.exists():
            shutil.copy2(src_ditto / "real_matched" / f"{sid}.mp4", rp)

    todo = []
    for i in range(n_spk):
        sid = f"spk_{i:02d}"
        for cfg in SONIC_CFGS:
            for s in range(N_SEEDS):
                dst = out_dir / f"cfg_{cfg:.1f}" / f"seed_{s}" / f"{sid}.mp4"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists() and dst.stat().st_size > 10_000:
                    continue
                if s == 0:
                    s0_src = src_sonic / f"cfg_{cfg:.1f}" / f"{sid}.mp4"
                    if s0_src.exists() and s0_src.stat().st_size > 10_000:
                        shutil.copy2(s0_src, dst)
                        continue
                todo.append((i, sid, cfg, s, dst))

    print(f"[Sonic MultiSeed] Remaining clips to generate: {len(todo)}", flush=True)
    if todo:
        orig_cwd = os.getcwd()
        os.chdir(str(sonic_repo))
        try:
            pipe = Sonic(0, enable_interpolate_frame=True)
            for idx_job, (i, sid, cfg, s, dst) in enumerate(todo, 1):
                ts = time.time()
                img_path = str(src_ditto / "frames" / f"{sid}.png")
                wav_path = str(src_ditto / "audio" / f"{sid}.wav")
                raw_mp4 = str(tmp_dir / f"{sid}_cfg_{cfg:.1f}_s{s}.mp4")
                seed_val = 202700 + i + 1000 * s
                pipe.config.min_appearance_guidance_scale = 2.0
                pipe.config.max_appearance_guidance_scale = 2.0
                pipe.config.audio_guidance_scale = float(cfg)
                ret = pipe.process(
                    img_path, wav_path, raw_mp4,
                    min_resolution=512, inference_steps=25, dynamic_scale=1.0, seed=seed_val,
                )
                if ret == -1 or not Path(raw_mp4).exists():
                    raise RuntimeError(f"Sonic failed on {sid} cfg={cfg} s={s}")
                run_cmd([
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", raw_mp4, "-i", wav_path,
                    "-map", "0:v:0", "-map", "1:a:0", "-t", "4.0",
                    "-vf", "scale=512:512:force_original_aspect_ratio=increase,crop=512:512,fps=25,format=yuv420p",
                    "-c:v", "libx264", "-crf", "23", "-preset", "medium",
                    "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "96k", "-shortest", str(dst),
                ])
                Path(raw_mp4).unlink(missing_ok=True)
                Path(raw_mp4.replace(".mp4", "_noaudio.mp4")).unlink(missing_ok=True)
                if idx_job % 10 == 0 or idx_job == len(todo) or idx_job == 1:
                    print(f"  [Sonic {idx_job:03d}/{len(todo)}] {sid} cfg={cfg:.1f} s={s} ({time.time() - ts:.1f}s)", flush=True)
            del pipe
        finally:
            os.chdir(orig_cwd)
        gc.collect()
        torch.cuda.empty_cache()

    f0 = decode_mid_frame_rgb(out_dir / "cfg_2.0/seed_0/spk_00.mp4")
    f1 = decode_mid_frame_rgb(out_dir / "cfg_2.0/seed_1/spk_00.mp4")
    mad = float(np.mean(np.abs(f0 - f1)))
    print(f"  [Sonic Verify] Cross-seed pixel MAD (spk_00, cfg=2.0, s0 vs s1) = {mad:.3f}", flush=True)
    assert mad > 0.2, f"Sonic cross-seed clips are identical (MAD={mad})!"


def generate_wan22_multiseed(n_spk: int = 6) -> None:
    from diffusers import WanImageToVideoPipeline
    from diffusers.utils import export_to_video

    src_wan = ROOT / "data/probe_v3_stage0_wan22_cfg"
    model_dir = ROOT / "models/wan22-ti2v-5b-diffusers"
    out_dir = LAB_DIR / "wan22"
    tmp_dir = out_dir / "tmp_raw"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((src_wan / "speakers_manifest.json").read_text())
    prompt = meta["prompt"]
    neg_prompt = meta["negative_prompt"]

    real_dst = out_dir / "real_matched"
    real_dst.mkdir(parents=True, exist_ok=True)
    for i in range(n_spk):
        sid = f"spk_{i:02d}"
        rp = real_dst / f"{sid}.mp4"
        if not rp.exists():
            shutil.copy2(src_wan / "real_matched" / f"{sid}.mp4", rp)

    todo = []
    for i in range(n_spk):
        sid = f"spk_{i:02d}"
        for cfg in WAN_CFGS:
            for s in range(N_SEEDS):
                dst = out_dir / f"cfg_{cfg:.1f}" / f"seed_{s}" / f"{sid}.mp4"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists() and dst.stat().st_size > 10_000:
                    continue
                if s == 0:
                    s0_src = src_wan / f"cfg_{cfg:.1f}" / f"{sid}.mp4"
                    if s0_src.exists() and s0_src.stat().st_size > 10_000:
                        shutil.copy2(s0_src, dst)
                        continue
                todo.append((i, sid, cfg, s, dst))

    print(f"[Wan2.2 MultiSeed] Remaining clips to generate: {len(todo)}", flush=True)
    if todo:
        pipe = WanImageToVideoPipeline.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        for idx_job, (i, sid, cfg, s, dst) in enumerate(todo, 1):
            ts = time.time()
            img = Image.open(src_wan / "frames" / f"{sid}.png").convert("RGB").resize((512, 512))
            wav_in = src_wan / "audio" / f"{sid}.wav"
            seed_val = 202700 + i + 1000 * s
            gen = torch.Generator(device="cuda").manual_seed(seed_val)
            frames = pipe(
                image=img, prompt=prompt, negative_prompt=neg_prompt,
                height=512, width=512, num_frames=81, num_inference_steps=20,
                guidance_scale=float(cfg), generator=gen,
            ).frames[0]
            raw_mp4 = tmp_dir / f"{sid}_cfg_{cfg:.1f}_s{s}.mp4"
            export_to_video(frames, str(raw_mp4), fps=20)
            run_cmd([
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(raw_mp4), "-i", str(wav_in),
                "-map", "0:v:0", "-map", "1:a:0",
                "-vf", "scale=512:512,fps=20,format=yuv420p",
                "-c:v", "libx264", "-crf", "23", "-preset", "medium",
                "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "96k", "-shortest", str(dst),
            ])
            raw_mp4.unlink(missing_ok=True)
            if idx_job % 10 == 0 or idx_job == len(todo) or idx_job == 1:
                print(f"  [Wan2.2 {idx_job:03d}/{len(todo)}] {sid} cfg={cfg:.1f} s={s} ({time.time() - ts:.1f}s)", flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    f0 = decode_mid_frame_rgb(out_dir / "cfg_2.0/seed_0/spk_00.mp4")
    f1 = decode_mid_frame_rgb(out_dir / "cfg_2.0/seed_1/spk_00.mp4")
    mad = float(np.mean(np.abs(f0 - f1)))
    print(f"  [Wan2.2 Verify] Cross-seed pixel MAD (spk_00, cfg=2.0, s0 vs s1) = {mad:.3f}", flush=True)
    assert mad > 0.2, f"Wan2.2 cross-seed clips are identical (MAD={mad})!"


def main() -> None:
    t0 = time.time()
    print("=== [Phase 2 T2.1 Part 1] Multi-Random-Seed CFG-Mechanism-Lab Generation (Ditto + Sonic + Wan 2.2) ===", flush=True)
    generate_ditto_multiseed(n_spk=8)
    generate_sonic_multiseed(n_spk=6)
    generate_wan22_multiseed(n_spk=6)
    print(f"=== [Phase 2 T2.1 Generation Complete in {(time.time() - t0) / 60.0:.1f} min] ===", flush=True)


if __name__ == "__main__":
    main()

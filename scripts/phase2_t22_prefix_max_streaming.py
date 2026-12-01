#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2 Task T2.2: Finite-Horizon Prefix-Max Safe Streaming Forensics & Zero-Shot Localization.

Implements Theorem 2 (Exact Finite-Horizon Prefix-Max Conformal Stopping Rule) on the 100% FROZEN
`Unified M-CTF v2` (`unified_mctf_p15_final_model.pt`, SHA256=`28f7815c...`) with ZERO leakage:
  1. Strictly Independent Trajectory Calibration Split (`N_stream_cal`):
       - Deterministically partitions `splits == "conf"` (`1,489` reals, already disjoint from
         `N_fit=22,480`, `N_val=1,115`, `N_std=1,115`) 60%/40% (`seed=202702`) into:
           * `N_conf_inner` (`893` clips): fits per-horizon inner 2-D localized calibrators `cal_inner[t_m]`
             for `t_m in {0.8, 1.6, 2.4, 3.2, 4.0}s` so every step score `S_{t_m}` has marginal null level `alpha=5%`.
           * `N_stream_cal_4s` (`596` clips): RE-EXTRACTED from raw `.mp4` starting strictly at `t=0` (`start_s=0.0`)
             to calibrate the 4.0s Prefix-Max threshold!
       - Plus `N_stream_cal_8s` = `lavdf640_real[:80]` (`80` completely untouched long real clips, 0 overlap with
         `real_pool_manifest.json` and 0 overlap with `lavdf640_real[80:160]` test reals), RE-EXTRACTED from
         `start_s=0.0` up to `T=8.0s` (`10` causal decision grid points `0.8, 1.6, ..., 8.0s`)!
  2. Strict `t=0` (`start_s=0.0`) Online Streaming Evaluation:
       - Re-extracts `MVAD_1616`, `MAVOS_1000`, `Ditto_168`, `TV300`, `VGG400` (`T=4.0s`, `start_s=0.0`)
         and `LAV-DF_640` (`T=8.0s`, `start_s=0.0`, stopping each video's active grid at its true duration
         so short clips NEVER loop-tile!).
       - At every grid timestamp `t_m`, 0.00s of media beyond `t_m` is accessed; the published `0.40s` WavLM /
         `0.80s` CLAP chunk waiting latency is intrinsically included in every stopping time `tau`.
  3. Compares 4 Sequential Stopping Rules at `alpha = 5.0%`:
       - `M1_Naive_Repeated`: `inf{t_m : S_{t_m} > 0}` (demonstrates repeated-testing anytime FPR inflation)
       - `M2_Ville_EProcess`: Sequential Vovk-Wang `0.5 * p^{-0.5}` betting/averaging e-process `E_m >= 1/alpha = 20`
       - `M3_Bonferroni_Union`: `inf{t_m : p_{t_m} <= alpha / K}`
       - `M4_PrefixMax_Theorem2` (Ours): Exact order-statistic / regime-matched Prefix-Max threshold on `N_stream_cal`
  4. Reports all 4 Mandatory Anti-Gaming Metrics + `LAV-DF` Zero-Shot Temporal Localization (`12.5 Hz` causal trace).
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, ClapModel, ClapProcessor

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import TAU_95, _l2, _p2z, _sp, g_face_gate
from causal_av_jepa.m_ctf_v3 import CholeskyRQSHeadV3
from causal_av_jepa.unified_mctf_causal import (
    AUD_SR,
    FPS_25,
    PUBLISHED_LOOKAHEAD_SEC,
    ROI_SIZE,
    SCENE_SIZE,
    StrictCausalCholeskyRQSFlow,
    StrictCausalFlowConfig,
    _build_scene_patch_masks,
    apply_causal_missing_face_mask,
    causal_encode_clap_batch,
    causal_encode_wavlm_batch,
    causal_online_face_track,
    causal_stabilize_frames,
    eval_strict_causal_flow_stats,
)
from scripts.phase1_5_final_lock_and_verify import (
    FACE_SPEC_FULL,
    Loc2DPanFreeCalibrator,
    MacroScenePropensity,
    OPEN_SPEC_FULL,
)
from scripts.phase1_5b_schur_kinematics_and_tailcal import (
    UnifiedSchurResidualFlow,
    eval_schur_v15b,
    extract_causal_reps_v15b,
)
from scripts.phase1_ablate_dualhead_and_flows import auc_np
from scripts.phase1c_train_and_verify_gate1 import CausalRegimeSubspaces, load_causal_real_shards
from scripts.stage1_train_and_eval_mctf import subset_np_pack
from scripts.stage1_train_and_lock_mctf_v3 import sha256_file

CKPT_PATH = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
STREAM_CAL_CKPT = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p2_streaming_calibrator.pt"
CACHE_DIR = ROOT / "cache/unified_mctf_p2_streaming_t0"
OUT_JSON = ROOT / "results/unified_mctf_p1/phase2_t22_streaming_report.json"

GRID_4S = (0.8, 1.6, 2.4, 3.2, 4.0)
GRID_8S = (0.8, 1.6, 2.4, 3.2, 4.0, 4.8, 5.6, 6.4, 7.2, 8.0)

CLAP_WINS_4S: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.8), (0.0, 1.6), (0.8, 2.4), (1.6, 3.2), (2.4, 4.0),
)
CLAP_WINS_8S: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.8), (0.0, 1.6), (0.8, 2.4), (1.6, 3.2), (2.4, 4.0),
    (3.2, 4.8), (4.0, 5.6), (4.8, 6.4), (5.6, 7.2), (6.4, 8.0),
)


# =============================================================================
# 1. Strict `t=0` (`start_s = 0.0`) Variable-Horizon Causal Extractor
# =============================================================================

def _decode_t0_worker(task: Tuple[str, str, float, bool]) -> Dict:
    """Decode from `start_s = 0.0` up to `max_sec` (`4.0s` or `8.0s`) with 0-lookahead causal tracking.
    Records `actual_dur_sec` so clips shorter than `max_sec` stop cleanly without loop-tiling!
    """
    path, yunet_onnx, max_sec, ego_stabilize = task
    n25_max = int(round(max_sec * FPS_25))
    n8_max = int(round(max_sec * 8.0))
    aud_max = int(round(max_sec * AUD_SR))
    idx_8hz = np.clip(np.floor(np.arange(n8_max) * (25.0 / 8.0)).astype(int), 0, n25_max - 1)

    try:
        cap0 = cv2.VideoCapture(path)
        orig_w = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH)) or 320
        orig_h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 320
        fps_v = float(cap0.get(cv2.CAP_PROP_FPS) or 25.0)
        fcnt_v = float(cap0.get(cv2.CAP_PROP_FRAME_COUNT) or n25_max)
        cap0.release()
        dur = (fcnt_v / fps_v) if (fps_v > 1.0 and fcnt_v > 1.0) else max_sec
        if not math.isfinite(dur) or dur <= 0.1:
            dur = max_sec

        # ALWAYS start at t = 0.0s!
        try:
            a_bytes = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error", "-threads", "1",
                    "-ss", "0.000", "-t", f"{max_sec:.3f}", "-i", path,
                    "-vn", "-ac", "1", "-ar", str(AUD_SR), "-f", "f32le", "pipe:1",
                ],
                stderr=subprocess.DEVNULL, timeout=20,
            )
            wav = np.frombuffer(a_bytes, dtype=np.float32).copy()
        except Exception:
            wav = np.zeros(aud_max, dtype=np.float32)

        actual_aud_sec = wav.size / float(AUD_SR) if wav.size > 0 else dur
        if wav.size == 0:
            wav = np.zeros(aud_max, dtype=np.float32)
        elif wav.size < aud_max:
            # Zero-pad tail beyond actual clip end (never tile/wrap future or past!)
            wav = np.pad(wav, (0, aud_max - wav.size))
        else:
            wav = wav[:aud_max]

        out_w = min(640, orig_w)
        out_w = out_w - (out_w % 2)
        out_h = max(2, int(round(orig_h * (out_w / float(max(orig_w, 1))) / 2.0)) * 2)
        v_bytes = subprocess.check_output(
            [
                "ffmpeg", "-v", "error", "-threads", "1",
                "-ss", "0.000", "-t", f"{max_sec:.3f}", "-i", path,
                "-vf", f"fps={FPS_25},scale={out_w}:{out_h}:flags=bicubic",
                "-frames:v", str(n25_max),
                "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
            ],
            stderr=subprocess.DEVNULL, timeout=25,
        )
        frame_sz = out_h * out_w * 3
        n_got = len(v_bytes) // frame_sz
        if n_got == 0:
            raise RuntimeError("0 frames")
        actual_vid_sec = n_got / float(FPS_25)
        actual_dur = float(min(max_sec, max(0.8, min(dur, max(actual_vid_sec, actual_aud_sec)))))

        frames_bgr = np.frombuffer(v_bytes[: n_got * frame_sz], dtype=np.uint8).reshape(n_got, out_h, out_w, 3).copy()
        if n_got < n25_max:
            # Hold final decoded frame for array shape only (active grid stops at actual_dur!)
            frames_bgr = frames_bgr[np.clip(np.arange(n25_max), 0, n_got - 1)]

        if ego_stabilize:
            frames_bgr, _ = causal_stabilize_frames(frames_bgr)

        scene_rgb = np.empty((n8_max, SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)
        scene_sharp_t = np.empty(n8_max, dtype=np.float32)
        for k, ti in enumerate(idx_8hz):
            rsz = cv2.resize(frames_bgr[ti], (SCENE_SIZE, SCENE_SIZE), interpolation=cv2.INTER_AREA)
            scene_rgb[k] = cv2.cvtColor(rsz, cv2.COLOR_BGR2RGB)
            g = cv2.cvtColor(rsz, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            lap = g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2] - 4.0 * g[1:-1, 1:-1]
            scene_sharp_t[k] = math.log(float(np.var(lap)) + 1e-6)

        tr = causal_online_face_track(frames_bgr, yunet_onnx)
        any_face = bool(np.any(tr["has_face_t"]))
        return {
            "valid_av": True,
            "actual_dur_sec": actual_dur,
            "scene_rgb": scene_rgb,
            "scene_sharp_t": scene_sharp_t,
            "wav": wav,
            "any_face": any_face,
            "has_face_t": tr["has_face_t"],
            "fdr_t": tr["fdr_t"],
            "far_t": tr["far_t"],
            "mouth_rgb": tr["mouth_rgb"] if any_face else None,
            "upper_rgb": tr["upper_rgb"] if any_face else None,
            "mouth_cheek_sh": tr["mouth_cheek_sh"],
        }
    except Exception:
        return {
            "valid_av": False,
            "actual_dur_sec": 0.8,
            "scene_rgb": np.zeros((n8_max, SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8),
            "scene_sharp_t": np.full(n8_max, -8.0, dtype=np.float32),
            "wav": np.zeros(aud_max, dtype=np.float32),
            "any_face": False,
            "has_face_t": np.zeros(n25_max, dtype=bool),
            "fdr_t": np.zeros(n25_max, dtype=np.float32),
            "far_t": np.zeros(n25_max, dtype=np.float32),
            "mouth_rgb": None,
            "upper_rgb": None,
            "mouth_cheek_sh": np.zeros(n25_max, dtype=np.float32),
        }


@torch.no_grad()
def extract_streaming_t0_pack(
    paths: List[str],
    cache_path: Path,
    max_sec: float,
    models: Dict,
    yunet_onnx: Path,
    dev: torch.device,
    bs: int = 16,
    workers: int = 12,
) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        print(f"  [StreamT0CacheHit] {cache_path.name}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    dino_m = models["dino"]
    wavlm_m = models["wavlm"]
    clap_m = models["clap"]
    clap_proc = models["clap_proc"]
    dino_dtype = next(dino_m.parameters()).dtype

    N = len(paths)
    n25 = int(round(max_sec * FPS_25))
    n12 = n25 // 2
    n8 = int(round(max_sec * 8.0))
    idx_8hz = np.clip(np.floor(np.arange(n8) * (25.0 / 8.0)).astype(int), 0, n25 - 1)
    clap_wins = CLAP_WINS_8S if max_sec > 4.1 else CLAP_WINS_4S
    n_cw = len(clap_wins)

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=dino_dtype).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=dino_dtype).view(1, 3, 1, 1)
    center_idx, border_idx = _build_scene_patch_masks(dev)
    g7 = torch.zeros((7, 7), dtype=torch.bool)
    g7[2:5, 1:6] = True
    inner7_idx = torch.where(g7.reshape(-1))[0].to(dev)

    valid_av = np.zeros(N, dtype=bool)
    actual_dur_sec = np.zeros(N, dtype=np.float32)
    scene_cls = np.zeros((N, n8, 768), dtype=np.float16)
    scene_center = np.zeros((N, n8, 768), dtype=np.float16)
    scene_border = np.zeros((N, n8, 768), dtype=np.float16)
    scene_pstats = np.zeros((N, n8, 4), dtype=np.float32)
    scene_sharp_t = np.zeros((N, n8), dtype=np.float32)

    mouth_12hz = np.zeros((N, n12, 768), dtype=np.float16)
    upper_12hz = np.zeros((N, n12, 768), dtype=np.float16)
    mouth_25hz_hf = np.zeros((N, n12, 6), dtype=np.float32)
    has_face_12hz = np.zeros((N, n12), dtype=bool)
    fdr_12hz = np.zeros((N, n12), dtype=np.float32)
    far_12hz = np.zeros((N, n12), dtype=np.float32)
    has_face_8hz = np.zeros((N, n8), dtype=bool)
    fdr_8hz = np.zeros((N, n8), dtype=np.float32)
    far_8hz = np.zeros((N, n8), dtype=np.float32)

    wavlm_phon_12hz = np.zeros((N, n12, 768), dtype=np.float16)
    wavlm_acou_12hz = np.zeros((N, n12, 768), dtype=np.float16)
    wavlm_25hz_hf = np.zeros((N, n12, 4), dtype=np.float32)
    aud_rms_25hz = np.zeros((N, n25), dtype=np.float32)
    clap_win = np.zeros((N, n_cw, 512), dtype=np.float16)
    clap_causal_cum = np.zeros((N, n_cw, 512), dtype=np.float16)

    step_n = bs * 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for s0 in range(0, N, step_n):
            recs = list(pool.map(
                _decode_t0_worker,
                [(p, str(yunet_onnx), max_sec, True) for p in paths[s0 : s0 + step_n]],
            ))
            for b0 in range(0, len(recs), bs):
                chunk = recs[b0 : b0 + bs]
                B = len(chunk)
                idx0 = s0 + b0

                wavs = np.stack([r["wav"] for r in chunk], axis=0)
                wp12, wa12, whf, rms25 = causal_encode_wavlm_batch(wavs, wavlm_m, dev)
                wavlm_phon_12hz[idx0 : idx0 + B] = wp12
                wavlm_acou_12hz[idx0 : idx0 + B] = wa12
                wavlm_25hz_hf[idx0 : idx0 + B] = whf
                aud_rms_25hz[idx0 : idx0 + B] = rms25

                cw, c_cum = causal_encode_clap_batch(wavs, clap_m, clap_proc, dev, windows_sec=clap_wins)
                clap_win[idx0 : idx0 + B] = cw
                clap_causal_cum[idx0 : idx0 + B] = c_cum

                sc_arr = np.stack([r["scene_rgb"] for r in chunk], axis=0)
                xs = (
                    torch.from_numpy(sc_arr).to(dev, non_blocking=True)
                    .reshape(B * n8, SCENE_SIZE, SCENE_SIZE, 3)
                    .permute(0, 3, 1, 2).to(dino_dtype) / 255.0 - im_mean
                ) / im_std
                cls_l, ctr_l, brd_l, pst_l = [], [], [], []
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dino_dtype == torch.bfloat16)):
                    for f0 in range(0, xs.shape[0], 256):
                        oh = dino_m(pixel_values=xs[f0 : f0 + 256]).last_hidden_state.float()
                        c_tok, p_tok = oh[:, 0, :], oh[:, 1:, :]
                        ctr_p, brd_p = p_tok[:, center_idx, :], p_tok[:, border_idx, :]
                        ctr_m, brd_m = ctr_p.mean(dim=1), brd_p.mean(dim=1)
                        c_n = F.normalize(c_tok, dim=-1)
                        p_n = F.normalize(p_tok, dim=-1)
                        ctr_n = F.normalize(ctr_p, dim=-1)
                        brd_n = F.normalize(brd_p, dim=-1)
                        p_disp = (1.0 - (p_n * c_n.unsqueeze(1)).sum(-1)).mean(-1)
                        ctr_disp = (1.0 - (ctr_n * F.normalize(ctr_m, dim=-1).unsqueeze(1)).sum(-1)).mean(-1)
                        brd_disp = (1.0 - (brd_n * F.normalize(brd_m, dim=-1).unsqueeze(1)).sum(-1)).mean(-1)
                        cb_cos = (F.normalize(ctr_m, dim=-1) * F.normalize(brd_m, dim=-1)).sum(-1)
                        cls_l.append(c_tok); ctr_l.append(ctr_m); brd_l.append(brd_m)
                        pst_l.append(torch.stack([p_disp, ctr_disp, brd_disp, cb_cos], dim=-1))

                scene_cls[idx0 : idx0 + B] = torch.cat(cls_l, 0).view(B, n8, 768).to(torch.float16).cpu().numpy()
                scene_center[idx0 : idx0 + B] = torch.cat(ctr_l, 0).view(B, n8, 768).to(torch.float16).cpu().numpy()
                scene_border[idx0 : idx0 + B] = torch.cat(brd_l, 0).view(B, n8, 768).to(torch.float16).cpu().numpy()
                scene_pstats[idx0 : idx0 + B] = torch.cat(pst_l, 0).view(B, n8, 4).cpu().numpy()

                valid_i = []
                for li, r in enumerate(chunk):
                    gi = idx0 + li
                    valid_av[gi] = bool(r["valid_av"])
                    actual_dur_sec[gi] = float(r["actual_dur_sec"])
                    scene_sharp_t[gi] = r["scene_sharp_t"]
                    has_face_12hz[gi] = r["has_face_t"][1::2]
                    fdr_12hz[gi] = r["fdr_t"][1::2]
                    far_12hz[gi] = r["far_t"][1::2]
                    has_face_8hz[gi] = r["has_face_t"][idx_8hz]
                    fdr_8hz[gi] = r["fdr_t"][idx_8hz]
                    far_8hz[gi] = r["far_t"][idx_8hz]
                    if r["any_face"] and r["mouth_rgb"] is not None:
                        valid_i.append(li)

                if valid_i:
                    Mv = len(valid_i)
                    m_arr = np.stack([chunk[li]["mouth_rgb"] for li in valid_i], axis=0)
                    u_arr = np.stack([chunk[li]["upper_rgb"] for li in valid_i], axis=0)
                    mc_sh_v = np.stack([chunk[li]["mouth_cheek_sh"] for li in valid_i], axis=0)

                    def _enc_roi(arr: np.ndarray, use_inner: bool) -> np.ndarray:
                        xr = (
                            torch.from_numpy(arr).to(dev, non_blocking=True)
                            .reshape(Mv * n25, ROI_SIZE, ROI_SIZE, 3)
                            .permute(0, 3, 1, 2).to(dino_dtype) / 255.0 - im_mean
                        ) / im_std
                        fl = []
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dino_dtype == torch.bfloat16)):
                            for f0 in range(0, xr.shape[0], 512):
                                oh = dino_m(pixel_values=xr[f0 : f0 + 512]).last_hidden_state.float()
                                if use_inner:
                                    fl.append(0.5 * oh[:, 0, :] + 0.5 * oh[:, 1:, :][:, inner7_idx, :].mean(dim=1))
                                else:
                                    fl.append(oh[:, 0, :])
                        return torch.cat(fl, 0).view(Mv, n25, 768).cpu().numpy()

                    mf25 = _enc_roi(m_arr, True)
                    uf25 = _enc_roi(u_arr, False)
                    hf25_v = np.stack([chunk[li]["has_face_t"] for li in valid_i], axis=0)
                    mn = np.where(hf25_v[..., None], mf25 / (np.linalg.norm(mf25, axis=-1, keepdims=True) + 1e-6), 0.0)
                    un = np.where(hf25_v[..., None], uf25 / (np.linalg.norm(uf25, axis=-1, keepdims=True) + 1e-6), 0.0)
                    mp, up = mn.reshape(Mv, n12, 2, 768), un.reshape(Mv, n12, 2, 768)
                    m12 = mp.mean(axis=2).astype(np.float16)
                    u12 = up.mean(axis=2).astype(np.float16)

                    im = np.linalg.norm(mp[:, :, 1] - mp[:, :, 0], axis=-1)
                    iu = np.linalg.norm(up[:, :, 1] - up[:, :, 0], axis=-1)
                    inter = np.zeros((Mv, n12), dtype=np.float32)
                    inter[:, 1:] = np.linalg.norm(mp[:, 1:, 0] - mp[:, :-1, 1], axis=-1)
                    nyq = np.log((im + 1e-4) / (inter + 1e-4))
                    dm = mn[:, 1:] - mn[:, :-1]
                    dm_u = dm / (np.linalg.norm(dm, axis=-1, keepdims=True) + 1e-6)
                    cos25 = np.zeros((Mv, n25), dtype=np.float32)
                    cos25[:, 2:] = np.sum(dm_u[:, 1:] * dm_u[:, :-1], axis=-1)
                    cos12 = cos25.reshape(Mv, n12, 2).mean(axis=2)
                    mc12 = mc_sh_v.reshape(Mv, n12, 2).mean(axis=2)
                    mhf = np.stack([np.log(im + 1e-4), np.log(iu + 1e-4), np.log(inter + 1e-4), nyq, cos12, mc12], axis=-1).astype(np.float32)

                    for ki, li in enumerate(valid_i):
                        gi = idx0 + li
                        mouth_12hz[gi] = m12[ki]
                        upper_12hz[gi] = u12[ki]
                        mouth_25hz_hf[gi] = mhf[ki]

            done = min(s0 + step_n, N)
            if done == N or done % 256 == 0:
                print(f"    [{cache_path.stem}] {done}/{N} (max_sec={max_sec:.1f}s, face_rate={has_face_12hz[:done, 24].mean():.2f})", flush=True)

    pack = apply_causal_missing_face_mask({
        "version": f"unified_mctf_stream_t0_{max_sec:.1f}s",
        "valid_av": valid_av,
        "actual_dur_sec": actual_dur_sec,
        "scene_cls": scene_cls,
        "scene_center": scene_center,
        "scene_border": scene_border,
        "scene_pstats": scene_pstats,
        "scene_sharp": scene_sharp_t.mean(axis=1),
        "scene_sharp_t": scene_sharp_t,
        "mouth_12hz": mouth_12hz,
        "upper_12hz": upper_12hz,
        "mouth_25hz_hf": mouth_25hz_hf,
        "has_face_12hz": has_face_12hz,
        "fdr_12hz": fdr_12hz,
        "far_12hz": far_12hz,
        "has_face_8hz": has_face_8hz,
        "fdr_8hz": fdr_8hz,
        "far_8hz": far_8hz,
        "has_face": has_face_12hz[:, -1],
        "fdr": fdr_12hz[:, -1],
        "far": far_12hz[:, -1],
        "wavlm_phon_12hz": wavlm_phon_12hz,
        "wavlm_acou_12hz": wavlm_acou_12hz,
        "wavlm_25hz_hf": wavlm_25hz_hf,
        "aud_rms_25hz": aud_rms_25hz,
        "clap_win": clap_win,
        "clap_win4": clap_win[:, 1:5, :],
        "clap_causal_cum": clap_causal_cum,
        "clap_global": clap_causal_cum[:, -1, :],
    })
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pack, cache_path)
    return pack


# =============================================================================
# 2. Strictly Causal Prefix Slicer & Prefix-Only Feature Evaluator
# =============================================================================

def build_causal_window_4s_or_prefix(pk: Dict[str, np.ndarray], t_cut: float) -> Tuple[Dict[str, np.ndarray], float]:
    """Extract strictly causal representation at timestamp `t_cut` (`0.00s` access beyond `t_cut`!).

    - For `t_cut <= 4.0s`: returns the growing causal prefix `[0, t_cut]` (`eff_len = t_cut`).
    - For `t_cut > 4.0s` (e.g. `4.8..8.0s` on `LAV-DF`): returns the trailing `4.0s` causal window
      `[t_cut - 4.0s, t_cut]` (`eff_len = 4.0`), carrying forward causal tracking & `clap_causal_cum` up to `t_cut`!
    """
    n25_total = pk["aud_rms_25hz"].shape[1]
    n8_total = pk["scene_cls"].shape[1]
    idx_8hz_all = np.clip(np.floor(np.arange(n8_total) * (25.0 / 8.0)).astype(int), 0, n25_total - 1)

    n25_e = int(round(t_cut * FPS_25))
    n12_e = n25_e // 2
    n8_e = int(np.sum(idx_8hz_all < n25_e))
    win_idx = int(round(t_cut / 0.8))  # 1..5 for <=4.0s, 6..10 for 4.8..8.0s

    if t_cut <= 4.0 + 1e-6:
        n25_s, n12_s, n8_s = 0, 0, 0
        eff_len = t_cut
        cw_cum_pre = pk["clap_causal_cum"][:, :win_idx, :]
        # Build 4 causal CLAP windows from completed windows `<= t_cut` (repeating latest completed causal window if <4)
        cw_done = pk["clap_win"][:, :win_idx, :] if "clap_win" in pk else pk["clap_causal_cum"][:, :win_idx, :]
        if win_idx == 1:
            cw4 = np.repeat(cw_done[:, :1, :], 4, axis=1)
        else:
            src4 = cw_done[:, 1:win_idx, :]  # completed 1.6s windows
            idxs = [min(k, src4.shape[1] - 1) for k in range(4)]
            cw4 = src4[:, idxs, :]
        # Pad `clap_causal_cum` to 5 slots strictly causally (`CausalRegimeSubspaces._causal_upsample_cw` only reads slots <= t_cut!)
        cw_cum_5 = np.zeros((len(pk["has_face"]), 5, 512), dtype=pk["clap_causal_cum"].dtype)
        cw_cum_5[:, :win_idx, :] = cw_cum_pre
    else:
        n25_s = n25_e - 100
        n12_s = n12_e - 50
        n8_s = n8_e - 32
        eff_len = 4.0
        assert n25_e - n25_s == 100 and n12_e - n12_s == 50 and n8_e - n8_s == 32
        cw_cum_5 = pk["clap_causal_cum"][:, win_idx - 5 : win_idx, :]
        cw4 = pk["clap_win"][:, win_idx - 4 : win_idx, :]

    clap_global_t = pk["clap_causal_cum"][:, win_idx - 1, :]
    sub_pk = {
        "scene_cls": pk["scene_cls"][:, n8_s:n8_e],
        "scene_center": pk["scene_center"][:, n8_s:n8_e],
        "scene_border": pk["scene_border"][:, n8_s:n8_e],
        "scene_pstats": pk["scene_pstats"][:, n8_s:n8_e],
        "scene_sharp": pk["scene_sharp_t"][:, n8_s:n8_e].mean(axis=1),
        "scene_sharp_t": pk["scene_sharp_t"][:, n8_s:n8_e],
        "mouth_12hz": pk["mouth_12hz"][:, n12_s:n12_e],
        "upper_12hz": pk["upper_12hz"][:, n12_s:n12_e],
        "mouth_25hz_hf": pk["mouth_25hz_hf"][:, n12_s:n12_e],
        "has_face_12hz": pk["has_face_12hz"][:, n12_s:n12_e],
        "fdr_12hz": pk["fdr_12hz"][:, n12_s:n12_e],
        "far_12hz": pk["far_12hz"][:, n12_s:n12_e],
        "has_face_8hz": pk["has_face_8hz"][:, n8_s:n8_e],
        "fdr_8hz": pk["fdr_8hz"][:, n8_s:n8_e],
        "far_8hz": pk["far_8hz"][:, n8_s:n8_e],
        "has_face": pk["has_face_12hz"][:, n12_e - 1],
        "fdr": pk["fdr_12hz"][:, n12_e - 1],
        "far": pk["far_12hz"][:, n12_e - 1],
        "wavlm_phon_12hz": pk["wavlm_phon_12hz"][:, n12_s:n12_e],
        "wavlm_acou_12hz": pk["wavlm_acou_12hz"][:, n12_s:n12_e],
        "wavlm_25hz_hf": pk["wavlm_25hz_hf"][:, n12_s:n12_e],
        "aud_rms_25hz": pk["aud_rms_25hz"][:, n25_s:n25_e],
        "clap_causal_cum": cw_cum_5,
        "clap_global": clap_global_t,
        "clap_win4": cw4,
    }
    return sub_pk, eff_len


class StreamingEvaluatorV2:
    """Evaluates frozen Head 1 + Head 2 + Propensity at any prefix `t_cut` with ZERO future leakage."""

    def __init__(self, ckpt: Dict, dev: torch.device):
        self.dev = dev
        self.sub = CausalRegimeSubspaces()
        self.sub.st = ckpt["subspace"]

        self.flows: Dict[str, StrictCausalCholeskyRQSFlow] = {}
        for key in ("vo", "ao", "mf", "af"):
            fl = StrictCausalCholeskyRQSFlow(StrictCausalFlowConfig(**ckpt["h1_cfgs"][key])).to(dev).eval()
            fl.load_state_dict(ckpt["h1_sds"][key], strict=True)
            self.flows[key] = fl

        self.schur: Dict[str, UnifiedSchurResidualFlow] = {}
        for k, st_d in ckpt["schur_v15b_st"].items():
            obj = UnifiedSchurResidualFlow(d_par=int(st_d["dp"].item()), standardize=("sdy" in st_d))
            obj.st = st_d
            if ckpt["schur_v15b_sds"][k] is not None:
                head = CholeskyRQSHeadV3(64, int(st_d["dp"].item()), num_bins=8, spline_bound=6.0)
                head.load_state_dict(ckpt["schur_v15b_sds"][k], strict=True)
                obj.flow_head = head.eval()
            self.schur[k] = obj

        self.prop = MacroScenePropensity(k_pca=32)
        self.prop.st = ckpt["macro_propensity_st"]

    @torch.no_grad()
    def compute_prefix_stats(
        self, pk_full: Dict[str, np.ndarray], t_cut: float, return_per_step: bool = False
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Optional[Dict[str, np.ndarray]]]:
        sub_pk, eff_len = build_causal_window_4s_or_prefix(pk_full, t_cut)
        n12 = sub_pk["mouth_12hz"].shape[1]
        n8 = sub_pk["scene_cls"].shape[1]

        # Pad sub_pk to 50/32 ONLY for `sub.transform_all` shape convenience, then IMMEDIATELY slice to `[:n12-1]` / `[:n8-1]`
        # BEFORE running `StrictCausalCholeskyRQSFlow` so padded tail steps NEVER enter any neural layer!
        if eff_len < 4.0 - 1e-6:
            pad12 = 50 - n12
            pad8 = 32 - n8
            pad25 = 100 - sub_pk["aud_rms_25hz"].shape[1]
            pk_for_td = dict(sub_pk)
            for k in ("mouth_12hz", "upper_12hz", "mouth_25hz_hf", "wavlm_phon_12hz", "wavlm_acou_12hz", "wavlm_25hz_hf"):
                pk_for_td[k] = np.pad(sub_pk[k], ((0, 0), (0, pad12), (0, 0)), mode="edge")
            for k in ("has_face_12hz", "fdr_12hz", "far_12hz"):
                pk_for_td[k] = np.pad(sub_pk[k], ((0, 0), (0, pad12)), mode="edge")
            for k in ("scene_cls", "scene_center", "scene_border", "scene_pstats"):
                pk_for_td[k] = np.pad(sub_pk[k], ((0, 0), (0, pad8), (0, 0)), mode="edge")
            for k in ("has_face_8hz", "fdr_8hz", "far_8hz", "scene_sharp_t"):
                pk_for_td[k] = np.pad(sub_pk[k], ((0, 0), (0, pad8)), mode="edge")
            pk_for_td["aud_rms_25hz"] = np.pad(sub_pk["aud_rms_25hz"], ((0, 0), (0, pad25)), mode="edge")
        else:
            pk_for_td = sub_pk

        td = self.sub.transform_all(pk_for_td)
        h1_st: Dict[str, np.ndarray] = {}
        step_traces: Dict[str, np.ndarray] = {}
        for key, pref, ck, t_y, t_x in (
            ("vo", "VO", "c_8", n8 - 1, n12 - 1),
            ("ao", "AO", "c_12", n12 - 1, n8 - 1),
            ("mf", "MF", "c_12", n12 - 1, n12 - 1),
            ("af", "AF", "c_12", n12 - 1, n12 - 1),
        ):
            res_f = eval_strict_causal_flow_stats(
                self.flows[key],
                td[f"y_{key}"][:, :t_y],
                td[f"x_{key}"][:, :t_x],
                td[ck][:, :t_y],
                self.dev, pref, bs=256, return_per_step=return_per_step,
            )
            for rk, rv in res_f.items():
                if "_step_" in rk:
                    step_traces[rk] = rv
                else:
                    h1_st[rk] = rv

        # Head 2 strictly unpadded prefix kinematics & static representations!
        if eff_len >= 4.0 - 1e-6:
            R_pre = extract_causal_reps_v15b(sub_pk)
        else:
            # Build unpadded prefix reps directly from `sub_pk` (`n8 >= 6`, `n12 >= 10` at `t_cut >= 0.8s`)
            N = len(sub_pk["has_face"])
            sc = _l2(sub_pk["scene_cls"].astype(np.float32))
            sct = _l2(sub_pk["scene_center"].astype(np.float32))
            sbd = _l2(sub_pk["scene_border"].astype(np.float32))
            wa = sub_pk["wavlm_acou_12hz"].astype(np.float32)
            m12 = _l2(sub_pk["mouth_12hz"].astype(np.float32))
            u12 = _l2(sub_pk["upper_12hz"].astype(np.float32))
            cg = _l2(sub_pk["clap_global"].astype(np.float32))
            cw4 = _l2(sub_pk["clap_win4"].astype(np.float32))

            vc, vct, vbd = _l2(sc.mean(1)), _l2(sct.mean(1)), _l2(sbd.mean(1))
            vcb = _l2(vct - vbd)
            mm, um = _l2(m12.mean(1)), _l2(u12.mean(1))
            msu = _l2(mm - um)
            wam, wasd = wa.mean(1), wa.std(1)
            vj = np.concatenate([vc, vct], axis=-1)
            aj = np.concatenate([cg, _l2(wam)], axis=-1)

            dsc, dsct = sc[:, 1:] - sc[:, :-1], sct[:, 1:] - sct[:, :-1]
            d2sc = dsc[:, 1:] - dsc[:, :-1]
            dm, du = m12[:, 1:] - m12[:, :-1], u12[:, 1:] - u12[:, :-1]
            d2m = dm[:, 1:] - dm[:, :-1]

            # 4 causal sub-windows of `sc` proportional to prefix `n8`
            w_edges = np.linspace(0, n8, 5).astype(int)
            s4_list = []
            for wi in range(4):
                a_i, b_i = w_edges[wi], max(w_edges[wi] + 1, w_edges[wi + 1])
                s4_list.append(_l2(sc[:, a_i:b_i].mean(1)))
            s4 = np.stack(s4_list, axis=1).astype(np.float32)

            R_pre = {
                "v_cls": vc, "v_ctr": vct, "v_cb": vcb, "v_joint": vj,
                "v_kin": np.concatenate([sc.std(1), dsc.std(1), d2sc.std(1), dsct.std(1)], axis=-1).astype(np.float32),
                "cg": cg, "wa_m": wam, "wa_sd": wasd, "a_joint": aj,
                "m_m": mm, "u_m": um, "m_su": msu,
                "m_su_cat": np.concatenate([mm, msu], axis=-1).astype(np.float32),
                "m_kin": np.concatenate([m12.std(1), dm.std(1), d2m.std(1), du.std(1), (dm - du).std(1)], axis=-1).astype(np.float32),
                "s4": s4, "cw4": cw4,
                "va_joint": np.concatenate([vj, aj], axis=-1).astype(np.float32),
            }

        h2_st = eval_schur_v15b(self.schur, R_pre, self.dev)
        u_ctx = self.prop.transform_vcls(R_pre["v_cls"])
        return {**h1_st, **h2_st}, sub_pk, u_ctx, (step_traces if return_per_step else None)


# =============================================================================
# 3. Sequential Stopping Rules & Anti-Gaming Streaming Metrics
# =============================================================================

def score_and_pval_step(
    cal_obj: Loc2DPanFreeCalibrator,
    st: Dict[str, np.ndarray],
    pk_sub: Dict[str, np.ndarray],
    u_ctx: np.ndarray,
    cal: Dict,
) -> Dict[str, np.ndarray]:
    g = g_face_gate(pk_sub, border_aware=False)
    oc_q, fc_q, c_q = cal_obj._regime_scores_2d(st, pk_sub, u_ctx, cal)
    po = cal_obj._wpval_upper(cal["oc2"], cal["wop2"], oc_q)
    W2 = cal_obj._k_face_2d(cal["c2_fc"], cal["wfc2"], c_q, norm=False, min_k=25)
    pf = cal_obj._loc_pval(cal["fc2"], W2, fc_q)
    zo, zf = _p2z(1.0 - po), _p2z(1.0 - pf)
    score = (1.0 - g) * _sp(zo) + g * _sp(zf) - float(_sp(TAU_95))
    # Blended conformal p-value at step t_m
    pval = np.clip((1.0 - g) * po + g * pf, 1e-4, 1.0)
    return {"score": score, "pval": pval, "g_face": g}


def order_stat_conformal_quantile(vals: np.ndarray, alpha: float = 0.05) -> float:
    """Exact finite-sample conformal order statistic `vals_{(ceil((n+1)(1-alpha)))}`."""
    v = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(v)
    k = int(math.ceil((n + 1) * (1.0 - alpha))) - 1
    k = int(np.clip(k, 0, n - 1))
    return float(v[k])


def weighted_conformal_quantile(vals: np.ndarray, weights: np.ndarray, alpha: float = 0.05) -> float:
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.mean()), 1e-8)
    o = np.argsort(v)
    vs, ws = v[o], w[o]
    # Include +1 test point weight for finite-sample conservativeness
    target = (1.0 - alpha) * (float(ws.sum()) + 1.0)
    idx = int(np.searchsorted(np.cumsum(ws), target, side="left"))
    return float(vs[min(idx, len(vs) - 1)])


def run_stopping_rule(
    scores_mat: np.ndarray,      # [N, M]
    pvals_mat: np.ndarray,       # [N, M]
    gface_mat: np.ndarray,       # [N, M]
    active_steps: np.ndarray,    # [N] int in 1..M
    grid_sec: Tuple[float, ...],
    rule: str,
    alpha: float = 0.05,
    q_open: float = 0.0,
    q_face: float = 0.0,
) -> np.ndarray:
    """Returns stopping time `tau_i` in seconds (`+inf` if never triggered within active horizon)."""
    N, M = scores_mat.shape
    taus = np.full(N, np.inf, dtype=np.float64)

    if rule == "M1_Naive_Repeated":
        for i in range(N):
            lim = int(active_steps[i])
            hit = np.where(scores_mat[i, :lim] > 0.0)[0]
            if len(hit) > 0:
                taus[i] = grid_sec[int(hit[0])]
    elif rule == "M2_Ville_EProcess":
        # Anytime-valid sequential e-process constructed from calibrated step p-values:
        # Vovk-Wang calibrator e_r = 0.5 * p_r^{-0.5} (E_{H0}[e_r] <= int_0^1 0.5 u^{-0.5} du = 1),
        # causal betting/mixture martingale E_m = 0.5 * E_{m-1} * (1 + e_m), E_0 = 1, Ville threshold 1/alpha = 20.
        thr_e = 1.0 / alpha
        for i in range(N):
            lim = int(active_steps[i])
            E = 1.0
            for m in range(lim):
                e_step = 0.5 * (max(float(pvals_mat[i, m]), 1e-4) ** (-0.5))
                E = 0.5 * E * (1.0 + e_step)
                if E >= thr_e:
                    taus[i] = grid_sec[m]
                    break
    elif rule == "M3_Bonferroni_Union":
        p_thr = alpha / float(M)
        for i in range(N):
            lim = int(active_steps[i])
            hit = np.where(pvals_mat[i, :lim] <= p_thr)[0]
            if len(hit) > 0:
                taus[i] = grid_sec[int(hit[0])]
    elif rule == "M4_PrefixMax_Theorem2":
        for i in range(N):
            lim = int(active_steps[i])
            thr_m = (1.0 - gface_mat[i, :lim]) * q_open + gface_mat[i, :lim] * q_face
            hit = np.where(scores_mat[i, :lim] > thr_m)[0]
            if len(hit) > 0:
                taus[i] = grid_sec[int(hit[0])]
    else:
        raise ValueError(rule)
    return taus


def summarize_streaming_metrics(
    taus_real: Dict[str, np.ndarray],
    taus_fake: Dict[str, np.ndarray],
    grid_sec: Tuple[float, ...],
    lav_onset_sec: Optional[np.ndarray] = None,
) -> Dict:
    real_fprs = {
        k: round(float(np.mean(np.isfinite(v)) * 100.0), 2)
        for k, v in taus_real.items()
    }
    fake_out = {}
    for fk, tf in taus_fake.items():
        det = np.isfinite(tf)
        miss_rate = float(np.mean(~det) * 100.0)
        tpr = 100.0 - miss_rate
        # Unconditional quantiles over [0, +inf] (missed clips = +inf!)
        def _unc_q(q: float):
            v = float(np.quantile(tf, q)) if np.mean(det) >= q else float("inf")
            if not math.isfinite(v):
                return "inf"
            # Exact order-stat quantile on sorted finite+inf array
            s = np.sort(tf)
            idx = min(len(s) - 1, int(math.ceil(q * len(s))) - 1)
            return round(float(s[idx]), 2) if math.isfinite(s[idx]) else "inf"

        cum_recall = {f"{t:.1f}s": round(float(np.mean(tf <= t + 1e-6) * 100.0), 2) for t in grid_sec}
        cond_mean = round(float(np.mean(tf[det])), 3) if np.any(det) else None
        cond_med = round(float(np.median(tf[det])), 3) if np.any(det) else None

        entry = {
            "n_fakes": int(len(tf)),
            "within_horizon_tpr_pct": round(tpr, 2),
            "within_horizon_miss_rate_pct": round(miss_rate, 2),
            "unconditional_delay_sec": {
                "Q25": _unc_q(0.25),
                "Median": _unc_q(0.50),
                "Q75": _unc_q(0.75),
            },
            "conditional_delay_detected_sec": {
                "mean": cond_mean,
                "median": cond_med,
                "includes_chunk_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
            },
            "cumulative_recall_curve_pct": cum_recall,
        }
        if fk == "LAVDF_Fakes_480" and lav_onset_sec is not None and np.any(det):
            post_onset = np.maximum(0.0, tf[det] - lav_onset_sec[det])
            entry["post_fake_onset_delay_detected_sec"] = {
                "mean": round(float(np.mean(post_onset)), 3),
                "median": round(float(np.median(post_onset)), 3),
            }
        fake_out[fk] = entry
    return {"anytime_real_fpr_pct": real_fprs, "fake_detection_and_delay": fake_out}


# =============================================================================
# 4. LAV-DF Zero-Shot Causal 12.5 Hz Temporal Localization
# =============================================================================

def evaluate_lavdf_zeroshot_localization(
    stream_ev: StreamingEvaluatorV2,
    pk_lav_cal80: Dict[str, np.ndarray],
    pk_lav_eval640: Dict[str, np.ndarray],
    lav_meta: List[Dict],
) -> Dict:
    """Constructs a 100% strictly causal `12.5 Hz` (`80 ms`) step-level anomaly trace across `[0, min(8.0s, dur)]`
    calibrated ONLY on untouched `lavdf640_real[:80]`, and evaluates zero-shot localization against `fake_periods`!
    """
    def _stitch_causal_12hz_trace(pk: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = len(pk["has_face"])
        # Steps 0..48 (timestamps 0.08..3.92s) from [0, 4.0s] causal window
        _, _, _, st_4 = stream_ev.compute_prefix_stats(pk, 4.0, return_per_step=True)
        assert st_4 is not None
        af_l = [st_4["AF_step_pcmi"]]            # [N, 49]
        mf_l = [np.abs(st_4["MF_step_wh"])]      # [N, 49]
        ao_l = [st_4["AO_step_pcmi"]]            # [N, 49]
        # Steps 49..98 (timestamps 4.00..7.92s): each 0.8s hop appends its newly arrived 10 causal steps [-10:]!
        for t_m in (4.8, 5.6, 6.4, 7.2, 8.0):
            _, _, _, st_m = stream_ev.compute_prefix_stats(pk, t_m, return_per_step=True)
            assert st_m is not None
            af_l.append(st_m["AF_step_pcmi"][:, -10:])
            mf_l.append(np.abs(st_m["MF_step_wh"][:, -10:]))
            ao_l.append(st_m["AO_step_pcmi"][:, -10:])
        return (
            np.concatenate(af_l, axis=1),  # [N, 99] -> tau_k = (k+1)/12.5 in [0.08..7.92s]
            np.concatenate(mf_l, axis=1),
            np.concatenate(ao_l, axis=1),
        )

    af_cal, mf_cal, ao_cal = _stitch_causal_12hz_trace(pk_lav_cal80)
    # Standardize strictly on untouched `lavdf640_real[:80]` within active clip durations!
    cal_mask = np.zeros_like(af_cal, dtype=bool)
    taus_99 = (np.arange(99, dtype=np.float64) + 1.0) / 12.5
    for i in range(len(pk_lav_cal80["actual_dur_sec"])):
        cal_mask[i] = taus_99 <= float(pk_lav_cal80["actual_dur_sec"][i]) + 1e-4

    mu_af, sd_af = float(af_cal[cal_mask].mean()), float(af_cal[cal_mask].std() + 1e-4)
    mu_mf, sd_mf = float(mf_cal[cal_mask].mean()), float(mf_cal[cal_mask].std() + 1e-4)
    mu_ao, sd_ao = float(ao_cal[cal_mask].mean()), float(ao_cal[cal_mask].std() + 1e-4)

    af_ev, mf_ev, ao_ev = _stitch_causal_12hz_trace(pk_lav_eval640)
    z_raw = (
        0.45 * ((af_ev - mu_af) / sd_af)
        + 0.35 * ((mf_ev - mu_mf) / sd_mf)
        + 0.20 * ((ao_ev - mu_ao) / sd_ao)
    )
    # Strictly causal 5-step (0.40s trailing hop) moving average
    z_causal = np.zeros_like(z_raw)
    for k in range(99):
        k0 = max(0, k - 4)
        z_causal[:, k] = np.mean(z_raw[:, k0 : k + 1], axis=1)

    rng = np.random.default_rng(202702)
    hop_tol = 0.40  # Published WavLM causal hop latency

    by_mod: Dict[str, Dict[str, List[float]]] = {
        m: {"within_vid_auc": [], "hit": [], "rand_hit": [], "dist": [], "rand_dist": []}
        for m in ("ALL", "fake_fake", "fake_real", "real_fake")
    }

    for i, item in enumerate(lav_meta):
        if int(item["label"]) != 1:
            continue
        periods = item.get("fake_periods", [])
        if not periods:
            continue
        dur_i = float(pk_lav_eval640["actual_dur_sec"][i])
        valid_k = np.where(taus_99 <= dur_i + 1e-4)[0]
        if len(valid_k) < 8:
            continue
        t_v = taus_99[valid_k]
        a_v = z_causal[i, valid_k]

        # Ground-truth step labels accounting for causal trailing window response `[s, e + 0.40s]`
        y_step = np.zeros(len(t_v), dtype=bool)
        has_overlap = False
        for s_p, e_p in periods:
            if float(s_p) < dur_i - 0.10:
                has_overlap = True
                y_step |= (t_v >= float(s_p) - 0.08) & (t_v <= float(e_p) + hop_tol)
        if not has_overlap:
            continue

        t_peak = float(t_v[int(np.argmax(a_v))])
        t_rand = float(t_v[int(rng.integers(0, len(t_v)))])

        def _seg_dist(tp: float) -> Tuple[bool, float]:
            best = 1e9
            inside = False
            for s_p, e_p in periods:
                if float(s_p) - 0.08 <= tp <= float(e_p) + hop_tol:
                    inside = True
                    best = 0.0
                else:
                    best = min(best, abs(tp - float(s_p)), abs(tp - float(e_p)))
            return inside, float(best)

        hit_m, d_m = _seg_dist(t_peak)
        hit_r, d_r = _seg_dist(t_rand)
        mod = str(item.get("modality_type", "fake_fake"))

        for bucket in ("ALL", mod):
            if bucket not in by_mod:
                continue
            by_mod[bucket]["hit"].append(1.0 if hit_m else 0.0)
            by_mod[bucket]["rand_hit"].append(1.0 if hit_r else 0.0)
            by_mod[bucket]["dist"].append(d_m)
            by_mod[bucket]["rand_dist"].append(d_r)
            if y_step.any() and (~y_step).any():
                by_mod[bucket]["within_vid_auc"].append(auc_np(a_v[~y_step], a_v[y_step]))

    out = {}
    for bucket, d in by_mod.items():
        if not d["hit"]:
            continue
        out[bucket] = {
            "n_evaluable_fakes_in_8s": len(d["hit"]),
            "within_video_frame_auroc_mean": round(float(np.mean(d["within_vid_auc"])), 2) if d["within_vid_auc"] else None,
            "peak_hit_rate_pct": round(float(np.mean(d["hit"]) * 100.0), 2),
            "random_baseline_hit_rate_pct": round(float(np.mean(d["rand_hit"]) * 100.0), 2),
            "peak_to_segment_dist_mean_sec": round(float(np.mean(d["dist"])), 3),
            "peak_to_segment_dist_median_sec": round(float(np.median(d["dist"])), 3),
            "random_baseline_dist_mean_sec": round(float(np.mean(d["rand_dist"])), 3),
        }
    return out


# =============================================================================
# 5. Main Execution
# =============================================================================

def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_sha = sha256_file(CKPT_PATH)
    assert ckpt_sha.startswith("28f7815c4bdb79eb"), f"Unexpected checkpoint SHA256: {ckpt_sha}"
    print(f"=== [Phase 2 T2.2] Finite-Horizon Prefix-Max Streaming Forensics & LAV-DF Localization (SHA={ckpt_sha[:16]}) ===", flush=True)

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    stream_ev = StreamingEvaluatorV2(ckpt, dev)

    # 1. Strict 5-Way Disjoint Real Partition: N_fit | N_val | N_std | N_conf_inner | N_stream_cal
    pk_real, manifest = load_causal_real_shards()
    splits = np.array([x["split"] for x in manifest])
    sources = np.array([x["source"] for x in manifest])
    paths_real = [x["path"] for x in manifest]
    ok = pk_real["valid_av"]

    idx_fit = np.where((splits == "fit") & ok)[0]
    idx_val = np.where((splits == "val") & ok)[0]
    idx_std = np.where((splits == "std") & ok)[0]
    idx_cnf_all = np.where((splits == "conf") & ok)[0]

    # Deterministic 60%/40% source-stratified split of `conf` into `N_conf_inner` vs `N_stream_cal_4s`
    rng_split = np.random.default_rng(202702)
    idx_cnf_inner_l, idx_stream_cal_l = [], []
    for src_u in sorted(set(sources[idx_cnf_all].tolist())):
        sub = idx_cnf_all[sources[idx_cnf_all] == src_u].copy()
        rng_split.shuffle(sub)
        n_in = int(round(0.60 * len(sub)))
        idx_cnf_inner_l.append(np.sort(sub[:n_in]))
        idx_stream_cal_l.append(np.sort(sub[n_in:]))
    idx_cnf_inner = np.sort(np.concatenate(idx_cnf_inner_l))
    idx_stream_cal = np.sort(np.concatenate(idx_stream_cal_l))

    # Zero-overlap assertions across all 5 splits!
    sets5 = [set(idx_fit.tolist()), set(idx_val.tolist()), set(idx_std.tolist()), set(idx_cnf_inner.tolist()), set(idx_stream_cal.tolist())]
    for a in range(len(sets5)):
        for b in range(a + 1, len(sets5)):
            assert len(sets5[a] & sets5[b]) == 0, f"Calibration split leak between {a} and {b}!"

    pk_val = subset_np_pack(pk_real, idx_val)
    pk_std = subset_np_pack(pk_real, idx_std)
    pk_cnf_inner = subset_np_pack(pk_real, idx_cnf_inner)
    src_val, src_std, src_cnf_inner = sources[idx_val], sources[idx_std], sources[idx_cnf_inner]
    stream_cal_paths_4s = [paths_real[i] for i in idx_stream_cal]
    src_stream_cal_4s = sources[idx_stream_cal]
    del pk_real
    gc.collect()

    print(
        f"[Split Audit PASS] N_fit={len(idx_fit)} | N_val={len(idx_val)} | N_std={len(idx_std)} | "
        f"N_conf_inner={len(idx_cnf_inner)} | N_stream_cal_4s={len(idx_stream_cal)} (0 overlap!)",
        flush=True,
    )

    # 2. Fit (or Reuse Cached) Per-Horizon Inner 2-D Localized Calibrators `cal_inner[t_m]`
    cal_obj = Loc2DPanFreeCalibrator(w_wild_in_face=0.30, w_celeb_rel=0.45, face_bw=0.35, lam_ctx=1.0, kappa=1.5)
    if STREAM_CAL_CKPT.exists():
        prev_sc = torch.load(STREAM_CAL_CKPT, map_location="cpu", weights_only=False)
        if prev_sc.get("base_model_sha256") == ckpt_sha and "cal_inner_by_t" in prev_sc:
            cal_inner_by_t = prev_sc["cal_inner_by_t"]
            print("[Inner Per-Horizon Calibrators CacheHit] Reusing verified cal_inner_by_t for {0.8..4.0}s", flush=True)
        else:
            cal_inner_by_t = {}
    else:
        cal_inner_by_t = {}

    if not cal_inner_by_t:
        for t_m in GRID_4S:
            st0, pk0_s, u0, _ = stream_ev.compute_prefix_stats(pk_val, t_m)
            st1, pk1_s, u1, _ = stream_ev.compute_prefix_stats(pk_std, t_m)
            st2, pk2_s, u2, _ = stream_ev.compute_prefix_stats(pk_cnf_inner, t_m)
            cal_inner_by_t[t_m] = cal_obj.fit_2d(
                OPEN_SPEC_FULL, FACE_SPEC_FULL,
                st0, pk0_s, u0, src_val,
                st1, pk1_s, u1, src_std,
                st2, pk2_s, u2, src_cnf_inner,
            )
        print("[Inner Per-Horizon Calibrators Ready] t_m in {0.8, 1.6, 2.4, 3.2, 4.0}s", flush=True)

    # 3. Extract ALL Streaming Calibration & Test Packs Strictly from `start_s = 0.0`!
    expected_caches = [
        "t0_stream_cal_4s.pt", "t0_mvad1616_4s.pt", "t0_mavos1000_4s.pt", "t0_tv300_4s.pt",
        "t0_vgg400_4s.pt", "t0_ditto_real24_4s.pt", "t0_ditto_fake144_4s.pt",
        "t0_lavdf_cal80_8s.pt", "t0_lavdf_eval640_8s.pt",
    ]
    if all((CACHE_DIR / nm).exists() for nm in expected_caches):
        models_fe = {}
    else:
        models_fe = {
            "dino": AutoModel.from_pretrained(str(ROOT / "models/dinov2-base")).to(dev, dtype=torch.bfloat16).eval(),
            "wavlm": AutoModel.from_pretrained(str(ROOT / "models/wavlm-base-plus")).to(dev, dtype=torch.bfloat16).eval(),
            "clap": ClapModel.from_pretrained(str(ROOT / "models/larger_clap_general")).to(dev).eval(),
            "clap_proc": ClapProcessor.from_pretrained(str(ROOT / "models/larger_clap_general")),
        }
    yunet_onnx = ROOT / "models/face_detection_yunet_2023mar.onnx"

    # Verify untouched LAV-DF calibration split `lav_r[:80]` vs test `lav_r[80:160]` + `lav_f`
    lav_all_meta = json.loads((ROOT / "checkpoints/m_ctf/stage1_eval_cache/lavdf640_meta.json").read_text())
    lav_reals_all = [x for x in lav_all_meta if int(x["label"]) == 0]
    lav_fakes_all = [x for x in lav_all_meta if int(x["label"]) == 1]
    assert len(lav_reals_all) == 160 and len(lav_fakes_all) == 480
    lav_cal80_paths = [x["path"] for x in lav_reals_all[:80]]
    lav_test_reals80_paths = [x["path"] for x in lav_reals_all[80:160]]
    real_pool_path_set = set(paths_real)
    assert len(set(lav_cal80_paths) & real_pool_path_set) == 0, "lavdf_cal80 leaked into real_pool!"
    assert len(set(lav_cal80_paths) & set(lav_test_reals80_paths)) == 0, "lavdf_cal80 leaked into lavdf_test80!"

    # Gather paths for MVAD, MAVOS, Ditto, TV300, VGG400
    with h5py.File(ROOT / "features/test_mvad.h5", "r") as f:
        mv_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        mv_y = f["label"][:].astype(int)
    mavos_it = json.loads((ROOT / "data/mavos_dd_1000/mavos_dd_1000_manifest.json").read_text())
    mav_paths = [x["path"] for x in mavos_it]
    mav_y = np.array([int(x["label"]) for x in mavos_it])
    mav_src = np.array([str(x["source"]) for x in mavos_it])

    from scripts.run_mctf_stage0_mvp import resolve_tv_test300_paths
    from scripts.stage1_extract_eval_3stream import resolve_vgg400_paths
    tv300_paths = resolve_tv_test300_paths()
    vgg400_paths = resolve_vgg400_paths()

    dit_base = ROOT / "data/v3_stage2b_ditto_cfg_sweep"
    dit_real_paths = [str(dit_base / "real_matched" / f"spk_{i:02d}.mp4") for i in range(24)]
    dit_fake_paths, dit_fake_cfgs = [], []
    for c in (0.5, 1.0, 2.0, 4.0, 7.0, 12.0):
        for i in range(24):
            dit_fake_paths.append(str(dit_base / f"cfg_{c:.1f}" / f"spk_{i:02d}.mp4"))
            dit_fake_cfgs.append(c)
    dit_fake_cfgs_arr = np.array(dit_fake_cfgs)

    print("\n>>> Extracting `start_s = 0.0` Causal Streaming Packs (4.0s & 8.0s LAV-DF)...", flush=True)
    pk_scal_4s = extract_streaming_t0_pack(stream_cal_paths_4s, CACHE_DIR / "t0_stream_cal_4s.pt", 4.0, models_fe, yunet_onnx, dev)
    pk_mvad_t0 = extract_streaming_t0_pack(mv_paths, CACHE_DIR / "t0_mvad1616_4s.pt", 4.0, models_fe, yunet_onnx, dev)
    pk_mavos_t0 = extract_streaming_t0_pack(mav_paths, CACHE_DIR / "t0_mavos1000_4s.pt", 4.0, models_fe, yunet_onnx, dev)
    pk_tv300_t0 = extract_streaming_t0_pack(tv300_paths, CACHE_DIR / "t0_tv300_4s.pt", 4.0, models_fe, yunet_onnx, dev)
    pk_vgg400_t0 = extract_streaming_t0_pack(vgg400_paths, CACHE_DIR / "t0_vgg400_4s.pt", 4.0, models_fe, yunet_onnx, dev)
    pk_dit_r_t0 = extract_streaming_t0_pack(dit_real_paths, CACHE_DIR / "t0_ditto_real24_4s.pt", 4.0, models_fe, yunet_onnx, dev)
    pk_dit_f_t0 = extract_streaming_t0_pack(dit_fake_paths, CACHE_DIR / "t0_ditto_fake144_4s.pt", 4.0, models_fe, yunet_onnx, dev)

    pk_lav_cal80_8s = extract_streaming_t0_pack(lav_cal80_paths, CACHE_DIR / "t0_lavdf_cal80_8s.pt", 8.0, models_fe, yunet_onnx, dev, bs=8)
    pk_lav_ev640_8s = extract_streaming_t0_pack([x["path"] for x in lav_all_meta], CACHE_DIR / "t0_lavdf_eval640_8s.pt", 8.0, models_fe, yunet_onnx, dev, bs=8)

    del models_fe
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Evaluate Prefix Trajectories `[N, M]` on `N_stream_cal` & All Streaming Test Suites
    def _eval_trajectory_matrix(pk: Dict[str, np.ndarray], grid: Tuple[float, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = len(pk["has_face"])
        M = len(grid)
        sc_m = np.zeros((N, M), dtype=np.float64)
        pv_m = np.ones((N, M), dtype=np.float64)
        gf_m = np.zeros((N, M), dtype=np.float64)
        for mi, t_m in enumerate(grid):
            st_t, pk_sub, u_t, _ = stream_ev.compute_prefix_stats(pk, t_m)
            cal_t = cal_inner_by_t[min(t_m, 4.0)]
            sp_out = score_and_pval_step(cal_obj, st_t, pk_sub, u_t, cal_t)
            sc_m[:, mi] = sp_out["score"]
            pv_m[:, mi] = sp_out["pval"]
            gf_m[:, mi] = sp_out["g_face"]
        # Active chunks strictly bounded by true clip duration `actual_dur_sec`
        act = np.clip(np.floor((pk["actual_dur_sec"] + 0.05) / 0.8).astype(int), 1, M)
        return sc_m, pv_m, gf_m, act

    sc_cal4, pv_cal4, gf_cal4, act_cal4 = _eval_trajectory_matrix(pk_scal_4s, GRID_4S)
    max_cal4 = np.array([float(np.max(sc_cal4[i, : act_cal4[i]])) for i in range(len(act_cal4))])

    # Fit Theorem 2 Prefix-Max 4.0s thresholds on `N_stream_cal_4s` (using exact same source weights as calibrator!)
    op_mask_4, w_op_4, fc_mask_4, w_fc_4 = cal_obj._masks_weights(src_stream_cal_4s, gf_cal4[:, -1])
    q4_open = weighted_conformal_quantile(max_cal4[op_mask_4], w_op_4, alpha=0.05)
    q4_face = weighted_conformal_quantile(max_cal4[fc_mask_4], w_fc_4, alpha=0.05)
    q4_global_orderstat = order_stat_conformal_quantile(max_cal4, alpha=0.05)

    # Fit Theorem 2 Prefix-Max 8.0s order-statistic threshold on `lavdf640_real[:80]`!
    sc_cal8, pv_cal8, gf_cal8, act_cal8 = _eval_trajectory_matrix(pk_lav_cal80_8s, GRID_8S)
    max_cal8 = np.array([float(np.max(sc_cal8[i, : act_cal8[i]])) for i in range(len(act_cal8))])
    q8_lav_orderstat = order_stat_conformal_quantile(max_cal8, alpha=0.05)

    print(
        f"\n[Theorem 2 Prefix-Max Thresholds Fitted on Independent `t=0` Real Trajectories]\n"
        f"  4.0s (N_stream_cal={len(max_cal4)}): q_open={q4_open:+.4f} | q_face={q4_face:+.4f} | q_global_orderstat={q4_global_orderstat:+.4f}\n"
        f"  8.0s LAV-DF (N_lav_cal80={len(max_cal8)}): q8_orderstat={q8_lav_orderstat:+.4f}",
        flush=True,
    )

    # Evaluate 4.0s test suites
    sc_mv, pv_mv, gf_mv, act_mv = _eval_trajectory_matrix(pk_mvad_t0, GRID_4S)
    sc_ma, pv_ma, gf_ma, act_ma = _eval_trajectory_matrix(pk_mavos_t0, GRID_4S)
    sc_tv, pv_tv, gf_tv, act_tv = _eval_trajectory_matrix(pk_tv300_t0, GRID_4S)
    sc_vg, pv_vg, gf_vg, act_vg = _eval_trajectory_matrix(pk_vgg400_t0, GRID_4S)
    sc_dr, pv_dr, gf_dr, act_dr = _eval_trajectory_matrix(pk_dit_r_t0, GRID_4S)
    sc_df, pv_df, gf_df, act_df = _eval_trajectory_matrix(pk_dit_f_t0, GRID_4S)

    # Evaluate 8.0s LAV-DF (ONLY held-out reals `lav_r[80:160]` + `480` fakes!)
    lav_y_all = np.array([int(x["label"]) for x in lav_all_meta])
    lav_real_indices = np.where(lav_y_all == 0)[0]
    lav_test_real80_idx = lav_real_indices[80:160]
    lav_fake480_idx = np.where(lav_y_all == 1)[0]
    lav_onset_480 = np.array([
        float(lav_all_meta[i]["fake_periods"][0][0]) if lav_all_meta[i].get("fake_periods") else 0.0
        for i in lav_fake480_idx
    ])

    sc_lav8, pv_lav8, gf_lav8, act_lav8 = _eval_trajectory_matrix(pk_lav_ev640_8s, GRID_8S)

    # Compare all 4 sequential stopping rules!
    rules_4s = {}
    rules_8s = {}
    print(
        f"\n>>> [4.0s Streaming Benchmark: t=0 Prefix-by-Prefix Stopping Rules at Nominal alpha = 5.0%]\n"
        f"{'Stopping Rule':24s} | {'UGC_F':>6s} {'TV_F':>5s} {'VGG_F':>6s} {'MAV_F':>6s} {'Dit_F':>6s} | "
        f"{'MVAD_TPR/Med':>14s} {'Echo_TPR/Med':>14s} {'Ditto_TPR/Med':>15s}",
        flush=True,
    )
    print("-" * 120, flush=True)

    m_mv_r, m_mv_f = (mv_y == 0), (mv_y == 1)
    m_ma_r, m_ma_f = (mav_y == 0), (mav_y == 1)
    m_ma_echo = (mav_y == 1) & (mav_src == "MAVOS_echomimic")
    m_ma_memo = (mav_y == 1) & (mav_src == "MAVOS_memo")
    m_dit_low = dit_fake_cfgs_arr <= 1.0 + 1e-6

    for rname in ("M1_Naive_Repeated", "M2_Ville_EProcess", "M3_Bonferroni_Union", "M4_PrefixMax_Theorem2"):
        taus_r4 = {
            "MVAD_Real_UGC_500": run_stopping_rule(sc_mv[m_mv_r], pv_mv[m_mv_r], gf_mv[m_mv_r], act_mv[m_mv_r], GRID_4S, rname, 0.05, q4_open, q4_face),
            "TalkVid_300": run_stopping_rule(sc_tv, pv_tv, gf_tv, act_tv, GRID_4S, rname, 0.05, q4_open, q4_face),
            "VGGSound_400": run_stopping_rule(sc_vg, pv_vg, gf_vg, act_vg, GRID_4S, rname, 0.05, q4_open, q4_face),
            "MAVOS_Real_300": run_stopping_rule(sc_ma[m_ma_r], pv_ma[m_ma_r], gf_ma[m_ma_r], act_ma[m_ma_r], GRID_4S, rname, 0.05, q4_open, q4_face),
            "Ditto_Real_24": run_stopping_rule(sc_dr, pv_dr, gf_dr, act_dr, GRID_4S, rname, 0.05, q4_open, q4_face),
        }
        taus_f4 = {
            "MVAD_Fakes_1116": run_stopping_rule(sc_mv[m_mv_f], pv_mv[m_mv_f], gf_mv[m_mv_f], act_mv[m_mv_f], GRID_4S, rname, 0.05, q4_open, q4_face),
            "MAVOS_Fakes_700": run_stopping_rule(sc_ma[m_ma_f], pv_ma[m_ma_f], gf_ma[m_ma_f], act_ma[m_ma_f], GRID_4S, rname, 0.05, q4_open, q4_face),
            "MAVOS_EchoMimic_140": run_stopping_rule(sc_ma[m_ma_echo], pv_ma[m_ma_echo], gf_ma[m_ma_echo], act_ma[m_ma_echo], GRID_4S, rname, 0.05, q4_open, q4_face),
            "MAVOS_MEMO_140": run_stopping_rule(sc_ma[m_ma_memo], pv_ma[m_ma_memo], gf_ma[m_ma_memo], act_ma[m_ma_memo], GRID_4S, rname, 0.05, q4_open, q4_face),
            "Ditto_AllCFG_144": run_stopping_rule(sc_df, pv_df, gf_df, act_df, GRID_4S, rname, 0.05, q4_open, q4_face),
            "Ditto_LowCFG_48": run_stopping_rule(sc_df[m_dit_low], pv_df[m_dit_low], gf_df[m_dit_low], act_df[m_dit_low], GRID_4S, rname, 0.05, q4_open, q4_face),
        }
        s4 = summarize_streaming_metrics(taus_r4, taus_f4, GRID_4S)
        rules_4s[rname] = s4
        rf = s4["anytime_real_fpr_pct"]
        fd = s4["fake_detection_and_delay"]
        print(
            f"{rname:24s} | {rf['MVAD_Real_UGC_500']:5.2f}% {rf['TalkVid_300']:4.2f}% {rf['VGGSound_400']:5.2f}% "
            f"{rf['MAVOS_Real_300']:5.2f}% {rf['Ditto_Real_24']:5.2f}% | "
            f"{fd['MVAD_Fakes_1116']['within_horizon_tpr_pct']:5.1f}%/{str(fd['MVAD_Fakes_1116']['unconditional_delay_sec']['Median']):>4s}s  "
            f"{fd['MAVOS_EchoMimic_140']['within_horizon_tpr_pct']:5.1f}%/{str(fd['MAVOS_EchoMimic_140']['unconditional_delay_sec']['Median']):>4s}s  "
            f"{fd['Ditto_LowCFG_48']['within_horizon_tpr_pct']:5.1f}%/{str(fd['Ditto_LowCFG_48']['unconditional_delay_sec']['Median']):>4s}s",
            flush=True,
        )

    print(
        f"\n>>> [8.0s LAV-DF Long-Horizon Streaming Benchmark (Tested on Held-Out lavdf_real[80:160] + 480 Fakes)]\n"
        f"{'Stopping Rule':30s} | {'Hold80_FPR':>10s} | {'LAV480_TPR':>10s} {'MissRate':>9s} {'CondMedDelay':>13s} {'PostOnsetMed':>13s}",
        flush=True,
    )
    print("-" * 98, flush=True)
    lav8_specs = [
        ("M1_Naive_Repeated",             "M1_Naive_Repeated",     0.0,              0.0),
        ("M2_Ville_EProcess",             "M2_Ville_EProcess",     0.0,              0.0),
        ("M3_Bonferroni_Union",           "M3_Bonferroni_Union",   0.0,              0.0),
        ("M4_PrefixMax_Theorem2",         "M4_PrefixMax_Theorem2", q4_open,          q4_face),
        ("M5_PrefixMax_InDomain_Cal80",   "M4_PrefixMax_Theorem2", q8_lav_orderstat, q8_lav_orderstat),
    ]
    for disp_name, rule_fn, qo8, qf8 in lav8_specs:
        tr8 = {
            "LAVDF_HoldReal_80": run_stopping_rule(
                sc_lav8[lav_test_real80_idx], pv_lav8[lav_test_real80_idx], gf_lav8[lav_test_real80_idx],
                act_lav8[lav_test_real80_idx], GRID_8S, rule_fn, 0.05, qo8, qf8,
            )
        }
        tf8 = {
            "LAVDF_Fakes_480": run_stopping_rule(
                sc_lav8[lav_fake480_idx], pv_lav8[lav_fake480_idx], gf_lav8[lav_fake480_idx],
                act_lav8[lav_fake480_idx], GRID_8S, rule_fn, 0.05, qo8, qf8,
            )
        }
        s8 = summarize_streaming_metrics(tr8, tf8, GRID_8S, lav_onset_sec=lav_onset_480)
        rules_8s[disp_name] = s8
        fd8 = s8["fake_detection_and_delay"]["LAVDF_Fakes_480"]
        cmed = fd8["conditional_delay_detected_sec"]["median"]
        pomed = fd8.get("post_fake_onset_delay_detected_sec", {}).get("median", None)
        print(
            f"{disp_name:30s} | {s8['anytime_real_fpr_pct']['LAVDF_HoldReal_80']:9.2f}% | "
            f"{fd8['within_horizon_tpr_pct']:9.2f}% {fd8['within_horizon_miss_rate_pct']:8.2f}% "
            f"{str(cmed):>12s}s {str(pomed):>12s}s",
            flush=True,
        )

    # Prefix-Max AUROC trajectory progression (`max_{t_m <= t} S_{t_m}` AUROC as t grows!)
    prefix_max_auroc_curve = {
        "MVAD_1616": {
            f"{GRID_4S[m]:.1f}s": round(auc_np(np.max(sc_mv[m_mv_r, : m + 1], axis=1), np.max(sc_mv[m_mv_f, : m + 1], axis=1)), 2)
            for m in range(len(GRID_4S))
        },
        "MAVOS_1000": {
            f"{GRID_4S[m]:.1f}s": round(auc_np(np.max(sc_ma[m_ma_r, : m + 1], axis=1), np.max(sc_ma[m_ma_f, : m + 1], axis=1)), 2)
            for m in range(len(GRID_4S))
        },
        "MAVOS_EchoMimic": {
            f"{GRID_4S[m]:.1f}s": round(auc_np(np.max(sc_ma[m_ma_r, : m + 1], axis=1), np.max(sc_ma[m_ma_echo, : m + 1], axis=1)), 2)
            for m in range(len(GRID_4S))
        },
        "Ditto_AllCFG": {
            f"{GRID_4S[m]:.1f}s": round(auc_np(np.max(sc_dr[:, : m + 1], axis=1), np.max(sc_df[:, : m + 1], axis=1)), 2)
            for m in range(len(GRID_4S))
        },
        "LAVDF_8s_Hold560": {
            f"{GRID_8S[m]:.1f}s": round(
                auc_np(
                    np.array([np.max(sc_lav8[i, : min(m + 1, act_lav8[i])]) for i in lav_test_real80_idx]),
                    np.array([np.max(sc_lav8[i, : min(m + 1, act_lav8[i])]) for i in lav_fake480_idx]),
                ),
                2,
            )
            for m in range(len(GRID_8S))
        },
    }
    print(f"\n[Prefix-Max Trajectory AUROC Curves] {json.dumps(prefix_max_auroc_curve, indent=2)}", flush=True)

    # 5. LAV-DF Zero-Shot 12.5 Hz Temporal Localization
    print("\n>>> Evaluating LAV-DF Zero-Shot 12.5 Hz Causal Temporal Localization...", flush=True)
    loc_report = evaluate_lavdf_zeroshot_localization(stream_ev, pk_lav_cal80_8s, pk_lav_ev640_8s, lav_all_meta)
    print(f"[LAV-DF Zero-Shot Localization] {json.dumps(loc_report, indent=2)}", flush=True)

    # 6. Save Locked Streaming Calibrator Checkpoint (for Gate 2 T2.4 Pre-Lock!) + Full Report JSON
    STREAM_CAL_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "unified_mctf_p2_prefix_max_streaming_v1",
            "base_model_sha256": ckpt_sha,
            "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
            "grid_4s": GRID_4S,
            "grid_8s": GRID_8S,
            "cal_inner_by_t": cal_inner_by_t,
            "q4_open_alpha05": q4_open,
            "q4_face_alpha05": q4_face,
            "q4_global_orderstat_alpha05": q4_global_orderstat,
            "q8_lavdf_orderstat_alpha05": q8_lav_orderstat,
            "split_counts": {
                "N_fit": int(len(idx_fit)),
                "N_val": int(len(idx_val)),
                "N_std": int(len(idx_std)),
                "N_conf_inner": int(len(idx_cnf_inner)),
                "N_stream_cal_4s": int(len(idx_stream_cal)),
                "N_stream_cal_8s_lavdf": 80,
            },
        },
        STREAM_CAL_CKPT,
    )
    stream_ckpt_sha = sha256_file(STREAM_CAL_CKPT)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_locked_ckpt_sha256": ckpt_sha,
        "streaming_calibrator_ckpt": str(STREAM_CAL_CKPT),
        "streaming_calibrator_sha256": stream_ckpt_sha,
        "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
        "split_audit": {
            "N_fit": int(len(idx_fit)),
            "N_val": int(len(idx_val)),
            "N_std": int(len(idx_std)),
            "N_conf_inner": int(len(idx_cnf_inner)),
            "N_stream_cal_4s_t0": int(len(idx_stream_cal)),
            "N_stream_cal_8s_lavdf_t0": 80,
            "pairwise_overlap_count": 0,
            "start_sec_all_streaming_eval_and_cal": 0.0,
        },
        "fitted_prefix_max_thresholds_alpha05": {
            "q4_open": round(q4_open, 5),
            "q4_face": round(q4_face, 5),
            "q4_global_orderstat": round(q4_global_orderstat, 5),
            "q8_lavdf_orderstat": round(q8_lav_orderstat, 5),
        },
        "streaming_4s_benchmark": rules_4s,
        "streaming_8s_lavdf_benchmark": rules_8s,
        "prefix_max_trajectory_auroc_curves": prefix_max_auroc_curve,
        "lavdf_zeroshot_temporal_localization": loc_report,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n=== [PHASE 2 T2.2 COMPLETE] Saved {OUT_JSON} & {STREAM_CAL_CKPT.name} (SHA={stream_ckpt_sha[:16]}, {report['elapsed_min']:.2f} min) ===", flush=True)


if __name__ == "__main__":
    main()

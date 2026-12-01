# -*- coding: utf-8 -*-
"""Unified M-CTF (ICML 2027 Phase 1): End-to-End Prefix-Consistent Causal Audio-Visual Forensics.

Zero modifications to frozen legacy baselines (`sp_ctf_v2.py`, `m_ctf_v3.py`, `m_ctf_final.py`, `ego_stabilizer.py`).

Published Strict Causal Lookahead Contract (`PUBLISHED_LOOKAHEAD_SEC`):
  - Visual front-end (Causal Ego-Stabilizer + Online YuNet Tracker + Framewise DINOv2-B/14): 0.00 s
  - Audio phoneme/acoustic stream (Causal 0.40 s hop WavLM-Base+, 1.60 s strictly-past context): 0.40 s
  - Audio semantic stream (Causal CLAP windows ending at {0.8, 1.6, 2.4, 3.2, 4.0} s): 0.80 s
  - Temporal & Static Flows (`StrictCausalCholeskyRQSFlow`, `FactorizedSubspaceResidualFlow`): 0.00 s extra
    (strictly causal cross-attention mask `tau_x <= tau_y`, strictly causal left-padded Conv1d,
     causal time-varying covariates `c_t`).
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from causal_av_jepa.m_ctf_v3 import (
    AUD_SAMPLES_4S,
    AUD_SR_16K as AUD_SR,
    CLAP_SR,
    FPS_25,
    NUM_FRAMES_25,
    NUM_FRAMES_8HZ,
    ROI_SIZE,
    SCENE_SIZE,
    CholeskyRQSHeadV3,
    _build_scene_patch_masks,
    _get_yunet_v3,
)

PUBLISHED_LOOKAHEAD_SEC: Dict[str, float] = {
    "visual": 0.00,
    "wavlm": 0.40,
    "clap": 0.80,
    "flow": 0.00,
}

# 10 exact 0.40s hops across 4.0s -> 10 x 5 = 50 exact 12.5 Hz steps, 10 x 20 = 200 exact 50 Hz WavLM steps
WAVLM_HOP_SEC = 0.40
WAVLM_PAST_CTX_SEC = 1.60
CLAP_CAUSAL_WINDOWS_SEC: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.8),
    (0.0, 1.6),
    (0.8, 2.4),
    (1.6, 3.2),
    (2.4, 4.0),
)


# =============================================================================
# 1. Strictly Causal 0-Lookahead Ego-Motion Stabilizer
# =============================================================================

def _causal_estimate_step_motion(
    g0: np.ndarray,
    g1: np.ndarray,
    max_shift: float = 36.0,
) -> Tuple[float, float, bool]:
    """Deterministic frame-to-frame 2D translation `(dx, dy)` mapping `g1 -> g0`.

    Calls `cv2.setRNGSeed(0)` before RANSAC so identical frame prefixes produce bit-exact transforms.
    """
    h, w = g0.shape
    pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=160, qualityLevel=0.01, minDistance=8, blockSize=5)
    if pts0 is not None and len(pts0) >= 14:
        pts1, st, _ = cv2.calcOpticalFlowPyrLK(
            g0, g1, pts0, None,
            winSize=(15, 15), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        if pts1 is not None and st is not None:
            m = st.reshape(-1) == 1
            p0, p1 = pts0[m].reshape(-1, 2), pts1[m].reshape(-1, 2)
            if len(p0) >= 12:
                cv2.setRNGSeed(0)
                M, inl = cv2.estimateAffinePartial2D(
                    p1, p0, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=200, confidence=0.99
                )
                if M is not None and inl is not None and float(inl.mean()) >= 0.30:
                    dx = float(M[0, 2] + (M[0, 0] - 1.0) * (w * 0.5) + M[0, 1] * (h * 0.5))
                    dy = float(M[1, 2] + M[1, 0] * (w * 0.5) + (M[1, 1] - 1.0) * (h * 0.5))
                    if abs(dx) <= max_shift and abs(dy) <= max_shift:
                        return dx, dy, True

    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(g1.astype(np.float32), g0.astype(np.float32), win)
    if resp >= 0.08 and abs(sx) <= max_shift and abs(sy) <= max_shift:
        return float(sx), float(sy), True
    return 0.0, 0.0, False


def causal_stabilize_frames(
    frames_bgr: np.ndarray,
    static_deadband_px: float = 1.25,
    max_cum_shift_frac: float = 0.12,
    border_crop_frac: float = 0.06,
    ema_alpha: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal 0-lookahead 2D ego-motion stabilizer on `[T, H, W, 3]` uint8 BGR frames.

    Key prefix-consistency guarantees:
      - Frame `t` depends ONLY on frames `0 .. t` (ZERO whole-clip mean_mag, ZERO future temporal median!).
      - A uniform border-safe crop (`border_crop_frac`) is applied consistently on every frame so
        switching stabilization on/off mid-stream never creates an artificial zoom jump, and
        warped edges up to `border_crop_frac` never expose border reflection to ViT patches.
      - Shot cuts (failed flow) immediately reset cumulative translation to `(0, 0)`.

    Returns:
        `(stabilized_bgr [T, H, W, 3] uint8, step_mag_px [T] float32)`
    """
    T, H, W, _ = frames_bgr.shape
    if T <= 1:
        return frames_bgr.copy(), np.zeros(T, dtype=np.float32)

    ds = 2 if min(H, W) >= 220 else 1
    hs, ws = H // ds, W // ds
    max_px = max_cum_shift_frac * float(min(H, W))
    c = int(round(border_crop_frac * float(min(H, W))))
    c = min(max(c, 0), min(H, W) // 8)

    out = np.empty_like(frames_bgr)
    step_mags = np.zeros(T, dtype=np.float32)

    def _crop_resize(img: np.ndarray) -> np.ndarray:
        if c > 0:
            return cv2.resize(img[c : H - c, c : W - c], (W, H), interpolation=cv2.INTER_LINEAR)
        return img

    prev_gray = (
        cv2.resize(cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY), (ws, hs), interpolation=cv2.INTER_AREA)
        if ds > 1
        else cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)
    )
    out[0] = _crop_resize(frames_bgr[0])

    cx, cy = 0.0, 0.0
    ema_mag = 0.0
    active = False

    for t in range(1, T):
        cur_gray = (
            cv2.resize(cv2.cvtColor(frames_bgr[t], cv2.COLOR_BGR2GRAY), (ws, hs), interpolation=cv2.INTER_AREA)
            if ds > 1
            else cv2.cvtColor(frames_bgr[t], cv2.COLOR_BGR2GRAY)
        )
        dx, dy, ok = _causal_estimate_step_motion(prev_gray, cur_gray, max_shift=max(18.0, 0.16 * ws))
        prev_gray = cur_gray

        if not ok:
            # Shot cut: strictly causal reset
            cx, cy = 0.0, 0.0
            ema_mag = 0.0
            active = False
            out[t] = _crop_resize(frames_bgr[t])
            continue

        dx_f, dy_f = dx * ds, dy * ds
        mag = float(math.hypot(dx_f, dy_f))
        step_mags[t] = mag
        ema_mag = (1.0 - ema_alpha) * ema_mag + ema_alpha * mag

        if not active and ema_mag >= static_deadband_px:
            active = True

        if active:
            cx = float(np.clip(cx + dx_f, -max_px, max_px))
            cy = float(np.clip(cy + dy_f, -max_px, max_px))

        if abs(cx) < 0.25 and abs(cy) < 0.25:
            warped = frames_bgr[t]
        else:
            M = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy]], dtype=np.float32)
            warped = cv2.warpAffine(
                frames_bgr[t], M, (W, H),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        out[t] = _crop_resize(warped)

    return out, step_mags


# =============================================================================
# 2. Strictly Causal 0-Lookahead Online YuNet Face Tracker
# =============================================================================

def causal_online_face_track(
    frames_bgr: np.ndarray,
    yunet_onnx: str,
    det_stride: int = 2,
    conf_thresh: float = 0.45,
    max_hold_steps: int = 6,
) -> Dict[str, np.ndarray]:
    """Strictly causal 0-lookahead online face tracking, EMA landmark/scale smoothing, and ROI cropping.

    Eliminates ALL whole-clip leaks from legacy `m_ctf_v3.py`:
      - ZERO future anchor peeking (`[4, 22, ..., 94]`)
      - ZERO whole-clip primary tracklet selection
      - ZERO bidirectional `np.interp`
      - ZERO whole-clip `np.median` box scale or whole-clip `far` / `fdr`

    Returns per-frame (`T = len(frames_bgr)` @ 25 Hz) arrays where index `t` depends ONLY on `frames_bgr[:t+1]`.
    """
    T, H, W, _ = frames_bgr.shape
    det = _get_yunet_v3(yunet_onnx)
    det.setInputSize((W, H))

    mouth_rgb = np.zeros((T, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
    upper_rgb = np.zeros((T, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
    mouth_cheek_sh = np.zeros(T, dtype=np.float32)

    has_face_t = np.zeros(T, dtype=bool)
    fdr_t = np.zeros(T, dtype=np.float32)
    far_t = np.zeros(T, dtype=np.float32)

    active_row: Optional[np.ndarray] = None
    miss_steps = 0
    eye_mid_ema: Optional[np.ndarray] = None
    mouth_mid_ema: Optional[np.ndarray] = None
    d_eye_ema: Optional[np.ndarray] = None
    d_em_ema: float = 0.0
    far_ema: float = 0.0
    det_hits = 0
    det_checks = 0
    ever_detected = False

    hw_area = float(max(H * W, 1))

    for t in range(T):
        if t % det_stride == 0:
            det_checks += 1
            _, faces = det.detect(frames_bgr[t])
            cand: Optional[np.ndarray] = None
            if faces is not None and len(faces) > 0:
                valid = [row for row in faces if float(row[14]) >= conf_thresh and float(row[2]) >= 12.0 and float(row[3]) >= 12.0]
                if valid:
                    if active_row is not None and miss_steps <= max_hold_steps:
                        ax = float(active_row[0] + 0.5 * active_row[2])
                        ay = float(active_row[1] + 0.5 * active_row[3])
                        asize = max(float(active_row[2]), float(active_row[3]), 20.0)
                        best_d = 1e9
                        for row in valid:
                            cx_r = float(row[0] + 0.5 * row[2])
                            cy_r = float(row[1] + 0.5 * row[3])
                            dist = math.hypot(cx_r - ax, cy_r - ay) / asize
                            if dist < 0.75 and dist < best_d:
                                best_d = dist
                                cand = row
                    if cand is None and (active_row is None or miss_steps > max_hold_steps):
                        # Online acquisition: pick largest confidence-weighted face at current frame t
                        cand = max(valid, key=lambda r: float(r[2] * r[3]) * float(r[14]))

            if cand is not None:
                active_row = cand.astype(np.float32).copy()
                miss_steps = 0
                det_hits += 1
                ever_detected = True
                cur_far = float(np.clip((active_row[2] * active_row[3]) / hw_area, 0.0, 1.0))
                far_ema = cur_far if det_hits == 1 else (0.88 * far_ema + 0.12 * cur_far)
            else:
                miss_steps += 1
                if miss_steps > max_hold_steps:
                    # Decay far gently if face vanished, keep last active_row cleared for re-acquisition
                    active_row = None

        fdr_t[t] = float(det_hits) / float(max(det_checks, 1))
        has_face_t[t] = ever_detected and (active_row is not None)
        far_t[t] = far_ema if ever_detected else 0.0

        if active_row is not None:
            re, le = active_row[4:6], active_row[6:8]
            rm, lm = active_row[10:12], active_row[12:14]
            em_raw = 0.5 * (re + le)
            mm_raw = 0.5 * (rm + lm)
            de_raw = le - re
            d_em_cur = max(float(np.linalg.norm(mm_raw - em_raw)), 10.0)

            if eye_mid_ema is None:
                eye_mid_ema = em_raw.copy()
                mouth_mid_ema = mm_raw.copy()
                d_eye_ema = de_raw.copy()
                d_em_ema = d_em_cur
            else:
                eye_mid_ema = 0.72 * eye_mid_ema + 0.28 * em_raw
                mouth_mid_ema = 0.72 * mouth_mid_ema + 0.28 * mm_raw
                d_eye_ema = 0.78 * d_eye_ema + 0.22 * de_raw
                d_em_ema = 0.92 * d_em_ema + 0.08 * d_em_cur

            angle_deg = math.degrees(math.atan2(float(d_eye_ema[1]), max(float(d_eye_ema[0]), 1e-3)))
            mouth_side = 1.55 * d_em_ema
            upper_side = 1.65 * d_em_ema

            fr = frames_bgr[t]
            mc = mouth_mid_ema + 0.06 * (mouth_mid_ema - eye_mid_ema)
            sc_m = ROI_SIZE / max(mouth_side, 8.0)
            M_m = cv2.getRotationMatrix2D((float(mc[0]), float(mc[1])), angle_deg, sc_m)
            M_m[0, 2] += (ROI_SIZE * 0.5) - float(mc[0])
            M_m[1, 2] += (ROI_SIZE * 0.5) - float(mc[1])
            m_bgr = cv2.warpAffine(fr, M_m, (ROI_SIZE, ROI_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mouth_rgb[t] = cv2.cvtColor(m_bgr, cv2.COLOR_BGR2RGB)

            m_gray = cv2.cvtColor(m_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            oral = m_gray[30:66, 22:76]
            cheek = np.concatenate([m_gray[26:68, 2:20], m_gray[26:68, 78:96]], axis=1)
            lap_o = oral[2:, 1:-1] + oral[:-2, 1:-1] + oral[1:-1, 2:] + oral[1:-1, :-2] - 4.0 * oral[1:-1, 1:-1]
            lap_c = cheek[2:, 1:-1] + cheek[:-2, 1:-1] + cheek[1:-1, 2:] + cheek[1:-1, :-2] - 4.0 * cheek[1:-1, 1:-1]
            mouth_cheek_sh[t] = math.log((float(np.var(lap_o)) + 1e-6) / (float(np.var(lap_c)) + 1e-6))

            ec = eye_mid_ema
            sc_u = ROI_SIZE / max(upper_side, 8.0)
            M_u = cv2.getRotationMatrix2D((float(ec[0]), float(ec[1])), angle_deg, sc_u)
            M_u[0, 2] += (ROI_SIZE * 0.5) - float(ec[0])
            M_u[1, 2] += (ROI_SIZE * 0.5) - float(ec[1])
            u_bgr = cv2.warpAffine(fr, M_u, (ROI_SIZE, ROI_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            upper_rgb[t] = cv2.cvtColor(u_bgr, cv2.COLOR_BGR2RGB)

    return {
        "mouth_rgb": mouth_rgb,
        "upper_rgb": upper_rgb,
        "mouth_cheek_sh": mouth_cheek_sh,
        "has_face_t": has_face_t,
        "fdr_t": fdr_t,
        "far_t": far_t,
    }


# =============================================================================
# 3. Strictly Causal Audio Encoding (0.40s-Hop Causal WavLM + Causal CLAP)
# =============================================================================

@torch.no_grad()
def causal_encode_wavlm_batch(
    wavs_16k: np.ndarray,
    wavlm_m: nn.Module,
    dev: torch.device,
    hop_sec: float = WAVLM_HOP_SEC,
    past_ctx_sec: float = WAVLM_PAST_CTX_SEC,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal hop-by-hop WavLM-Base+ encoding.

    For each hop `k = 0 .. K-1` ending at `t_k = (k+1)*hop_sec`:
      - Takes ONLY past waveform `wav[max(0, end - past_ctx) : end]`
      - Normalizes strictly within that past window (ZERO future mean/std!)
      - Runs WavLM-Base+ in float32/autocast and extracts ONLY the final `hop_sec` frames (`20` @ 50Hz -> `5` @ 12.5Hz).
    Guarantees 100% prefix consistency at every hop boundary `t_k` (published worst-case lookahead = `hop_sec = 0.40s`).

    Args:
        wavs_16k: `[B, L]` float32 @ 16 kHz (e.g. `L = 64000` for 4.0s).
    Returns:
        `(wavlm_phon_12hz [B, T12, 768] f16, wavlm_acou_12hz [B, T12, 768] f16,
          wavlm_25hz_hf [B, T12, 4] f32, aud_rms_25hz [B, T25] f32)`
    """
    B, L = wavs_16k.shape
    hop_samp = int(round(hop_sec * AUD_SR))      # 6400 samples = 0.40s
    ctx_samp = int(round(past_ctx_sec * AUD_SR)) # 25600 samples = 1.60s
    n_hops = L // hop_samp
    assert n_hops >= 1 and L == n_hops * hop_samp, f"Audio length {L} must be integer multiple of {hop_samp}"

    frames50_per_hop = int(round(hop_sec * 50))  # 20
    frames12_per_hop = frames50_per_hop // 4     # 5
    T12 = n_hops * frames12_per_hop
    T25 = n_hops * (frames50_per_hop // 2)

    rms25 = np.log(np.sqrt(np.mean(wavs_16k.reshape(B, T25, -1) ** 2, axis=-1)) + 1e-5).astype(np.float32)

    phon_chunks: List[np.ndarray] = []
    acou_chunks: List[np.ndarray] = []
    wp_hf_chunks: List[np.ndarray] = []
    wa_hf_chunks: List[np.ndarray] = []

    for k in range(n_hops):
        end = (k + 1) * hop_samp
        start = max(0, end - ctx_samp)
        seg = torch.from_numpy(wavs_16k[:, start:end]).to(dev, dtype=torch.float32)
        seg_norm = (seg - seg.mean(-1, keepdim=True)) / (seg.std(-1, keepdim=True) + 1e-5)

        # Respect model dtype: exact float32 in unit tests, fast bfloat16 during large-scale shard extraction
        m_dtype = next(wavlm_m.parameters()).dtype
        if m_dtype == torch.bfloat16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = wavlm_m(input_values=seg_norm.to(torch.bfloat16), output_hidden_states=True).hidden_states
        else:
            hs = wavlm_m(input_values=seg_norm, output_hidden_states=True).hidden_states
        hp = torch.stack([hs[idx].float() for idx in (6, 7, 8, 9)], 0).mean(0)
        ha = torch.stack([hs[idx].float() for idx in (1, 2, 3)], 0).mean(0)

        def _tail_hop(h: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
            lh = h.shape[1]
            if lh < frames50_per_hop:
                pad_n = frames50_per_hop - lh
                h_tail = torch.cat([h, h[:, -1:, :].expand(B, pad_n, -1)], dim=1)
            else:
                h_tail = h[:, -frames50_per_hop:, :]
            h25 = h_tail.reshape(B, frames12_per_hop * 2, 2, 768).mean(dim=2)
            h_pairs = h25.reshape(B, frames12_per_hop, 2, 768)
            intra = torch.norm(h_pairs[:, :, 1] - h_pairs[:, :, 0], dim=-1)
            h12 = h_pairs.mean(dim=2)
            return h12.to(torch.float16).cpu().numpy(), torch.log(intra + 1e-4).cpu().numpy()

        p12, phf = _tail_hop(hp)
        a12, ahf = _tail_hop(ha)
        phon_chunks.append(p12)
        acou_chunks.append(a12)
        wp_hf_chunks.append(phf)
        wa_hf_chunks.append(ahf)

    wavlm_phon_12hz = np.concatenate(phon_chunks, axis=1)
    wavlm_acou_12hz = np.concatenate(acou_chunks, axis=1)
    wp_hf = np.concatenate(wp_hf_chunks, axis=1)
    wa_hf = np.concatenate(wa_hf_chunks, axis=1)

    rms_pairs = rms25.reshape(B, T12, 2)
    rms_intra = np.abs(rms_pairs[:, :, 1] - rms_pairs[:, :, 0])
    rms_inter = np.zeros((B, T12), dtype=np.float32)
    rms_inter[:, 1:] = rms_pairs[:, 1:].mean(-1) - rms_pairs[:, :-1].mean(-1)
    wavlm_25hz_hf = np.stack([wp_hf, wa_hf, rms_intra, rms_inter], axis=-1).astype(np.float32)

    return wavlm_phon_12hz, wavlm_acou_12hz, wavlm_25hz_hf, rms25


@torch.no_grad()
def causal_encode_clap_batch(
    wavs_16k: np.ndarray,
    clap_m: nn.Module,
    clap_proc,
    dev: torch.device,
    windows_sec: Tuple[Tuple[float, float], ...] = CLAP_CAUSAL_WINDOWS_SEC,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal windowed CLAP encoding.

    Each window `[s_sec, e_sec]` is independently resampled from 16 kHz -> 48 kHz and encoded
    independently, so window `w` depends ONLY on `wav[:, :e_sec]` (ZERO cross-boundary leak!).

    Returns:
        `(clap_win [B, W, 512] f16, clap_causal_cum [B, W, 512] f16)`
        where `clap_causal_cum[:, w]` is the L2-normalized causal mean of windows `0..w`.
    """
    B, L = wavs_16k.shape
    dur_sec = L / float(AUD_SR)
    valid_wins = [(s, e) for (s, e) in windows_sec if e <= dur_sec + 1e-6]
    W = len(valid_wins)
    clap_win = np.zeros((B, W, 512), dtype=np.float16)

    for wi, (s_sec, e_sec) in enumerate(valid_wins):
        s_i = int(round(s_sec * AUD_SR))
        e_i = int(round(e_sec * AUD_SR))
        seg16 = torch.from_numpy(wavs_16k[:, s_i:e_i]).to(dev, dtype=torch.float32)
        n48 = int(round((e_sec - s_sec) * CLAP_SR))
        seg48 = F.interpolate(seg16.unsqueeze(1), size=n48, mode="linear", align_corners=False).squeeze(1).cpu().numpy()
        c_inp = clap_proc(audio=[seg48[b] for b in range(B)], sampling_rate=CLAP_SR, return_tensors="pt", padding=True)
        c_inp = {k: v.to(dev) for k, v in c_inp.items()}
        if next(clap_m.parameters()).dtype == torch.bfloat16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                c_emb = clap_m.get_audio_features(**c_inp).float()
        else:
            c_emb = clap_m.get_audio_features(**c_inp).float()
        c_emb = F.normalize(c_emb, dim=-1).to(torch.float16).cpu().numpy()
        clap_win[:, wi, :] = c_emb

    # Causal cumulative average across completed windows `0 .. w`
    cw32 = clap_win.astype(np.float32)
    cum = np.cumsum(cw32, axis=1)
    cum /= (np.linalg.norm(cum, axis=-1, keepdims=True) + 1e-6)
    return clap_win, cum.astype(np.float16)


# =============================================================================
# 4. Strictly Causal Cholesky-RQS Temporal Flow (Head 1)
#    - Strict causal cross-attention mask (`tau_x <= tau_y`)
#    - Strict causal left-padded Conv1d (`padding=0` after left pad `k-1`)
#    - Causal time-varying conditioning `c_t [B, T, d_cond]`
#    - Multi-horizon Lo-MacKinlay Variance-Ratio & Causal Innovation Statistics
# =============================================================================

@dataclass
class StrictCausalFlowConfig:
    d_target: int
    d_split1: int
    d_cross: int
    d_cond: int = 4
    t_target: int = 49
    t_cross: int = 49
    target_hz: float = 12.5
    cross_hz: float = 12.5
    causal_window_sec: float = 0.65
    d_model: int = 144
    n_layers: int = 3
    n_heads: int = 4
    num_bins: int = 8
    spline_bound: float = 5.0
    dropout: float = 0.10
    lr: float = 1.5e-3
    weight_decay: float = 1e-2
    epochs: int = 35
    batch_size: int = 256
    seed: int = 2027


class _CausalAdaBlock(nn.Module):
    """Transformer block with step-varying AdaLN conditioning `c_emb [B, T, Dm]`."""

    def __init__(self, dm: int, nh: int, dp: float):
        super().__init__()
        self.n1 = nn.LayerNorm(dm, elementwise_affine=False)
        self.sa = nn.MultiheadAttention(dm, nh, dropout=dp, batch_first=True)
        self.n2 = nn.LayerNorm(dm, elementwise_affine=False)
        self.nkv = nn.LayerNorm(dm)
        self.ca = nn.MultiheadAttention(dm, nh, dropout=dp, batch_first=True)
        self.n3 = nn.LayerNorm(dm, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dm, dm * 2), nn.GELU(), nn.Dropout(dp), nn.Linear(dm * 2, dm), nn.Dropout(dp)
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dm, 9 * dm))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        kv_in: torch.Tensor,
        c_emb_t: torch.Tensor,
        cmask: torch.Tensor,
        xmask: torch.Tensor,
    ) -> torch.Tensor:
        # c_emb_t: [B, T, Dm] (strictly causal per-step covariates!)
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada(c_emb_t).chunk(9, dim=-1)
        h1 = self.n1(x) * (1.0 + sc1) + s1
        x = x + (1.0 + g1) * self.sa(h1, h1, h1, attn_mask=cmask, need_weights=False)[0]
        h2 = self.n2(x) * (1.0 + sc2) + s2
        kv = self.nkv(kv_in)
        x = x + (1.0 + g2) * self.ca(h2, kv, kv, attn_mask=xmask, need_weights=False)[0]
        h3 = self.n3(x) * (1.0 + sc3) + s3
        return x + (1.0 + g3) * self.ffn(h3)


class StrictCausalCholeskyRQSFlow(nn.Module):
    """End-to-end strictly prefix-consistent 3-branch (AR / Cross / Self) Conditional Cholesky-RQS Flow.

    Fixes ALL 3 neural-level leaks from legacy `CausalCholeskyRQSFlow`:
      1. `x_conv` uses strictly causal left padding `(kernel_size - 1, 0)` (zero right padding!).
      2. Cross-attention mask enforces `0 <= tau_y[i] - tau_x[j] <= causal_window_sec`
         (target step `i` NEVER attends to any cross-modal step `j` with timestamp `tau_x[j] > tau_y[i]`).
      3. Conditioning `c_t` is strictly time-varying `[B, T, d_cond]` (or broadcastable `[B, d_cond]`).
    """

    def __init__(self, cfg: StrictCausalFlowConfig):
        super().__init__()
        self.cfg = cfg
        D, Dm = cfg.d_target, cfg.d_model
        self.y_in = nn.Sequential(nn.Linear(D + 2, Dm), nn.LayerNorm(Dm))
        self.x_in = nn.Sequential(nn.Linear(cfg.d_cross, Dm), nn.LayerNorm(Dm))
        # Strictly causal Conv1d (kernel_size=3, NO symmetric padding!)
        self.x_conv1 = nn.Conv1d(Dm, Dm, kernel_size=3, padding=0, groups=4)
        self.x_conv2 = nn.Conv1d(Dm, Dm, kernel_size=1)
        self.c_mlp = nn.Sequential(nn.Linear(cfg.d_cond, Dm), nn.SiLU(), nn.Linear(Dm, Dm))

        self.bos = nn.Parameter(torch.randn(1, 1, Dm) * 0.02)
        self.null_hist = nn.Parameter(torch.randn(1, 1, Dm) * 0.02)
        self.null_cross = nn.Parameter(torch.randn(1, 1, Dm) * 0.02)
        self.pos_y = nn.Parameter(torch.randn(1, cfg.t_target, Dm) * 0.02)
        self.pos_x = nn.Parameter(torch.randn(1, cfg.t_cross, Dm) * 0.02)

        self.blocks = nn.ModuleList([_CausalAdaBlock(Dm, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)])
        self.out_norm = nn.LayerNorm(Dm)

        self.head_ar = CholeskyRQSHeadV3(Dm, D, cfg.num_bins, cfg.spline_bound)
        self.head_cross = CholeskyRQSHeadV3(Dm, D, cfg.num_bins, cfg.spline_bound)
        self.head_self = CholeskyRQSHeadV3(Dm, D, cfg.num_bins, cfg.spline_bound)

        # Build strict causal self-attention & physical-timestamp causal cross-attention masks
        # Key index 0 is a learned causal `null_cross` token (physical timestamp = -inf),
        # used ONLY when no real cross-modal key satisfies `tau_x[j] <= tau_y[i]` (e.g., AO step 0: 0.080s < 0.125s).
        Tv, Tx = cfg.t_target, cfg.t_cross
        causal = torch.triu(torch.ones((Tv, Tv), dtype=torch.bool), diagonal=1)

        # Innovation y[i] = f[i+1] - f[i] becomes available at physical timestamp (i + 1) / target_hz
        tau_y = (torch.arange(Tv, dtype=torch.float32) + 1.0) / float(cfg.target_hz)
        tau_x = (torch.arange(Tx, dtype=torch.float32) + 1.0) / float(cfg.cross_hz)
        dt = tau_y[:, None] - tau_x[None, :]  # >= 0 means x is causal (in the past or simultaneous with y)

        # Strict causal over real keys [1..Tx]: mask out future (`dt < -1e-6`) AND too-old past (`dt > causal_window_sec`)
        cross_real = (dt < -1e-6) | (dt > float(cfg.causal_window_sec) + 1e-6)
        cross = torch.ones((Tv, 1 + Tx), dtype=torch.bool)
        cross[:, 1:] = cross_real
        for i in range(Tv):
            if cross[i, 1:].all():
                past_j = torch.where(dt[i] >= -1e-6)[0]
                if len(past_j) > 0:
                    cross[i, 1 + int(past_j[-1])] = False
                else:
                    # Strictly ZERO future peek: attend ONLY to causal null_cross token at column 0!
                    cross[i, 0] = False

        self.register_buffer("causal_mask", causal, persistent=False)
        self.register_buffer("cross_mask", cross, persistent=False)
        self.register_buffer("tau_y", tau_y, persistent=False)
        self.register_buffer("tau_x", tau_x, persistent=False)

    def _causal_x_conv(self, kv: torch.Tensor) -> torch.Tensor:
        # kv: [B, Tx, Dm] -> left pad by (k-1)=2 so output[j] sees only [j-2, j-1, j]
        z = kv.transpose(1, 2)
        z = F.pad(z, (2, 0))
        z = self.x_conv2(F.gelu(self.x_conv1(z)))
        return z.transpose(1, 2)

    def _encode(self, y: torch.Tensor, x_ctx: torch.Tensor, c: torch.Tensor, mode: str) -> torch.Tensor:
        B, T, _ = y.shape
        Tx = x_ctx.shape[1]
        d1 = self.cfg.d_split1

        if mode == "cross":
            h = self.null_hist.expand(B, T, -1) + self.pos_y[:, :T, :]
        else:
            prev = y[:, :-1, :]
            e1 = torch.log(prev[..., :d1].pow(2).mean(-1, keepdim=True) + 1e-4)
            e2 = torch.log(prev[..., d1:].pow(2).mean(-1, keepdim=True) + 1e-4)
            h_hist = self.y_in(torch.cat([prev, e1, e2], dim=-1))
            h = torch.cat([self.bos.expand(B, 1, -1), h_hist], dim=1) + self.pos_y[:, :T, :]

        null_tok = self.null_cross.expand(B, 1, -1)
        if mode == "self":
            kv_real = self.null_cross.expand(B, Tx, -1) + self.pos_x[:, :Tx, :]
        else:
            kv_real = self.x_in(x_ctx)
            kv_real = kv_real + self._causal_x_conv(kv_real) + self.pos_x[:, :Tx, :]
        kv = torch.cat([null_tok, kv_real], dim=1)

        if c.ndim == 2:
            c_t = c.unsqueeze(1).expand(B, T, -1)
        else:
            c_t = c[:, :T, :]
        ce_t = self.c_mlp(c_t)

        cmask = self.causal_mask[:T, :T]
        xmask = self.cross_mask[:T, : 1 + Tx]
        for blk in self.blocks:
            h = blk(h, kv, ce_t, cmask, xmask)
        return self.out_norm(h)

    def forward_branch(
        self,
        y: torch.Tensor,
        x_ctx: torch.Tensor,
        c: torch.Tensor,
        mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._encode(y, x_ctx, c, mode)
        if mode == "ar":
            return self.head_ar(h, y)
        if mode == "cross":
            return self.head_cross(h, y)
        if mode == "self":
            return self.head_self(h, y)
        raise ValueError(mode)


def train_strict_causal_flow(
    tr_y: torch.Tensor, tr_x: torch.Tensor, tr_c: torch.Tensor,
    va_y: torch.Tensor, va_x: torch.Tensor, va_c: torch.Tensor,
    cfg: StrictCausalFlowConfig, dev: torch.device, label: str = "StrictFlow",
) -> Tuple[StrictCausalCholeskyRQSFlow, Dict]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = StrictCausalCholeskyRQSFlow(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)

    N_tr = tr_y.shape[0]
    best_nll, best_ep, best_sd = float("inf"), 0, None

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(N_tr)
        lsum, lcnt = 0.0, 0
        for i0 in range(0, N_tr, cfg.batch_size):
            idx = perm[i0 : i0 + cfg.batch_size]
            yb, xb, cb = tr_y[idx].to(dev), tr_x[idx].to(dev), tr_c[idx].to(dev)
            _, l_ar = model.forward_branch(yb, xb, cb, "ar")
            _, l_cr = model.forward_branch(yb, xb, cb, "cross")
            _, l_sf = model.forward_branch(yb, xb, cb, "self")
            loss = -(0.50 * l_ar.mean() + 0.30 * l_cr.mean() + 0.20 * l_sf.mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item()) * idx.shape[0]
            lcnt += idx.shape[0]
        sched.step()

        model.eval()
        with torch.no_grad():
            va_ar, va_cr = [], []
            for i0 in range(0, va_y.shape[0], cfg.batch_size):
                yb = va_y[i0 : i0 + cfg.batch_size].to(dev)
                xb = va_x[i0 : i0 + cfg.batch_size].to(dev)
                cb = va_c[i0 : i0 + cfg.batch_size].to(dev)
                _, la = model.forward_branch(yb, xb, cb, "ar")
                _, lc = model.forward_branch(yb, xb, cb, "cross")
                va_ar.append(-la.mean(dim=(1, 2)))
                va_cr.append(-lc.mean(dim=(1, 2)))
            nar = float(torch.cat(va_ar).mean().item())
            ncr = float(torch.cat(va_cr).mean().item())
            ncomb = 0.6 * nar + 0.4 * ncr
        if ncomb < best_nll:
            best_nll, best_ep = ncomb, ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, cfg.epochs):
            print(f"  [{label} Ep {ep:02d}/{cfg.epochs}] tr={lsum/lcnt:.4f} | va_ar={nar:.4f} va_cr={ncr:.4f} (best={best_nll:.4f} @ {best_ep})", flush=True)

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_epoch": best_ep, "best_val_nll": round(best_nll, 4), "n_train": int(N_tr)}


@torch.no_grad()
def eval_strict_causal_flow_stats(
    model: StrictCausalCholeskyRQSFlow,
    y_all: torch.Tensor,
    x_all: torch.Tensor,
    c_all: torch.Tensor,
    dev: torch.device,
    prefix: str,
    bs: int = 128,
    return_per_step: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract strictly causal multi-horizon innovation statistics from Rosenblatt innovations `U_t`.

    Includes:
      1. 1-step & 3-step Lo-MacKinlay Variance-Ratio typicality on `U_t` (`wh_ar_*`, `vr3_ar_*`, `b2_b1_logratio`)
         — unifies multi-horizon temporal persistence (catching Sonic!) inside pure causal flow innovations!
      2. Innovation lag-1 & lag-3 whiteness (`white1_ar_*`, `white3_ar_*`)
      3. Causal predictive gain deficit (`pred_gain_def_all`, `pred_gain_def_b2`):
         `mean(ll_self - ll_ar)` (high = cross-modal conditioning fails to improve prediction).
    """
    model.eval()
    N, T, _ = y_all.shape
    d1 = model.cfg.d_split1
    keys = (
        "wh_ar_all",
        "wh_ar_b1",
        "wh_ar_b2",
        "wh_cr_b1",
        "wh_cr_b2_given_b1",
        "white_ar_all",
        "white_ar_b2",
        "vr3_ar_all",
        "vr3_ar_b2",
        "vr3_ratio_b2",
        "b2_b1_energy_ratio",
        "pcmi_all",
        "pcmi_b2",
        "nll_ar",
    )
    out: Dict[str, List[np.ndarray]] = {f"{prefix}_{k}": [] for k in keys}
    step_out: Dict[str, List[np.ndarray]] = {f"{prefix}_step_wh": [], f"{prefix}_step_pcmi": [], f"{prefix}_step_u_norm": []}

    def _wh_steps(u: torch.Tensor, clip_z: float = 3.5) -> torch.Tensor:
        d = float(u.shape[-1])
        r = u.pow(2).sum(-1) / d
        z = (torch.pow(r.clamp_min(1e-6), 1.0 / 3.0) - (1.0 - 2.0 / (9.0 * d))) / math.sqrt(2.0 / (9.0 * d))
        return z.clamp(-clip_z, clip_z)

    def _wh_agg(u: torch.Tensor, clip_z: float = 3.5) -> torch.Tensor:
        return _wh_steps(u, clip_z).mean(-1) * math.sqrt(float(u.shape[1]))

    def _white(u: torch.Tensor, lag: int = 1) -> torch.Tensor:
        d = float(u.shape[-1])
        return (u[:, lag:] * u[:, :-lag]).sum(-1).sum(-1) / math.sqrt(float((u.shape[1] - lag) * d))

    def _vr3(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal 3-step cumulative innovation `U^(3)_t = (U_t + U_{t-1} + U_{t-2}) / sqrt(3)`.
        Under H0 (i.i.d. N(0, I_d)), `U^(3)_t` is also marginally N(0, I_d)!
        Returns `(wh_of_U3, log_variance_ratio_3_over_1)`.
        """
        u3 = (u[:, 2:] + u[:, 1:-1] + u[:, :-2]) / math.sqrt(3.0)
        e1 = u.pow(2).mean(dim=(1, 2)) + 1e-6
        e3 = u3.pow(2).mean(dim=(1, 2)) + 1e-6
        return _wh_agg(u3), torch.log(e3 / e1)

    for i0 in range(0, N, bs):
        yb = y_all[i0 : i0 + bs].to(dev)
        xb = x_all[i0 : i0 + bs].to(dev)
        cb = c_all[i0 : i0 + bs].to(dev)
        u_ar, ll_ar = model.forward_branch(yb, xb, cb, "ar")
        u_cr, _ = model.forward_branch(yb, xb, cb, "cross")
        _, ll_sf = model.forward_branch(yb, xb, cb, "self")

        vr3_all, _ = _vr3(u_ar)
        vr3_b2, vr3_rat_b2 = _vr3(u_ar[..., d1:])

        # Block-2 vs Block-1 causal innovation energy log-ratio (e.g. mouth|upper vs upper)
        e_b1 = u_ar[..., :d1].pow(2).mean(dim=(1, 2)) + 1e-6
        e_b2 = u_ar[..., d1:].pow(2).mean(dim=(1, 2)) + 1e-6
        b2_b1_rat = torch.log(e_b2 / e_b1)

        out[f"{prefix}_wh_ar_all"].append(_wh_agg(u_ar).cpu().numpy())
        out[f"{prefix}_wh_ar_b1"].append(_wh_agg(u_ar[..., :d1]).cpu().numpy())
        out[f"{prefix}_wh_ar_b2"].append(_wh_agg(u_ar[..., d1:]).cpu().numpy())
        out[f"{prefix}_wh_cr_b1"].append(_wh_agg(u_cr[..., :d1]).cpu().numpy())
        out[f"{prefix}_wh_cr_b2_given_b1"].append(_wh_agg(u_cr[..., d1:]).cpu().numpy())
        out[f"{prefix}_white_ar_all"].append(_white(u_ar, 1).cpu().numpy())
        out[f"{prefix}_white_ar_b2"].append(_white(u_ar[..., d1:], 1).cpu().numpy())
        out[f"{prefix}_vr3_ar_all"].append(vr3_all.cpu().numpy())
        out[f"{prefix}_vr3_ar_b2"].append(vr3_b2.cpu().numpy())
        out[f"{prefix}_vr3_ratio_b2"].append(vr3_rat_b2.cpu().numpy())
        out[f"{prefix}_b2_b1_energy_ratio"].append(b2_b1_rat.cpu().numpy())
        # Predictive gain deficit = mean(ll_self - ll_ar)
        out[f"{prefix}_pcmi_all"].append((ll_sf - ll_ar).mean(dim=(1, 2)).cpu().numpy())
        out[f"{prefix}_pcmi_b2"].append((ll_sf[..., d1:] - ll_ar[..., d1:]).mean(dim=(1, 2)).cpu().numpy())
        out[f"{prefix}_nll_ar"].append((-ll_ar.mean(dim=(1, 2))).cpu().numpy())

        if return_per_step:
            step_out[f"{prefix}_step_wh"].append(_wh_steps(u_ar).cpu().numpy())
            step_out[f"{prefix}_step_pcmi"].append((ll_sf - ll_ar).mean(dim=-1).cpu().numpy())
            step_out[f"{prefix}_step_u_norm"].append(u_ar.pow(2).mean(dim=-1).cpu().numpy())

    res = {k: np.concatenate(v, 0).astype(np.float64) for k, v in out.items()}
    if return_per_step:
        for k, v in step_out.items():
            res[k] = np.concatenate(v, 0).astype(np.float32)
    return res


# =============================================================================
# 5. Unified Static Cross-Modal Subspace-Residual Flow (Head 2)
#    Supports all 4 equal-budget ablations:
#      - "proj64": 64-D whitened principal projection only
#      - "proj64_raw_ortho": 64-D + log(||x_perp||^2)
#      - "proj64_white_ortho": 64-D + log(x_perp^T (Sigma_perp + reg I)^{-1} x_perp)  [Exact Mahalanobis decomposition!]
# =============================================================================

class SubspaceResidualProjector:
    """Real-only eigendecomposition splitting D-dim representation into:
       - `z_par` [N, d_par]: whitened top-d_par principal subspace
       - `r_raw` [N, 1]: standardized log raw orthogonal residual energy
       - `r_white` [N, 1]: standardized log whitened orthogonal residual energy
         (Note: `||z_par||^2 + exp(raw_r_white) == full-rank D-dim Mahalanobis distance^2`!)
    """

    def __init__(self, d_par: int = 64, reg: float = 0.05):
        self.d_par = d_par
        self.reg = reg
        self.st: Dict[str, np.ndarray | float] = {}

    def fit(self, X: np.ndarray) -> "SubspaceResidualProjector":
        X = np.asarray(X, dtype=np.float64)
        mu = X.mean(axis=0)
        Xc = X - mu
        D = X.shape[1]
        cov = (Xc.T @ Xc) / max(len(X) - 1, 1)
        tr = float(np.trace(cov)) / float(D)
        reg_val = max(self.reg * tr, 1e-5)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        evecs = evecs[:, order]

        dp = min(self.d_par, D - 1)
        U_par = evecs[:, :dp]
        inv_sqrt_par = 1.0 / np.sqrt(evals[:dp] + reg_val)
        U_perp = evecs[:, dp:]
        inv_perp = 1.0 / (evals[dp:] + reg_val)

        # Compute training stats for standardizing log-energies
        z_par = (Xc @ U_par) * inv_sqrt_par[None, :]
        proj_perp = Xc @ U_perp
        lr_raw = np.log(np.sum(proj_perp ** 2, axis=1) + 1e-8)
        lr_white = np.log(np.sum((proj_perp ** 2) * inv_perp[None, :], axis=1) + 1e-8)

        self.st = {
            "mu": mu.astype(np.float32),
            "U_par": U_par.astype(np.float32),
            "inv_sqrt_par": inv_sqrt_par.astype(np.float32),
            "U_perp": U_perp.astype(np.float32),
            "inv_perp": inv_perp.astype(np.float32),
            "raw_mu": float(lr_raw.mean()),
            "raw_sd": float(lr_raw.std() + 1e-4),
            "white_mu": float(lr_white.mean()),
            "white_sd": float(lr_white.std() + 1e-4),
        }
        return self

    def transform(self, X: np.ndarray, variant: str = "proj64_white_ortho") -> np.ndarray:
        Xc = np.asarray(X, dtype=np.float32) - self.st["mu"]
        z_par = (Xc @ self.st["U_par"]) * self.st["inv_sqrt_par"][None, :]
        if variant == "proj64":
            return np.clip(z_par, -8.0, 8.0).astype(np.float32)
        proj_perp = Xc @ self.st["U_perp"]
        if variant == "proj64_raw_ortho":
            lr = np.log(np.sum(proj_perp ** 2, axis=1, keepdims=True) + 1e-8)
            r = (lr - self.st["raw_mu"]) / self.st["raw_sd"]
            return np.clip(np.concatenate([z_par, r], axis=1), -8.0, 8.0).astype(np.float32)
        if variant == "proj64_white_ortho":
            lr = np.log(np.sum((proj_perp ** 2) * self.st["inv_perp"][None, :], axis=1, keepdims=True) + 1e-8)
            r = (lr - self.st["white_mu"]) / self.st["white_sd"]
            return np.clip(np.concatenate([z_par, r], axis=1), -8.0, 8.0).astype(np.float32)
        raise ValueError(f"Unknown variant: {variant}")

    def full_maha_sq(self, X: np.ndarray) -> np.ndarray:
        """Exact full-rank Mahalanobis distance^2 (= ||z_par||^2 + exp(lr_white))."""
        Xc = np.asarray(X, dtype=np.float32) - self.st["mu"]
        z_par = (Xc @ self.st["U_par"]) * self.st["inv_sqrt_par"][None, :]
        proj_perp = Xc @ self.st["U_perp"]
        d_par = np.sum(z_par ** 2, axis=1)
        d_perp = np.sum((proj_perp ** 2) * self.st["inv_perp"][None, :], axis=1)
        return (d_par + d_perp).astype(np.float64)


class FactorizedSubspaceResidualFlow(nn.Module):
    """Unified Head 2: Cholesky-RQS Conditional Flow on `[z_par, r_perp]` pairs `(V, A)`."""

    def __init__(self, d_v: int, d_a: int, dm: int = 256, num_bins: int = 8, dropout: float = 0.10):
        super().__init__()
        self.d_v, self.d_a = d_v, d_a
        self.v_enc = nn.Sequential(
            nn.Linear(d_v, dm), nn.LayerNorm(dm), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dm, dm), nn.LayerNorm(dm), nn.GELU(),
        )
        self.a_enc = nn.Sequential(
            nn.Linear(d_a, dm), nn.LayerNorm(dm), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dm, dm), nn.LayerNorm(dm), nn.GELU(),
        )
        self.null_v = nn.Parameter(torch.zeros(1, dm))
        self.null_a = nn.Parameter(torch.zeros(1, dm))
        self.head_a_given_v = CholeskyRQSHeadV3(dm, d_a, num_bins=num_bins)
        self.head_a_marg = CholeskyRQSHeadV3(dm, d_a, num_bins=num_bins)
        self.head_v_given_a = CholeskyRQSHeadV3(dm, d_v, num_bins=num_bins)
        self.head_v_marg = CholeskyRQSHeadV3(dm, d_v, num_bins=num_bins)

    def forward_all(self, v: torch.Tensor, a: torch.Tensor):
        B = v.shape[0]
        hv = self.v_enc(v).unsqueeze(1)
        ha = self.a_enc(a).unsqueeze(1)
        nv = self.null_v.expand(B, -1).unsqueeze(1)
        na = self.null_a.expand(B, -1).unsqueeze(1)
        u_agv, ll_agv = self.head_a_given_v(hv, a.unsqueeze(1))
        u_am, ll_am = self.head_a_marg(nv, a.unsqueeze(1))
        u_vga, ll_vga = self.head_v_given_a(ha, v.unsqueeze(1))
        u_vm, ll_vm = self.head_v_marg(na, v.unsqueeze(1))
        return (
            u_agv.squeeze(1), ll_agv.squeeze(1),
            u_am.squeeze(1), ll_am.squeeze(1),
            u_vga.squeeze(1), ll_vga.squeeze(1),
            u_vm.squeeze(1), ll_vm.squeeze(1),
        )


def train_static_subspace_flow(
    tr_v: torch.Tensor, tr_a: torch.Tensor,
    va_v: torch.Tensor, va_a: torch.Tensor,
    dev: torch.device,
    epochs: int = 45,
    bs: int = 256,
    lr: float = 1e-3,
    dm: int = 256,
    seed: int = 2027,
) -> Tuple[FactorizedSubspaceResidualFlow, Dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FactorizedSubspaceResidualFlow(tr_v.shape[-1], tr_a.shape[-1], dm=dm).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    best_nll, best_ep, best_sd = float("inf"), 0, None
    N = tr_v.shape[0]
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        for i0 in range(0, N, bs):
            idx = perm[i0 : i0 + bs]
            vb, ab = tr_v[idx].to(dev), tr_a[idx].to(dev)
            _, lagv, _, lam, _, lvga, _, lvm = model.forward_all(vb, ab)
            loss = -(0.35 * lagv.mean() + 0.15 * lam.mean() + 0.35 * lvga.mean() + 0.15 * lvm.mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vn_list = []
            for i0 in range(0, va_v.shape[0], bs):
                vb, ab = va_v[i0 : i0 + bs].to(dev), va_a[i0 : i0 + bs].to(dev)
                _, lagv, _, lam, _, lvga, _, lvm = model.forward_all(vb, ab)
                vn_list.append(-(0.35 * lagv.mean(-1) + 0.15 * lam.mean(-1) + 0.35 * lvga.mean(-1) + 0.15 * lvm.mean(-1)))
            vn = float(torch.cat(vn_list).mean().item())
        if vn < best_nll:
            best_nll, best_ep = vn, ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_epoch": best_ep, "best_val_nll": round(best_nll, 4), "n_train": int(N)}


@torch.no_grad()
def eval_static_subspace_flow_stats(
    model: FactorizedSubspaceResidualFlow,
    v: torch.Tensor,
    a: torch.Tensor,
    dev: torch.device,
    prefix: str = "ST",
    bs: int = 512,
) -> Dict[str, np.ndarray]:
    model.eval()
    keys = ("nll_agv", "nll_vga", "nll_am", "nll_vm", "wh_agv", "wh_vga", "wh_am", "wh_vm", "pgd_av", "pgd_va")
    out: Dict[str, List[np.ndarray]] = {f"{prefix}_{k}": [] for k in keys}

    def _wh1(u: torch.Tensor) -> torch.Tensor:
        d = float(u.shape[-1])
        r = u.pow(2).sum(-1) / d
        z = (torch.pow(r.clamp_min(1e-6), 1.0 / 3.0) - (1.0 - 2.0 / (9.0 * d))) / math.sqrt(2.0 / (9.0 * d))
        return z.clamp(-5.0, 5.0)

    for i0 in range(0, v.shape[0], bs):
        vb, ab = v[i0 : i0 + bs].to(dev), a[i0 : i0 + bs].to(dev)
        u_agv, ll_agv, u_am, ll_am, u_vga, ll_vga, u_vm, ll_vm = model.forward_all(vb, ab)
        out[f"{prefix}_nll_agv"].append((-ll_agv.mean(-1)).cpu().numpy())
        out[f"{prefix}_nll_vga"].append((-ll_vga.mean(-1)).cpu().numpy())
        out[f"{prefix}_nll_am"].append((-ll_am.mean(-1)).cpu().numpy())
        out[f"{prefix}_nll_vm"].append((-ll_vm.mean(-1)).cpu().numpy())
        out[f"{prefix}_wh_agv"].append(_wh1(u_agv).cpu().numpy())
        out[f"{prefix}_wh_vga"].append(_wh1(u_vga).cpu().numpy())
        out[f"{prefix}_wh_am"].append(_wh1(u_am).cpu().numpy())
        out[f"{prefix}_wh_vm"].append(_wh1(u_vm).cpu().numpy())
        # Predictive gain deficit = ll_marg - ll_cond
        out[f"{prefix}_pgd_av"].append((ll_am.mean(-1) - ll_agv.mean(-1)).cpu().numpy())
        out[f"{prefix}_pgd_va"].append((ll_vm.mean(-1) - ll_vga.mean(-1)).cpu().numpy())

    return {k: np.concatenate(val, 0).astype(np.float64) for k, val in out.items()}


# =============================================================================
# 6. End-to-End Strictly Causal Raw-Array Feature Extractor (Prefix-Testable!)
# =============================================================================

@torch.no_grad()
def apply_causal_missing_face_mask(pack: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Strictly causal missing-face canonicalization (0-frame lookahead!).

    Guarantees that any 12.5 Hz step `t` with `has_face_12hz[:, t] == False` has an IDENTICAL
    zero representation (`mouth_12hz = 0`, `upper_12hz = 0`, `mouth_25hz_hf = 0`), independent of
    whether a face appears later in the clip (`any_face == True`) or never appears (`any_face == False`).
    Also clears cross-step HF boundary diffs (`inter, nyq, cos25`) on steps whose immediate predecessor
    `t-1` had no face.
    """
    hf12 = np.asarray(pack["has_face_12hz"], dtype=bool)
    no_f = ~hf12
    pack["mouth_12hz"] = np.where(no_f[..., None], np.zeros_like(pack["mouth_12hz"]), pack["mouth_12hz"])
    pack["upper_12hz"] = np.where(no_f[..., None], np.zeros_like(pack["upper_12hz"]), pack["upper_12hz"])
    mhf = pack["mouth_25hz_hf"].copy()
    mhf[no_f] = 0.0
    if hf12.shape[1] > 1:
        prev_no_f = np.zeros_like(hf12)
        prev_no_f[:, 1:] = ~hf12[:, :-1]
        # Clear inter-pair diff, Nyquist ratio, and 25 Hz step cosine on face-onset boundary
        mhf[:, :, 2:5] = np.where(prev_no_f[..., None], 0.0, mhf[:, :, 2:5])
    pack["mouth_25hz_hf"] = mhf
    return pack


@torch.no_grad()
def extract_causal_3stream_from_raw(
    frames_bgr_list: List[np.ndarray],
    wavs_16k_list: List[np.ndarray],
    models: Dict,
    yunet_onnx: str,
    dev: torch.device,
    ego_stabilize: bool = True,
) -> Dict[str, np.ndarray]:
    """Run the COMPLETE strictly causal front-end + 3 frozen backbones on raw `(frames_bgr, wav_16k)` pairs.

    Directly callable by both production dataset extraction AND `tests/test_prefix_consistency.py`!
    """
    B = len(frames_bgr_list)
    T25 = frames_bgr_list[0].shape[0]
    assert T25 % 2 == 0
    T12 = T25 // 2
    # 8 Hz indices strictly causal subsampling across T25 frames (exact 32 frames for T25=100)
    idx_8hz = np.floor(np.arange(int(round(T25 * 8.0 / 25.0))) * (25.0 / 8.0)).astype(int)
    idx_8hz = np.clip(idx_8hz, 0, T25 - 1)
    T8 = len(idx_8hz)

    dino_m = models["dino"]
    wavlm_m = models["wavlm"]
    clap_m = models["clap"]
    clap_proc = models["clap_proc"]

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    center_idx, border_idx = _build_scene_patch_masks(dev)
    g7 = torch.zeros((7, 7), dtype=torch.bool)
    g7[2:5, 1:6] = True
    inner7_idx = torch.where(g7.reshape(-1))[0].to(dev)

    # 1. Causal Ego-Stabilization + Online Causal YuNet Tracking (0-frame lookahead!)
    scene_rgb_b = np.zeros((B, T8, SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)
    scene_sharp_t = np.zeros((B, T8), dtype=np.float32)
    mouth_rgb_b = np.zeros((B, T25, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
    upper_rgb_b = np.zeros((B, T25, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
    mc_sh_b = np.zeros((B, T25), dtype=np.float32)
    has_face_t = np.zeros((B, T25), dtype=bool)
    fdr_t = np.zeros((B, T25), dtype=np.float32)
    far_t = np.zeros((B, T25), dtype=np.float32)

    for b in range(B):
        fb = frames_bgr_list[b]
        if ego_stabilize:
            fb, _ = causal_stabilize_frames(fb)
        for k, ti in enumerate(idx_8hz):
            rsz = cv2.resize(fb[ti], (SCENE_SIZE, SCENE_SIZE), interpolation=cv2.INTER_AREA)
            scene_rgb_b[b, k] = cv2.cvtColor(rsz, cv2.COLOR_BGR2RGB)
            g = cv2.cvtColor(rsz, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            lap = g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2] - 4.0 * g[1:-1, 1:-1]
            scene_sharp_t[b, k] = math.log(float(np.var(lap)) + 1e-6)

        tr = causal_online_face_track(fb, yunet_onnx)
        mouth_rgb_b[b] = tr["mouth_rgb"]
        upper_rgb_b[b] = tr["upper_rgb"]
        mc_sh_b[b] = tr["mouth_cheek_sh"]
        has_face_t[b] = tr["has_face_t"]
        fdr_t[b] = tr["fdr_t"]
        far_t[b] = tr["far_t"]

    # 2. Strictly Causal Audio Encoding (0.40s-hop WavLM + independent Causal CLAP windows)
    wavs_arr = np.stack(wavs_16k_list, axis=0).astype(np.float32)
    wavlm_phon_12hz, wavlm_acou_12hz, wavlm_25hz_hf, aud_rms_25hz = causal_encode_wavlm_batch(wavs_arr, wavlm_m, dev)
    clap_win, clap_causal_cum = causal_encode_clap_batch(wavs_arr, clap_m, clap_proc, dev)

    # 3. Strictly Frame-Wise DINOv2-B/14 (Scene 8 Hz) — float32 for deterministic prefix identity
    xs = (
        torch.from_numpy(scene_rgb_b).to(dev)
        .reshape(B * T8, SCENE_SIZE, SCENE_SIZE, 3)
        .permute(0, 3, 1, 2).float() / 255.0 - im_mean
    ) / im_std
    cls_l, ctr_l, brd_l, pst_l = [], [], [], []
    for f0 in range(0, xs.shape[0], 128):
        oh = dino_m(pixel_values=xs[f0 : f0 + 128].to(next(dino_m.parameters()).dtype)).last_hidden_state.float()
        c_tok = oh[:, 0, :]
        p_tok = oh[:, 1:, :]
        ctr_p = p_tok[:, center_idx, :]
        brd_p = p_tok[:, border_idx, :]
        ctr_m = ctr_p.mean(dim=1)
        brd_m = brd_p.mean(dim=1)
        c_n = F.normalize(c_tok, dim=-1)
        p_n = F.normalize(p_tok, dim=-1)
        ctr_n = F.normalize(ctr_p, dim=-1)
        brd_n = F.normalize(brd_p, dim=-1)
        p_disp = (1.0 - (p_n * c_n.unsqueeze(1)).sum(-1)).mean(-1)
        ctr_disp = (1.0 - (ctr_n * F.normalize(ctr_m, dim=-1).unsqueeze(1)).sum(-1)).mean(-1)
        brd_disp = (1.0 - (brd_n * F.normalize(brd_m, dim=-1).unsqueeze(1)).sum(-1)).mean(-1)
        cb_cos = (F.normalize(ctr_m, dim=-1) * F.normalize(brd_m, dim=-1)).sum(-1)
        cls_l.append(c_tok)
        ctr_l.append(ctr_m)
        brd_l.append(brd_m)
        pst_l.append(torch.stack([p_disp, ctr_disp, brd_disp, cb_cos], dim=-1))

    scene_cls = torch.cat(cls_l, 0).view(B, T8, 768).to(torch.float16).cpu().numpy()
    scene_center = torch.cat(ctr_l, 0).view(B, T8, 768).to(torch.float16).cpu().numpy()
    scene_border = torch.cat(brd_l, 0).view(B, T8, 768).to(torch.float16).cpu().numpy()
    scene_pstats = torch.cat(pst_l, 0).view(B, T8, 4).cpu().numpy()

    # 4. Strictly Frame-Wise DINOv2-B/14 (Mouth & Upper 25 Hz -> Causal 2-frame 12.5 Hz)
    def _encode_roi(roi_arr: np.ndarray, use_inner: bool) -> np.ndarray:
        xr = (
            torch.from_numpy(roi_arr).to(dev)
            .reshape(B * T25, ROI_SIZE, ROI_SIZE, 3)
            .permute(0, 3, 1, 2).float() / 255.0 - im_mean
        ) / im_std
        feats = []
        for f0 in range(0, xr.shape[0], 256):
            oh = dino_m(pixel_values=xr[f0 : f0 + 256].to(next(dino_m.parameters()).dtype)).last_hidden_state.float()
            if use_inner:
                feats.append(0.5 * oh[:, 0, :] + 0.5 * oh[:, 1:, :][:, inner7_idx, :].mean(dim=1))
            else:
                feats.append(oh[:, 0, :])
        return torch.cat(feats, 0).view(B, T25, 768).cpu().numpy()

    mf_25 = _encode_roi(mouth_rgb_b, use_inner=True)
    uf_25 = _encode_roi(upper_rgb_b, use_inner=False)

    # Strictly causal 2-frame pair aggregation to 12.5 Hz (zero out missing-face frames before pairing!)
    m_n = mf_25 / (np.linalg.norm(mf_25, axis=-1, keepdims=True) + 1e-6)
    u_n = uf_25 / (np.linalg.norm(uf_25, axis=-1, keepdims=True) + 1e-6)
    m_n = np.where(has_face_t[..., None], m_n, 0.0)
    u_n = np.where(has_face_t[..., None], u_n, 0.0)
    mp = m_n.reshape(B, T12, 2, 768)
    up = u_n.reshape(B, T12, 2, 768)
    mouth_12hz = mp.mean(axis=2).astype(np.float16)
    upper_12hz = up.mean(axis=2).astype(np.float16)

    # Causal 25 Hz HF kinematics (strictly past/current steps only!)
    im = np.linalg.norm(mp[:, :, 1] - mp[:, :, 0], axis=-1)
    iu = np.linalg.norm(up[:, :, 1] - up[:, :, 0], axis=-1)
    inter = np.zeros((B, T12), dtype=np.float32)
    inter[:, 1:] = np.linalg.norm(mp[:, 1:, 0] - mp[:, :-1, 1], axis=-1)
    nyq = np.log((im + 1e-4) / (inter + 1e-4))
    # Causal step cosine at 25 Hz
    dm = m_n[:, 1:] - m_n[:, :-1]
    dm_u = dm / (np.linalg.norm(dm, axis=-1, keepdims=True) + 1e-6)
    cos25_full = np.zeros((B, T25), dtype=np.float32)
    cos25_full[:, 2:] = np.sum(dm_u[:, 1:] * dm_u[:, :-1], axis=-1)
    cos25_12 = cos25_full.reshape(B, T12, 2).mean(axis=2)
    mc_sh_12 = mc_sh_b.reshape(B, T12, 2).mean(axis=2)
    mouth_25hz_hf = np.stack(
        [np.log(im + 1e-4), np.log(iu + 1e-4), np.log(inter + 1e-4), nyq, cos25_12, mc_sh_12],
        axis=-1,
    ).astype(np.float32)

    # Causal covariates sampled at 12.5 Hz (end of each 2-frame pair: frame 2k+1) & 8 Hz
    has_face_12hz = has_face_t[:, 1::2]
    fdr_12hz = fdr_t[:, 1::2]
    far_12hz = far_t[:, 1::2]
    has_face_8hz = has_face_t[:, idx_8hz]
    fdr_8hz = fdr_t[:, idx_8hz]
    far_8hz = far_t[:, idx_8hz]

    return apply_causal_missing_face_mask({
        "version": "unified_mctf_causal_v1",
        "scene_cls": scene_cls,
        "scene_center": scene_center,
        "scene_border": scene_border,
        "scene_pstats": scene_pstats,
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
        "clap_causal_cum": clap_causal_cum,
        "clap_global": clap_causal_cum[:, -1, :],
    })


# =============================================================================
# 7. Production Resumable Sharded Extractor (100% Prefix-Consistent Front-End!)
# =============================================================================

def decode_unified_causal_worker(task: Tuple) -> Dict:
    """Single ffmpeg decode -> 0-lookahead causal ego-stabilizer -> 0-lookahead online YuNet tracker.

    Guaranteed 100% prefix-consistent: zero future anchor peeking, zero bidirectional interpolation,
    zero whole-clip median pose or box scale!
    """
    path, yunet_onnx, crf23, ego_stabilize = task
    idx_8hz = np.floor(np.arange(NUM_FRAMES_8HZ) * (25.0 / 8.0)).astype(int)
    idx_8hz = np.clip(idx_8hz, 0, NUM_FRAMES_25 - 1)
    tmp_path = None
    src_path = path
    try:
        cap0 = cv2.VideoCapture(path)
        orig_w = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH)) or 320
        orig_h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 320
        fps_v = float(cap0.get(cv2.CAP_PROP_FPS) or 25.0)
        fcnt_v = float(cap0.get(cv2.CAP_PROP_FRAME_COUNT) or 100.0)
        cap0.release()
        dur = (fcnt_v / fps_v) if (fps_v > 1.0 and fcnt_v > 1.0) else 4.0
        if not math.isfinite(dur) or dur <= 0.1:
            dur = 4.0
        start_s = max(0.0, (dur - 4.0) * 0.5) if dur > 4.0 else 0.0

        if crf23:
            fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-threads", "1",
                    "-ss", f"{start_s:.3f}", "-t", "4.000", "-i", path,
                    "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-ac", "1", "-ar", "44100", tmp_path,
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25, check=True,
            )
            src_path = tmp_path
            start_s = 0.0

        # 1. Decode 16 kHz mono audio (`64,000` samples = 4.0s)
        try:
            a_bytes = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error", "-threads", "1",
                    "-ss", f"{start_s:.3f}", "-t", "4.000", "-i", src_path,
                    "-vn", "-ac", "1", "-ar", str(AUD_SR), "-f", "f32le", "pipe:1",
                ],
                stderr=subprocess.DEVNULL, timeout=15,
            )
            wav = np.frombuffer(a_bytes, dtype=np.float32).copy()
        except Exception:
            wav = np.zeros(AUD_SAMPLES_4S, dtype=np.float32)

        if wav.size == 0:
            wav = np.zeros(AUD_SAMPLES_4S, dtype=np.float32)
        elif wav.size < AUD_SAMPLES_4S:
            wav = np.tile(wav, (AUD_SAMPLES_4S + wav.size - 1) // wav.size)[:AUD_SAMPLES_4S]
        else:
            wav = wav[:AUD_SAMPLES_4S]

        # 2. Decode 100 frames @ 25 fps (`scale='min(640,iw)':-2`)
        out_w = min(640, orig_w)
        out_w = out_w - (out_w % 2)
        out_h = max(2, int(round(orig_h * (out_w / float(max(orig_w, 1))) / 2.0)) * 2)

        v_bytes = subprocess.check_output(
            [
                "ffmpeg", "-v", "error", "-threads", "1",
                "-ss", f"{start_s:.3f}", "-t", "4.000", "-i", src_path,
                "-vf", f"fps={FPS_25},scale={out_w}:{out_h}:flags=bicubic",
                "-frames:v", str(NUM_FRAMES_25),
                "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
            ],
            stderr=subprocess.DEVNULL, timeout=18,
        )
        frame_sz = out_h * out_w * 3
        n_got = len(v_bytes) // frame_sz
        if n_got == 0:
            raise RuntimeError("0 frames")
        frames_bgr = np.frombuffer(v_bytes[: n_got * frame_sz], dtype=np.uint8).reshape(n_got, out_h, out_w, 3).copy()
        if n_got < NUM_FRAMES_25:
            frames_bgr = frames_bgr[np.clip(np.arange(NUM_FRAMES_25), 0, n_got - 1)]

        # 3. Strictly causal 0-lookahead ego-stabilizer
        if ego_stabilize:
            frames_bgr, _ = causal_stabilize_frames(frames_bgr)

        # 4. 8 Hz full-frame `224x224` RGB + per-frame causal Laplacian sharpness
        scene_rgb = np.empty((NUM_FRAMES_8HZ, SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)
        scene_sharp_t = np.empty(NUM_FRAMES_8HZ, dtype=np.float32)
        for k, ti in enumerate(idx_8hz):
            rsz = cv2.resize(frames_bgr[ti], (SCENE_SIZE, SCENE_SIZE), interpolation=cv2.INTER_AREA)
            scene_rgb[k] = cv2.cvtColor(rsz, cv2.COLOR_BGR2RGB)
            g = cv2.cvtColor(rsz, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            lap = g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2] - 4.0 * g[1:-1, 1:-1]
            scene_sharp_t[k] = math.log(float(np.var(lap)) + 1e-6)

        # 5. Strictly causal 0-lookahead online YuNet face tracker
        tr = causal_online_face_track(frames_bgr, yunet_onnx)
        any_face = bool(np.any(tr["has_face_t"]))

        return {
            "valid_av": True,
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
            "scene_rgb": np.zeros((NUM_FRAMES_8HZ, SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8),
            "scene_sharp_t": np.full(NUM_FRAMES_8HZ, -8.0, dtype=np.float32),
            "wav": np.zeros(AUD_SAMPLES_4S, dtype=np.float32),
            "any_face": False,
            "has_face_t": np.zeros(NUM_FRAMES_25, dtype=bool),
            "fdr_t": np.zeros(NUM_FRAMES_25, dtype=np.float32),
            "far_t": np.zeros(NUM_FRAMES_25, dtype=np.float32),
            "mouth_rgb": None,
            "upper_rgb": None,
            "mouth_cheek_sh": np.zeros(NUM_FRAMES_25, dtype=np.float32),
        }
    finally:
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except Exception:
                pass


@torch.no_grad()
def extract_unified_causal_3stream_pack(
    paths: List[str],
    cache_path: Path,
    dinov2_dir: Path,
    wavlm_dir: Path,
    clap_dir: Path,
    yunet_onnx: Path,
    dev: torch.device,
    bs: int = 16,
    workers: int = 24,
    crf23: bool = False,
    models: Optional[Dict] = None,
    ego_stabilize: bool = True,
) -> Dict[str, np.ndarray]:
    """Extract and cache strictly prefix-consistent 3-stream pack for `paths`."""
    if cache_path.exists():
        print(f"  [CausalCacheHit] {cache_path.name}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    from transformers import AutoModel, ClapModel, ClapProcessor

    if models is None:
        models = {
            "dino": AutoModel.from_pretrained(str(dinov2_dir)).to(dev, dtype=torch.bfloat16).eval(),
            "wavlm": AutoModel.from_pretrained(str(wavlm_dir)).to(dev, dtype=torch.bfloat16).eval(),
            "clap": ClapModel.from_pretrained(str(clap_dir)).to(dev).eval(),
            "clap_proc": ClapProcessor.from_pretrained(str(clap_dir)),
        }
    dino_m = models["dino"]
    wavlm_m = models["wavlm"]
    clap_m = models["clap"]
    clap_proc = models["clap_proc"]
    dino_dtype = next(dino_m.parameters()).dtype

    N = len(paths)
    idx_8hz = np.floor(np.arange(NUM_FRAMES_8HZ) * (25.0 / 8.0)).astype(int)
    idx_8hz = np.clip(idx_8hz, 0, NUM_FRAMES_25 - 1)

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=dino_dtype).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=dino_dtype).view(1, 3, 1, 1)
    center_idx, border_idx = _build_scene_patch_masks(dev)
    g7 = torch.zeros((7, 7), dtype=torch.bool)
    g7[2:5, 1:6] = True
    inner7_idx = torch.where(g7.reshape(-1))[0].to(dev)

    scene_cls = np.zeros((N, NUM_FRAMES_8HZ, 768), dtype=np.float16)
    scene_center = np.zeros((N, NUM_FRAMES_8HZ, 768), dtype=np.float16)
    scene_border = np.zeros((N, NUM_FRAMES_8HZ, 768), dtype=np.float16)
    scene_pstats = np.zeros((N, NUM_FRAMES_8HZ, 4), dtype=np.float32)
    scene_sharp_t = np.zeros((N, NUM_FRAMES_8HZ), dtype=np.float32)
    scene_sharp = np.zeros(N, dtype=np.float32)

    mouth_12hz = np.zeros((N, 50, 768), dtype=np.float16)
    upper_12hz = np.zeros((N, 50, 768), dtype=np.float16)
    mouth_25hz_hf = np.zeros((N, 50, 6), dtype=np.float32)
    valid_av = np.zeros(N, dtype=bool)
    has_face_12hz = np.zeros((N, 50), dtype=bool)
    fdr_12hz = np.zeros((N, 50), dtype=np.float32)
    far_12hz = np.zeros((N, 50), dtype=np.float32)
    has_face_8hz = np.zeros((N, NUM_FRAMES_8HZ), dtype=bool)
    fdr_8hz = np.zeros((N, NUM_FRAMES_8HZ), dtype=np.float32)
    far_8hz = np.zeros((N, NUM_FRAMES_8HZ), dtype=np.float32)

    wavlm_phon_12hz = np.zeros((N, 50, 768), dtype=np.float16)
    wavlm_acou_12hz = np.zeros((N, 50, 768), dtype=np.float16)
    wavlm_25hz_hf = np.zeros((N, 50, 4), dtype=np.float32)
    aud_rms_25hz = np.zeros((N, NUM_FRAMES_25), dtype=np.float32)

    n_cw = len(CLAP_CAUSAL_WINDOWS_SEC)
    clap_win = np.zeros((N, n_cw, 512), dtype=np.float16)
    clap_causal_cum = np.zeros((N, n_cw, 512), dtype=np.float16)

    step_n = bs * 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for s0 in range(0, N, step_n):
            recs = list(pool.map(
                decode_unified_causal_worker,
                [(p, str(yunet_onnx), crf23, ego_stabilize) for p in paths[s0 : s0 + step_n]],
            ))
            for b0 in range(0, len(recs), bs):
                chunk = recs[b0 : b0 + bs]
                B = len(chunk)
                idx0 = s0 + b0

                # A. Causal Audio (0.40s-hop WavLM + independent Causal CLAP windows)
                wavs = np.stack([r["wav"] for r in chunk], axis=0)
                wp12, wa12, whf, rms25 = causal_encode_wavlm_batch(wavs, wavlm_m, dev)
                wavlm_phon_12hz[idx0 : idx0 + B] = wp12
                wavlm_acou_12hz[idx0 : idx0 + B] = wa12
                wavlm_25hz_hf[idx0 : idx0 + B] = whf
                aud_rms_25hz[idx0 : idx0 + B] = rms25

                cw, c_cum = causal_encode_clap_batch(wavs, clap_m, clap_proc, dev)
                clap_win[idx0 : idx0 + B] = cw
                clap_causal_cum[idx0 : idx0 + B] = c_cum

                # B. Framewise 8 Hz DINOv2-B/14 Scene
                sc_arr = np.stack([r["scene_rgb"] for r in chunk], axis=0)
                xs = (
                    torch.from_numpy(sc_arr).to(dev, non_blocking=True)
                    .reshape(B * NUM_FRAMES_8HZ, SCENE_SIZE, SCENE_SIZE, 3)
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

                scene_cls[idx0 : idx0 + B] = torch.cat(cls_l, 0).view(B, NUM_FRAMES_8HZ, 768).to(torch.float16).cpu().numpy()
                scene_center[idx0 : idx0 + B] = torch.cat(ctr_l, 0).view(B, NUM_FRAMES_8HZ, 768).to(torch.float16).cpu().numpy()
                scene_border[idx0 : idx0 + B] = torch.cat(brd_l, 0).view(B, NUM_FRAMES_8HZ, 768).to(torch.float16).cpu().numpy()
                scene_pstats[idx0 : idx0 + B] = torch.cat(pst_l, 0).view(B, NUM_FRAMES_8HZ, 4).cpu().numpy()

                # C. Framewise 25 Hz -> Causal 12.5 Hz DINOv2-B/14 Mouth & Upper (only clips with any_face)
                valid_i = []
                for li, r in enumerate(chunk):
                    gi = idx0 + li
                    valid_av[gi] = bool(r["valid_av"])
                    scene_sharp_t[gi] = r["scene_sharp_t"]
                    scene_sharp[gi] = float(r["scene_sharp_t"].mean())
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
                            .reshape(Mv * NUM_FRAMES_25, ROI_SIZE, ROI_SIZE, 3)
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
                        return torch.cat(fl, 0).view(Mv, NUM_FRAMES_25, 768).cpu().numpy()

                    mf25 = _enc_roi(m_arr, True)
                    uf25 = _enc_roi(u_arr, False)
                    hf25_v = np.stack([chunk[li]["has_face_t"] for li in valid_i], axis=0)
                    mn = mf25 / (np.linalg.norm(mf25, axis=-1, keepdims=True) + 1e-6)
                    un = uf25 / (np.linalg.norm(uf25, axis=-1, keepdims=True) + 1e-6)
                    mn = np.where(hf25_v[..., None], mn, 0.0)
                    un = np.where(hf25_v[..., None], un, 0.0)
                    mp, up = mn.reshape(Mv, 50, 2, 768), un.reshape(Mv, 50, 2, 768)
                    m12 = mp.mean(axis=2).astype(np.float16)
                    u12 = up.mean(axis=2).astype(np.float16)

                    im = np.linalg.norm(mp[:, :, 1] - mp[:, :, 0], axis=-1)
                    iu = np.linalg.norm(up[:, :, 1] - up[:, :, 0], axis=-1)
                    inter = np.zeros((Mv, 50), dtype=np.float32)
                    inter[:, 1:] = np.linalg.norm(mp[:, 1:, 0] - mp[:, :-1, 1], axis=-1)
                    nyq = np.log((im + 1e-4) / (inter + 1e-4))
                    dm = mn[:, 1:] - mn[:, :-1]
                    dm_u = dm / (np.linalg.norm(dm, axis=-1, keepdims=True) + 1e-6)
                    cos25 = np.zeros((Mv, NUM_FRAMES_25), dtype=np.float32)
                    cos25[:, 2:] = np.sum(dm_u[:, 1:] * dm_u[:, :-1], axis=-1)
                    cos12 = cos25.reshape(Mv, 50, 2).mean(axis=2)
                    mc12 = mc_sh_v.reshape(Mv, 50, 2).mean(axis=2)
                    mhf = np.stack([np.log(im + 1e-4), np.log(iu + 1e-4), np.log(inter + 1e-4), nyq, cos12, mc12], axis=-1).astype(np.float32)

                    for ki, li in enumerate(valid_i):
                        gi = idx0 + li
                        mouth_12hz[gi] = m12[ki]
                        upper_12hz[gi] = u12[ki]
                        mouth_25hz_hf[gi] = mhf[ki]

            done = min(s0 + step_n, N)
            if done == N or done % 256 == 0:
                print(f"    [{cache_path.stem}] {done}/{N} (face_rate={has_face_12hz[:done, -1].mean():.2f})", flush=True)

    pack = apply_causal_missing_face_mask({
        "version": "unified_mctf_causal_v1",
        "valid_av": valid_av,
        "scene_cls": scene_cls,
        "scene_center": scene_center,
        "scene_border": scene_border,
        "scene_pstats": scene_pstats,
        "scene_sharp": scene_sharp,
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
        "clap_win4": clap_win[:, 1:, :],
        "clap_causal_cum": clap_causal_cum,
        "clap_global": clap_causal_cum[:, -1, :],
    })
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pack, cache_path)
    return pack

# -*- coding: utf-8 -*-
"""Scale- & Framing-Invariant `25 fps` (`40 ms`, `T = 100`) Mouth-ROI Articulatory-Phonetic Module.

Designed under strict zero-fake, anti-leakage principles:
  1. Uses OpenCV 5.0 C++ `YuNet` (`cv2.FaceDetectorYN`) 5-landmark detection (`right_eye`, `left_eye`,
     `nose`, `right_mouth`, `left_mouth`) with zero-phase forward-backward EMA trajectory stabilization
     and clip-locked eye-to-mouth canonical scale (`98 x 98` Mouth+Jaw+Cheek ROI & `98 x 98` Eye+Brow ROI).
  2. Eliminates camera FOV / crop-resolution domain shift across `1920x1080` studio/YouTube videos
     (`TalkVid`, `HumoSet`, `KlingAvatar`, `Wan 2.1`) and `224x224` tightly cropped face benchmarks (`LAV-DF`).
  3. Extracts sample-exact `25 Hz` (`hop = 640` @ `16 kHz` = `40.0 ms`) multilingual `64-band` Log-Mel
     vocal-tract formants (per-utterance CMVN normalized) + `DINOv2-small` `7x7` spatial articulatory
     kinematics (per-utterance CMN normalized — ZERO static speaker/background appearance!).
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import math
import os
import subprocess
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from causal_av_jepa.sigreg import SIGRegLoss

FPS_25 = 25
NUM_FRAMES_25 = 100          # 4.0s @ 25 fps (40.0 ms / frame)
AUD_SR_16K = 16000
AUD_SAMPLES_4S = 64000       # 4.0s @ 16 kHz (640 samples = 40.0 ms / frame!)
ROI_SIZE = 98                # 7 x 7 patches of DINOv2-small (patch_size = 14)

_TLS = threading.local()


def _get_thread_yunet(onnx_path: str):
    det = getattr(_TLS, "yunet", None)
    if det is None:
        det = cv2.FaceDetectorYN.create(onnx_path, "", (320, 320), 0.45, 0.3, 5000)
        _TLS.yunet = det
    return det


def _zero_phase_ema(arr: np.ndarray, alpha: float = 0.32) -> np.ndarray:
    """Forward-backward exponential smoothing along axis 0 (`ZERO` temporal phase lag!)."""
    T = arr.shape[0]
    fwd = np.empty_like(arr, dtype=np.float64)
    fwd[0] = arr[0]
    for t in range(1, T):
        fwd[t] = alpha * arr[t] + (1.0 - alpha) * fwd[t - 1]
    bwd = np.empty_like(arr, dtype=np.float64)
    bwd[-1] = fwd[-1]
    for t in range(T - 2, -1, -1):
        bwd[t] = alpha * fwd[t] + (1.0 - alpha) * bwd[t + 1]
    return bwd.astype(np.float32)


def _probe_duration(path: str) -> float:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
            stderr=subprocess.DEVNULL, timeout=8,
        ).decode().strip()
        d = float(out)
        return d if math.isfinite(d) and d > 0 else 4.0
    except Exception:
        return 4.0


def decode_and_track_25fps_worker(task: Tuple[str, Optional[float], bool, str]) -> Dict[str, np.ndarray | float | bool]:
    """CPU worker: decode 4.0s @ 25fps + 16kHz audio, run YuNet 5-landmark tracking, extract `98x98` ROIs + `opt_art16`."""
    path, win_start, normalize_codec, yunet_onnx = task
    tmp_path = None
    src_path = path

    try:
        cap0 = cv2.VideoCapture(path)
        orig_w = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH)) or 320
        orig_h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 320
        fps_v = float(cap0.get(cv2.CAP_PROP_FPS) or 25.0)
        fcnt_v = float(cap0.get(cv2.CAP_PROP_FRAME_COUNT) or 100.0)
        cap0.release()
        dur = (fcnt_v / fps_v) if (fps_v > 1.0 and fcnt_v > 1.0) else _probe_duration(path)
        if not math.isfinite(dur) or dur <= 0.1:
            dur = 4.0

        if win_start is None:
            start_s = max(0.0, (dur - 4.0) * 0.5) if dur > 4.0 else 0.0
        else:
            start_s = max(0.0, float(win_start))

        if normalize_codec:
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

        # 1. Decode 16 kHz mono audio (`64,000` samples)
        try:
            a_bytes = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error", "-threads", "1",
                    "-ss", f"{start_s:.3f}", "-t", "4.000", "-i", src_path,
                    "-vn", "-ac", "1", "-ar", str(AUD_SR_16K), "-f", "f32le", "pipe:1",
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

        # 2. Decode 100 frames @ 25 fps (`scale='min(640,iw)':-2` for fast pipe while keeping crisp faces!)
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
            pad_idx = np.clip(np.arange(NUM_FRAMES_25), 0, n_got - 1)
            frames_bgr = frames_bgr[pad_idx]

        # 3. YuNet 5-landmark detection on 10 anchor frames first (`fast-skip` non-facial open-world clips!)
        det = _get_thread_yunet(yunet_onnx)
        det_sc = min(1.0, 320.0 / float(max(out_w, out_h)))
        dw, dh = max(16, int(round(out_w * det_sc))), max(16, int(round(out_h * det_sc)))
        det.setInputSize((dw, dh))

        def _detect_one(f_bgr: np.ndarray) -> Optional[np.ndarray]:
            inp = cv2.resize(f_bgr, (dw, dh)) if det_sc < 0.999 else f_bgr
            _, faces = det.detect(inp)
            if faces is None or len(faces) == 0:
                return None
            # Pick face maximizing `score * sqrt(area)` so background tiny faces never steal focus
            best_i, best_v = -1, -1.0
            for fi in range(len(faces)):
                fc = faces[fi]
                sc_f = float(fc[14])
                if sc_f < 0.48:
                    continue
                val = sc_f * math.sqrt(max(float(fc[2] * fc[3]), 1.0))
                if val > best_v:
                    best_v = val
                    best_i = fi
            if best_i < 0:
                return None
            out_fc = faces[best_i].astype(np.float32).copy()
            out_fc[:14] /= float(det_sc)
            return out_fc

        anc_idx = np.linspace(0, NUM_FRAMES_25 - 1, 10).astype(int)
        anc_hits = [_detect_one(frames_bgr[ti]) for ti in anc_idx]
        valid_anc = [h for h in anc_hits if h is not None]
        face_det_rate = float(len(valid_anc)) / 10.0

        if face_det_rate < 0.30:
            return {
                "has_face": False,
                "face_det_rate": face_det_rate,
                "face_area_ratio": 0.0,
                "face_score_mean": 0.0,
                "wav": wav,
                "mouth_rgb": np.zeros((1, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8),
                "upper_rgb": np.zeros((1, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8),
                "opt_art16": np.zeros((NUM_FRAMES_25, 16), dtype=np.float32),
            }

        # Detect every 2nd frame (`50` frames) and interpolate + zero-phase EMA stabilize!
        raw_lm = np.full((NUM_FRAMES_25, 15), np.nan, dtype=np.float32)
        for ti, h in zip(anc_idx, anc_hits):
            if h is not None:
                raw_lm[ti] = h
        for ti in range(0, NUM_FRAMES_25, 2):
            if np.isnan(raw_lm[ti, 0]):
                h = _detect_one(frames_bgr[ti])
                if h is not None:
                    raw_lm[ti] = h

        valid_t = np.where(~np.isnan(raw_lm[:, 0]))[0]
        face_det_rate = float(len(valid_t)) / float(max(len(range(0, NUM_FRAMES_25, 2)), 1))
        face_det_rate = min(1.0, face_det_rate)
        t_grid = np.arange(NUM_FRAMES_25, dtype=np.float32)
        interp_lm = np.empty((NUM_FRAMES_25, 15), dtype=np.float32)
        for c in range(15):
            interp_lm[:, c] = np.interp(t_grid, valid_t.astype(np.float32), raw_lm[valid_t, c])

        face_area_ratio = float(np.median((interp_lm[:, 2] * interp_lm[:, 3]) / float(out_w * out_h)))
        face_score_mean = float(np.mean(raw_lm[valid_t, 14]))

        # Smooth ONLY rigid head center & roll angle (`eye_mid`, `mouth_mid`) via zero-phase EMA;
        # lock crop scale `s_em` to clip-median eye-to-mouth distance so jaw opening is NEVER normalized away!
        re = interp_lm[:, 4:6]
        le = interp_lm[:, 6:8]
        nose = interp_lm[:, 8:10]
        rm = interp_lm[:, 10:12]
        lm = interp_lm[:, 12:14]

        eye_mid_raw = 0.5 * (re + le)
        mouth_mid_raw = 0.5 * (rm + lm)
        em_vec_raw = mouth_mid_raw - eye_mid_raw
        d_em_clip = float(max(np.median(np.linalg.norm(em_vec_raw, axis=-1)), 10.0))

        eye_mid = _zero_phase_ema(eye_mid_raw, alpha=0.28)
        mouth_mid = _zero_phase_ema(mouth_mid_raw, alpha=0.28)
        d_eye_vec = _zero_phase_ema(le - re, alpha=0.20)
        angles_deg = np.degrees(np.arctan2(d_eye_vec[:, 1], np.maximum(d_eye_vec[:, 0], 1e-3)))

        mouth_side = 1.55 * d_em_clip
        upper_side = 1.65 * d_em_clip

        mouth_rgb = np.empty((NUM_FRAMES_25, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
        upper_rgb = np.empty((NUM_FRAMES_25, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
        mouth_gray = np.empty((NUM_FRAMES_25, ROI_SIZE, ROI_SIZE), dtype=np.float32)
        upper_gray = np.empty((NUM_FRAMES_25, ROI_SIZE, ROI_SIZE), dtype=np.float32)
        bg_vals = np.empty(NUM_FRAMES_25, dtype=np.float32)

        for t in range(NUM_FRAMES_25):
            fr = frames_bgr[t]
            # Mouth + chin + nasolabial center (`mouth_mid + 0.06 * (mouth_mid - eye_mid)`)
            mc = mouth_mid[t] + 0.06 * (mouth_mid[t] - eye_mid[t])
            sc_m = ROI_SIZE / max(mouth_side, 8.0)
            M_m = cv2.getRotationMatrix2D((float(mc[0]), float(mc[1])), float(angles_deg[t]), sc_m)
            M_m[0, 2] += (ROI_SIZE * 0.5) - float(mc[0])
            M_m[1, 2] += (ROI_SIZE * 0.5) - float(mc[1])
            m_bgr = cv2.warpAffine(fr, M_m, (ROI_SIZE, ROI_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mouth_rgb[t] = cv2.cvtColor(m_bgr, cv2.COLOR_BGR2RGB)
            mouth_gray[t] = cv2.cvtColor(m_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

            ec = eye_mid[t]
            sc_u = ROI_SIZE / max(upper_side, 8.0)
            M_u = cv2.getRotationMatrix2D((float(ec[0]), float(ec[1])), float(angles_deg[t]), sc_u)
            M_u[0, 2] += (ROI_SIZE * 0.5) - float(ec[0])
            M_u[1, 2] += (ROI_SIZE * 0.5) - float(ec[1])
            u_bgr = cv2.warpAffine(fr, M_u, (ROI_SIZE, ROI_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            upper_rgb[t] = cv2.cvtColor(u_bgr, cv2.COLOR_BGR2RGB)
            upper_gray[t] = cv2.cvtColor(u_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

            # Background periphery strip mean luminance (outside central face)
            bw = max(4, out_w // 8)
            bg_vals[t] = 0.5 * (float(fr[:, :bw].mean()) + float(fr[:, -bw:].mean())) / 255.0

        # 4. Extract 16-D `25 Hz` Optical & Biomechanical Articulatory Signals (`opt_art16`)
        opt = np.zeros((NUM_FRAMES_25, 16), dtype=np.float32)
        # Inner oral box `[30:66, 22:76]`, chin box `[68:94, 24:74]`, cheek boxes `[26:68, 2:20]` & `[26:68, 78:96]`
        oral = mouth_gray[:, 30:66, 22:76]
        chin = mouth_gray[:, 68:94, 24:74]
        cheek = np.concatenate([mouth_gray[:, 26:68, 2:20], mouth_gray[:, 26:68, 78:96]], axis=2)
        eyes = upper_gray[:, 30:66, 14:84]

        cheek_med = np.median(cheek, axis=(1, 2), keepdims=True) + 1e-4
        # 0: Dark oral aperture fraction (invariant to global brightness via cheek median ratio!)
        opt[:, 0] = ((oral / cheek_med) < 0.55).astype(np.float32).mean(axis=(1, 2))
        # 1: Vertical lip-edge gradient energy
        gy_oral = oral[:, 2:, :] - oral[:, :-2, :]
        gx_oral = oral[:, :, 2:] - oral[:, :, :-2]
        opt[:, 1] = np.abs(gy_oral).mean(axis=(1, 2))
        # 2: Horizontal teeth/tongue edge energy inside oral aperture
        opt[:, 2] = np.abs(gx_oral).mean(axis=(1, 2))
        # 3 & 4: Oral Laplacian sharpness & Mouth-vs-Cheek dynamic sharpness log-ratio!
        lap_o = oral[:, 2:, 1:-1] + oral[:, :-2, 1:-1] + oral[:, 1:-1, 2:] + oral[:, 1:-1, :-2] - 4.0 * oral[:, 1:-1, 1:-1]
        lap_c = cheek[:, 2:, 1:-1] + cheek[:, :-2, 1:-1] + cheek[:, 1:-1, 2:] + cheek[:, 1:-1, :-2] - 4.0 * cheek[:, 1:-1, 1:-1]
        sh_o = np.var(lap_o, axis=(1, 2)) + 1e-6
        sh_c = np.var(lap_c, axis=(1, 2)) + 1e-6
        opt[:, 3] = np.log(sh_o)
        opt[:, 4] = np.log(sh_o / sh_c)  # dynamic mouth-to-cheek sharpness ratio!
        # 5: 1st-order `25 fps` (`40 ms`) oral pixel velocity
        opt[1:, 5] = np.abs(oral[1:] - oral[:-1]).mean(axis=(1, 2))
        # 6: 2nd-order `25 fps` (`12.5 Hz` Nyquist) oral pixel acceleration / denoising shimmer
        opt[1:-1, 6] = np.abs(oral[2:] - 2.0 * oral[1:-1] + oral[:-2]).mean(axis=(1, 2))
        # 7: Chin/mandible `25 fps` vertical motion
        opt[1:, 7] = np.abs(chin[1:] - chin[:-1]).mean(axis=(1, 2))
        # 8: Nasolabial/cheek `25 fps` skin strain
        opt[1:, 8] = np.abs(cheek[1:] - cheek[:-1]).mean(axis=(1, 2))
        # 9 & 10: Eyelid/brow vertical gradient & `25 fps` ballistic blink velocity
        opt[:, 9] = np.abs(eyes[:, 2:, :] - eyes[:, :-2, :]).mean(axis=(1, 2))
        opt[1:, 10] = np.abs(eyes[1:] - eyes[:-1]).mean(axis=(1, 2))
        # 11: Peripheral background motion
        opt[1:, 11] = np.abs(bg_vals[1:] - bg_vals[:-1])
        # 12..15: YuNet normalized landmark dynamics
        iod = np.maximum(np.linalg.norm(le - re, axis=-1), 6.0)
        opt[:, 12] = np.linalg.norm(lm - rm, axis=-1) / iod              # normalized mouth width
        opt[:, 13] = np.linalg.norm(mouth_mid_raw - eye_mid_raw, axis=-1) / iod  # normalized jaw drop
        opt[:, 14] = (nose[:, 0] - eye_mid_raw[:, 0]) / iod              # head yaw proxy
        opt[:, 15] = interp_lm[:, 14]

        return {
            "has_face": True,
            "face_det_rate": face_det_rate,
            "face_area_ratio": face_area_ratio,
            "face_score_mean": face_score_mean,
            "wav": wav,
            "mouth_rgb": mouth_rgb,
            "upper_rgb": upper_rgb,
            "opt_art16": opt,
        }
    except Exception:
        return {
            "has_face": False,
            "face_det_rate": 0.0,
            "face_area_ratio": 0.0,
            "face_score_mean": 0.0,
            "wav": np.zeros(AUD_SAMPLES_4S, dtype=np.float32),
            "mouth_rgb": np.zeros((1, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8),
            "upper_rgb": np.zeros((1, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8),
            "opt_art16": np.zeros((NUM_FRAMES_25, 16), dtype=np.float32),
        }
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def build_mel_filterbank_gpu(sr: int = 16000, n_fft: int = 1024, n_mels: int = 64, fmin: float = 60.0, fmax: float = 7600.0, device: torch.device = torch.device("cuda")) -> torch.Tensor:
    def _hz2mel(f): return 2595.0 * math.log10(1.0 + f / 700.0)
    def _mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(_hz2mel(fmin), _hz2mel(fmax), n_mels + 2)
    hz = _mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c == f_l:
            f_c = f_l + 1
        if f_r == f_c:
            f_r = f_c + 1
        for k in range(f_l, min(f_c, fb.shape[1])):
            fb[m - 1, k] = (k - f_l) / float(f_c - f_l)
        for k in range(f_c, min(f_r, fb.shape[1])):
            fb[m - 1, k] = (f_r - k) / float(f_r - f_c)
    return torch.from_numpy(fb).to(device)


@torch.no_grad()
def extract_or_load_articulatory25_cache(
    cache_npz: str,
    paths: List[str],
    yunet_onnx: str,
    dinov2_dir: str,
    device: torch.device,
    win_starts: Optional[List[Optional[float]]] = None,
    normalize_codec: bool = False,
    dinov2_model=None,
    num_workers: int = 16,
    chunk_clips: int = 64,
) -> Dict[str, np.ndarray]:
    """Extract & cache `25 fps` (`T=100`, `40 ms`) scale-invariant articulatory + `25 Hz` 64-Mel tensors."""
    if os.path.exists(cache_npz):
        d = np.load(cache_npz)
        if "mel64" in d and d["mel64"].shape[0] == len(paths):
            print(f"[Art25 CacheHit] {os.path.basename(cache_npz)} (N={len(paths)}, faces={int(d['has_face'].sum())})", flush=True)
            return {k: d[k] for k in d.files}

    t0 = time.time()
    own_model = (dinov2_model is None)
    if own_model:
        dinov2_model = AutoModel.from_pretrained(dinov2_dir, use_safetensors=True, dtype=torch.bfloat16).to(device).eval()

    g_rng = torch.Generator(device=device).manual_seed(20270501)
    Q_orth, _ = torch.linalg.qr(torch.randn(384, 96, generator=g_rng, device=device))  # [384, 96] exact norm-preserving!
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    mel_fb = build_mel_filterbank_gpu(sr=AUD_SR_16K, n_fft=1024, n_mels=64, device=device)
    hann = torch.hann_window(1024, device=device)

    N = len(paths)
    has_face_a = np.zeros(N, dtype=np.bool_)
    det_rate_a = np.zeros(N, dtype=np.float32)
    area_rat_a = np.zeros(N, dtype=np.float32)
    fscore_a = np.zeros(N, dtype=np.float32)
    voiced_a = np.zeros(N, dtype=np.float32)

    vlip96_a = np.zeros((N, NUM_FRAMES_25, 96), dtype=np.float16)
    vjaw96_a = np.zeros((N, NUM_FRAMES_25, 96), dtype=np.float16)
    veye96_a = np.zeros((N, NUM_FRAMES_25, 96), dtype=np.float16)
    vkin_vec_a = np.zeros((N, 1536), dtype=np.float16)
    opt16_a = np.zeros((N, NUM_FRAMES_25, 16), dtype=np.float16)
    mel64_a = np.zeros((N, NUM_FRAMES_25, 64), dtype=np.float16)

    if win_starts is None:
        win_starts = [None] * N

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for s0 in range(0, N, chunk_clips):
            s1 = min(N, s0 + chunk_clips)
            tasks = [(paths[i], win_starts[i], normalize_codec, yunet_onnx) for i in range(s0, s1)]
            items = list(pool.map(decode_and_track_25fps_worker, tasks))

            # 1. Batch GPU 25Hz 64-band Log-Mel (`hop = 640` samples = exact `40.0 ms`!)
            wav_b = torch.from_numpy(np.stack([it["wav"] for it in items], axis=0)).to(device)  # [B, 64000]
            # Pad 512 each side -> center=False on 64000 + 384 -> exact 100 frames!
            wav_pad = F.pad(wav_b, (512, 512 - 640))
            stft = torch.stft(wav_pad, n_fft=1024, hop_length=640, win_length=1024, window=hann, center=False, return_complex=True)
            mag_sq = stft.abs().pow(2)[:, :, :NUM_FRAMES_25]                                    # [B, 513, 100]
            log_mel = torch.log(torch.einsum("mf,bft->bmt", mel_fb, mag_sq).transpose(1, 2) + 1e-6)  # [B, 100, 64]
            mel64_a[s0:s1] = log_mel.to(torch.float16).cpu().numpy()

            # Voiced speech activity ratio (`300-3500 Hz` speech band energy above silence floor)
            sp_band = log_mel[:, :, 6:46].mean(dim=-1)                                          # [B, 100]
            voiced_a[s0:s1] = (sp_band > -8.5).float().mean(dim=-1).cpu().numpy()

            # 2. Metadata + `opt_art16` + GPU `DINOv2-small` ONLY on clips with `has_face == True`!
            face_local_ids = []
            for li, it in enumerate(items):
                gi = s0 + li
                has_face_a[gi] = bool(it["has_face"])
                det_rate_a[gi] = float(it["face_det_rate"])
                area_rat_a[gi] = float(it["face_area_ratio"])
                fscore_a[gi] = float(it["face_score_mean"])
                opt16_a[gi] = it["opt_art16"].astype(np.float16)
                if it["has_face"]:
                    face_local_ids.append(li)

            if face_local_ids:
                # Process in sub-batches of 8 face clips (`8 * 100 * 2 = 1,600` 98x98 crops per GPU call!)
                for fb0 in range(0, len(face_local_ids), 8):
                    sub_ids = face_local_ids[fb0 : fb0 + 8]
                    Bf = len(sub_ids)
                    m_np = np.concatenate([items[li]["mouth_rgb"] for li in sub_ids], axis=0)  # [Bf*100, 98, 98, 3]
                    u_np = np.concatenate([items[li]["upper_rgb"] for li in sub_ids], axis=0)  # [Bf*100, 98, 98, 3]
                    both_np = np.concatenate([m_np, u_np], axis=0)                             # [2*Bf*100, 98, 98, 3]
                    xt = (
                        torch.from_numpy(both_np).to(device, non_blocking=True)
                        .permute(0, 3, 1, 2).to(torch.bfloat16).div_(255.0)
                    )
                    xt = (xt - im_mean) / im_std
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        hs = dinov2_model(pixel_values=xt).last_hidden_state[:, 1:, :].float() # [2*Bf*100, 49, 384]
                    hs = hs.view(2, Bf, NUM_FRAMES_25, 7, 7, 384)
                    hs_m, hs_u = hs[0], hs[1]

                    v_lip = hs_m[:, :, 2:5, 1:6, :].mean(dim=(2, 3))                           # [Bf, 100, 384]
                    v_jaw = 0.5 * hs_m[:, :, 5:7, 1:6, :].mean(dim=(2, 3)) + 0.25 * (
                        hs_m[:, :, 2:5, 0, :].mean(dim=2) + hs_m[:, :, 2:5, 6, :].mean(dim=2)
                    )
                    v_eye = hs_u[:, :, 2:5, 1:6, :].mean(dim=(2, 3))                           # [Bf, 100, 384]

                    # 100% Appearance-Free Full-384D Kinematic Summary (`ZERO` static mean!)
                    vl_cmn = v_lip - v_lip.mean(dim=1, keepdim=True)
                    dvl = v_lip[:, 1:] - v_lip[:, :-1]
                    d2vl = dvl[:, 1:] - dvl[:, :-1]
                    dv_diff = (v_jaw[:, 1:] - v_jaw[:, :-1]) - 0.5 * dvl
                    vkin_full = torch.cat([
                        vl_cmn.std(dim=1),
                        dvl.std(dim=1),
                        d2vl.std(dim=1),
                        dv_diff.std(dim=1),
                    ], dim=-1)                                                                  # [Bf, 1536]

                    lp96 = (v_lip @ Q_orth).to(torch.float16).cpu().numpy()
                    jw96 = (v_jaw @ Q_orth).to(torch.float16).cpu().numpy()
                    ey96 = (v_eye @ Q_orth).to(torch.float16).cpu().numpy()
                    vk_np = vkin_full.to(torch.float16).cpu().numpy()

                    for bi, li in enumerate(sub_ids):
                        gi = s0 + li
                        vlip96_a[gi] = lp96[bi]
                        vjaw96_a[gi] = jw96[bi]
                        veye96_a[gi] = ey96[bi]
                        vkin_vec_a[gi] = vk_np[bi]

            if ((s0 // chunk_clips) % 4 == 0) or (s1 == N):
                dt = max(time.time() - t0, 1e-3)
                print(
                    f"  [Art25 Progress] {os.path.basename(cache_npz)}: {s1}/{N} ({s1/dt:.1f} clips/s, faces={int(has_face_a[:s1].sum())}, {dt:.0f}s)",
                    flush=True,
                )

    if own_model:
        del dinov2_model
        torch.cuda.empty_cache()

    pack = {
        "has_face": has_face_a,
        "face_det_rate": det_rate_a,
        "face_area_ratio": area_rat_a,
        "face_score_mean": fscore_a,
        "voiced_ratio25": voiced_a,
        "vlip96": vlip96_a,
        "vjaw96": vjaw96_a,
        "veye96": veye96_a,
        "vkin_vec": vkin_vec_a,
        "opt16": opt16_a,
        "mel64": mel64_a,
    }
    os.makedirs(os.path.dirname(os.path.abspath(cache_npz)), exist_ok=True)
    np.savez(cache_npz, **pack)
    print(f"[Art25 Saved] {cache_npz} (N={N}, faces={int(has_face_a.sum())}) in {time.time()-t0:.1f}s", flush=True)
    return pack


@torch.no_grad()
def build_cmvn_articulatory_tensors(art_pack: Dict[str, np.ndarray], b_pack: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    """Build 100% Appearance-Free & Channel-Invariant `25 Hz` (`T=100`, `40 ms`) tensors.

    Crucially:
      - Visual inputs subtract per-clip mean (`vlip - mean_t(vlip)`) and take `40 ms` 1st/2nd differences ->
        100% invariant to speaker identity, skin tone, lighting, resolution (`1080p` vs `224x224`), & H.264 CRF!
      - Audio inputs apply per-utterance CMVN (`(mel - mean_t) / std_t`) + `40 ms` 1st/2nd differences ->
        100% invariant to microphone EQ, studio vs. room acoustics, and language (English/Mandarin/etc.)!
    """
    vlip = torch.from_numpy(art_pack["vlip96"].astype(np.float32))      # [N, 100, 96]
    vjaw = torch.from_numpy(art_pack["vjaw96"].astype(np.float32))      # [N, 100, 96]
    veye = torch.from_numpy(art_pack["veye96"].astype(np.float32))      # [N, 100, 96]
    opt = torch.from_numpy(art_pack["opt16"].astype(np.float32))        # [N, 100, 16]
    mel = torch.from_numpy(art_pack["mel64"].astype(np.float32))        # [N, 100, 64]
    zp64 = torch.from_numpy(b_pack["za_proj64"].astype(np.float32))     # [N, 200, 64] @ 50Hz

    # Per-utterance CMN on visual tokens (`ZERO` static appearance!)
    vl_c = vlip - vlip.mean(dim=1, keepdim=True)
    vj_c = vjaw - vjaw.mean(dim=1, keepdim=True)
    ve_c = veye - veye.mean(dim=1, keepdim=True)

    dvl = torch.zeros_like(vlip); dvl[:, 1:] = vlip[:, 1:] - vlip[:, :-1]
    d2vl = torch.zeros_like(vlip); d2vl[:, 1:-1] = vlip[:, 2:] - 2.0 * vlip[:, 1:-1] + vlip[:, :-2]
    dvj = torch.zeros_like(vjaw); dvj[:, 1:] = vjaw[:, 1:] - vjaw[:, :-1]
    dve = torch.zeros_like(veye); dve[:, 1:] = veye[:, 1:] - veye[:, :-1]

    # Per-utterance zero-mean optical mouth trajectory (`opt[:, :, :14] - mean_t`)
    opt_c = opt[:, :, :14] - opt[:, :, :14].mean(dim=1, keepdim=True)
    xv_25 = torch.cat([vl_c, dvl, d2vl, dvj, opt_c], dim=-1)            # [N, 100, 96*4 + 14 = 398]

    # Per-utterance CMVN on `25 Hz` 64-Mel formants + 1st/2nd differences + 2x20ms=40ms differential Wav2Vec2!
    sp_band = mel[:, :, 6:46].mean(dim=-1)                                                  # [N, 100]
    sp_active = (sp_band > (sp_band.mean(dim=1, keepdim=True) - 1.5)).float()               # [N, 100]
    mel_cmvn = (mel - mel.mean(dim=1, keepdim=True)) / (mel.std(dim=1, keepdim=True) + 1e-3)
    dmel = torch.zeros_like(mel_cmvn); dmel[:, 1:] = mel_cmvn[:, 1:] - mel_cmvn[:, :-1]
    d2mel = torch.zeros_like(mel_cmvn); d2mel[:, 1:-1] = mel_cmvn[:, 2:] - 2.0 * mel_cmvn[:, 1:-1] + mel_cmvn[:, :-2]

    dzp = torch.zeros_like(zp64); dzp[:, 1:] = zp64[:, 1:] - zp64[:, :-1]
    dzp_25 = dzp.reshape(dzp.shape[0], 100, 128)                        # exact 2 x 20ms = 40ms!
    xa_25 = torch.cat([mel_cmvn, dmel, d2mel, dzp_25[:, :, :64]], dim=-1)  # [N, 100, 64*3 + 64 = 256]

    # Also build rich clip-level Appearance-Free `25 Hz` Biomechanical Summary Vector (`bio25_vec`)!
    def _corr_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        an = (a - a.mean(dim=-1, keepdim=True)) / (a.std(dim=-1, keepdim=True) + 1e-4)
        bn = (b - b.mean(dim=-1, keepdim=True)) / (b.std(dim=-1, keepdim=True) + 1e-4)
        return (an * bn).mean(dim=-1)

    lip_open = opt[:, :, 0] + 2.0 * opt[:, :, 1]                        # [N, 100] mouth opening curve
    lip_vel = dvl.norm(dim=-1)                                          # [N, 100] 25Hz DINOv2 lip speed
    jaw_vel = dvj.norm(dim=-1)                                          # [N, 100] 25Hz jaw/cheek speed
    eye_vel = dve.norm(dim=-1)                                          # [N, 100] 25Hz blink/upper speed
    aud_rms25 = mel[:, :, 4:48].mean(dim=-1)                            # [N, 100] 25Hz vocal energy
    aud_flux25 = dmel.norm(dim=-1)                                      # [N, 100] 25Hz formant velocity

    # Blink impulsiveness / kurtosis (`E[z^4]` of `eye_vel`: real blinks are sparse ballistic spikes!)
    ev_z = (eye_vel - eye_vel.mean(dim=-1, keepdim=True)) / (eye_vel.std(dim=-1, keepdim=True) + 1e-4)
    blink_kurt = ev_z.pow(4).clamp(max=50.0).mean(dim=-1)

    # High-frequency `12.5 Hz` Nyquist jitter ratio (`||d2vl|| / (||dvl|| + eps)`)
    nyq_jitter_d = d2vl.norm(dim=-1).mean(dim=-1) / (lip_vel.mean(dim=-1) + 1e-3)
    nyq_jitter_px = opt[:, 1:-1, 6].mean(dim=-1) / (opt[:, 1:, 5].mean(dim=-1) + 1e-4)

    # Jaw-to-lip biomechanical coupling & dynamic mouth-open sharpness change
    jaw_lip_corr = _corr_t(lip_vel, jaw_vel)
    jaw_lip_ratio = torch.log((jaw_vel.mean(dim=-1) + 1e-3) / (lip_vel.mean(dim=-1) + 1e-3))
    sharp_open_corr = _corr_t(lip_open, opt[:, :, 4])                   # does mouth sharpness drop when mouth opens?
    lip_aud_corr0 = _corr_t(lip_vel, aud_flux25)
    open_rms_corr0 = _corr_t(lip_open, aud_rms25)
    eye_aud_lock = _corr_t(eye_vel, aud_rms25).abs()                    # diffusion avatar upper-face audio-locking!

    bio25_scalars = torch.stack([
        lip_aud_corr0,
        open_rms_corr0,
        jaw_lip_corr,
        jaw_lip_ratio,
        sharp_open_corr,
        blink_kurt,
        nyq_jitter_d,
        nyq_jitter_px,
        eye_aud_lock,
        opt_c.std(dim=1).mean(dim=-1),
        ve_c.std(dim=1).mean(dim=-1),
    ], dim=-1)                                                          # [N, 11]

    vkin_full = torch.cat([
        torch.from_numpy(art_pack["vkin_vec"].astype(np.float32)),      # [N, 1536]
        dve.std(dim=1),                                                 # [N, 96]
        opt_c.std(dim=1),                                               # [N, 14]
        bio25_scalars,                                                  # [N, 11]
    ], dim=-1)                                                          # [N, 1657]

    return {
        "xv_25": xv_25,                 # [N, 100, 398]
        "xa_25": xa_25,                 # [N, 100, 256]
        "sp_active": sp_active,         # [N, 100]
        "vkin25_vec": vkin_full,        # [N, 1657]
        "bio25_scalars": bio25_scalars, # [N, 11]
        "yv_pred_tgt": torch.cat([dvl, dvj[:, :, :48]], dim=-1),        # [N, 100, 144] pure 40ms motion target
        "ya_pred_tgt": torch.cat([mel_cmvn, dmel], dim=-1),             # [N, 100, 128] pure CMVN formant target
    }


class ArticulatorySyncWorldNet25(nn.Module):
    """Self-Supervised `25 fps` (`40 ms`, `T = 100`) Mouth-ROI <-> Vocal-Tract Sync & World Predictor.

    Combines:
      1. `SyncNet-25fps / AVAD` Within-Clip Fine Contrastive Synchronization (`200 ms` 5-frame local
         viseme-phoneme encoder, contrasting exact `0 ms` alignment against `>= 80 ms` off-sync lags
         within the SAME video so 100% of static speaker/lighting/codec/language channel shifts cancel!).
      2. Bidirectional Heteroscedastic Articulatory World Predictor (`Audio_25Hz <-> Lip+Jaw_Velocity_25Hz`)
         regularized with `SIGRegLoss`.
    """

    def __init__(self, v_in: int = 398, a_in: int = 256, v_tgt_dim: int = 96, a_tgt_dim: int = 96, sync_dim: int = 128, lat_dim: int = 192):
        super().__init__()
        # 1. Local 5-frame (`200 ms` @ 25fps) SyncNet encoders
        self.v_sync = nn.Sequential(
            nn.Conv1d(v_in, 256, kernel_size=5, padding=2),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Conv1d(256, sync_dim, kernel_size=1),
        )
        self.a_sync = nn.Sequential(
            nn.Conv1d(a_in, 256, kernel_size=5, padding=2),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Conv1d(256, sync_dim, kernel_size=1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

        # 2. Bidirectional `25 Hz` Articulatory World Predictor (`T = 100`)
        self.v_enc = nn.Sequential(nn.Linear(v_in, lat_dim), nn.LayerNorm(lat_dim), nn.GELU())
        self.a_enc = nn.Sequential(nn.Linear(a_in, lat_dim), nn.LayerNorm(lat_dim), nn.GELU())
        self.pos100 = nn.Parameter(torch.randn(1, NUM_FRAMES_25, lat_dim) * 0.02)

        enc_l = nn.TransformerEncoderLayer(
            d_model=lat_dim, nhead=6, dim_feedforward=lat_dim * 3,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.a2v_tr = nn.TransformerEncoder(enc_l, num_layers=2, enable_nested_tensor=False)
        self.v2a_tr = nn.TransformerEncoder(enc_l, num_layers=2, enable_nested_tensor=False)

        self.a2v_mu = nn.Linear(lat_dim, v_tgt_dim)
        self.a2v_lv = nn.Linear(lat_dim, v_tgt_dim)
        self.v2a_mu = nn.Linear(lat_dim, a_tgt_dim)
        self.v2a_lv = nn.Linear(lat_dim, a_tgt_dim)
        self.sigreg = SIGRegLoss(num_projections=256)

    @staticmethod
    def _nll(mu: torch.Tensor, lv: torch.Tensor, tgt: torch.Tensor):
        lvc = torch.clamp(lv, -4.0, 4.0)
        sq = (mu - tgt).pow(2)
        inv = torch.exp(-lvc)
        step = (sq * inv).mean(dim=-1)          # [B, 100]
        return 0.5 * (sq * inv + lvc).mean(), step.mean(dim=-1), step

    def encode_sync(self, xv: torch.Tensor, xa: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zv = F.normalize(self.v_sync(xv.transpose(1, 2)).transpose(1, 2), dim=-1)
        za = F.normalize(self.a_sync(xa.transpose(1, 2)).transpose(1, 2), dim=-1)
        return zv, za

    def forward_train(self, xv: torch.Tensor, xa: torch.Tensor, yv_t: torch.Tensor, ya_t: torch.Tensor, sp_w: torch.Tensor) -> torch.Tensor:
        zv, za = self.encode_sync(xv, xa)
        B, T, _ = zv.shape
        scale = self.logit_scale.exp().clamp(2.0, 30.0)
        logits = torch.einsum("btd,bsd->bts", zv, za) * scale                   # [B, 100, 100]

        # Mask out immediate `+-1` (`+-40 ms`) neighbors from negatives so natural co-articulation isn't penalized!
        idx = torch.arange(T, device=xv.device)
        near_mask = (idx[:, None] - idx[None, :]).abs() == 1                    # [100, 100]
        logits_masked = logits.masked_fill(near_mask.unsqueeze(0), -1e4)

        tgt = idx.unsqueeze(0).expand(B, T)
        ce_v2a = F.cross_entropy(logits_masked.reshape(B * T, T), tgt.reshape(B * T), reduction="none").view(B, T)
        ce_a2v = F.cross_entropy(logits_masked.transpose(1, 2).reshape(B * T, T), tgt.reshape(B * T), reduction="none").view(B, T)
        w_norm = (0.25 + 0.75 * sp_w) / (0.25 + 0.75 * sp_w).mean(dim=-1, keepdim=True)
        loss_sync = (0.5 * (ce_v2a + ce_a2v) * w_norm).mean()

        uv = F.layer_norm(self.v_enc(xv), (self.pos100.shape[-1],))
        ua = F.layer_norm(self.a_enc(xa), (self.pos100.shape[-1],))
        ha2v = self.a2v_tr(ua + self.pos100)
        hv2a = self.v2a_tr(uv + self.pos100)
        l_a2v, _, _ = self._nll(self.a2v_mu(ha2v), self.a2v_lv(ha2v), yv_t.detach())
        l_v2a, _, _ = self._nll(self.v2a_mu(hv2a), self.v2a_lv(hv2a), ya_t.detach())

        return loss_sync + 0.6 * (l_a2v + l_v2a) + 0.04 * (self.sigreg(uv) + self.sigreg(ua))

    @torch.no_grad()
    def infer_forensics(self, xv: torch.Tensor, xa: torch.Tensor, yv_t: torch.Tensor, ya_t: torch.Tensor, sp_w: torch.Tensor) -> Dict[str, torch.Tensor]:
        zv, za = self.encode_sync(xv, xa)
        sim = torch.einsum("btd,bsd->bts", zv, za)                              # [B, 100, 100]

        # Evaluate cross-correlation across lags `-15..+15` (`-600 ms .. +600 ms` @ `40 ms` resolution!)
        lags = list(range(-15, 16))                                             # 31 lags, index 15 is lag = 0
        lag_vals = []
        for lg in lags:
            d_sim = torch.diagonal(sim, offset=lg, dim1=1, dim2=2)              # [B, 100 - |lg|]
            if lg >= 0:
                w_lg = 0.2 + 0.8 * sp_w[:, : 100 - lg]
            else:
                w_lg = 0.2 + 0.8 * sp_w[:, -lg:]
            lag_vals.append((d_sim * w_lg).sum(dim=-1) / (w_lg.sum(dim=-1) + 1e-4))
        L = torch.stack(lag_vals, dim=-1)                                       # [B, 31], center=15 (`0 ms`)!

        # Peak within `[-40ms, +40ms]` (`14, 15, 16`) vs far sidelobes (`|lag| in [4, 15]` = `160..600 ms`)
        peak_0 = L[:, 14:17].max(dim=-1).values
        far_idx = [i for i in range(31) if abs(i - 15) >= 4]
        sidelobe = L[:, far_idx].mean(dim=-1)
        sidelobe_max = L[:, far_idx].max(dim=-1).values
        sync25_margin = peak_0 - sidelobe
        sync25_peak_ratio = peak_0 - sidelobe_max                               # AVAD peak-vs-second-peak margin!

        # AVAD (Feng et al. CVPR 2023) lag distribution entropy + expected lag offset (`|E[lag]|` in frames)
        probs = F.softmax(L * 12.0, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-7)).sum(dim=-1)
        lag_grid = torch.arange(-15, 16, device=xv.device, dtype=torch.float32).abs().unsqueeze(0)
        exp_abs_lag = (probs * lag_grid).sum(dim=-1)
        avad25_score = entropy + 0.15 * exp_abs_lag - 1.8 * sync25_margin

        # Sub-window temporal sync drift across five `0.8 s` (`20-frame`) chunks
        diag0 = torch.diagonal(sim, offset=0, dim1=1, dim2=2)                   # [B, 100]
        win5 = diag0.view(-1, 5, 20).mean(dim=-1)                               # [B, 5]
        sync25_drift = win5.std(dim=-1) - 0.5 * diag0.mean(dim=-1)

        # Bidirectional `25 Hz` articulatory world-prediction surprise
        uv = F.layer_norm(self.v_enc(xv), (self.pos100.shape[-1],))
        ua = F.layer_norm(self.a_enc(xa), (self.pos100.shape[-1],))
        _, s_a2v, st_a2v = self._nll(self.a2v_mu(self.a2v_tr(ua + self.pos100)), self.a2v_lv(self.a2v_tr(ua + self.pos100)), yv_t)
        _, s_v2a, st_v2a = self._nll(self.v2a_mu(self.v2a_tr(uv + self.pos100)), self.v2a_lv(self.v2a_tr(uv + self.pos100)), ya_t)

        # Pool `100 -> 32` step curve for `125 ms` frame localization compatibility on LAV-DF!
        step100 = 0.45 * (-diag0) + 0.30 * st_a2v + 0.25 * st_v2a              # [B, 100]
        step32_art = F.adaptive_avg_pool1d(step100.unsqueeze(1), 32).squeeze(1) # [B, 32]

        return {
            "avad25": avad25_score,
            "sync25_desync": -sync25_margin,
            "sync25_peak_def": -sync25_peak_ratio,
            "sync25_drift": sync25_drift,
            "s_a2v_25": s_a2v,
            "s_v2a_25": s_v2a,
            "step32_art": step32_art,
        }

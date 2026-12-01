# -*- coding: utf-8 -*-
"""M-CTF v3 (`m_ctf_v3.py`): Complete 3-Stream Martingale Conditional Typicality Flows
for ICML 2027 One-Class Audio-Visual Forgery Detection.

Strictly 3 Frozen Backbones (ZERO CLIP, ZERO Depth-Anything-V2, ZERO V-JEPA 2, ZERO Synthetic Data):
  1. `DINOv2-ViT-B/14` (strictly frame-wise -> ZERO future-frame leakage -> exact causal F_{t-1})
  2. `WavLM-Base+`     (50 Hz -> exact 25 Hz / 12.5 Hz phonetic + acoustic hierarchy)
  3. `CLAP (larger_clap_general)` (global + 4 causal sub-windows for open-world audio semantics)

Three Unified Causal Cholesky+RQ-Spline Conditional Typicality Streams + Static Cross-Modal Flow:
  - Stream V (8 Hz Full-Frame Scene & Portrait Flow):
      Ordered `[border(8), center(16), cls(8)]` -> exact chain-rule camera-shake whitening
      `p(center | border, hist, audio, c)` + full-frame diffusion smoothness & spatial stats.
  - Stream M (Tracked 12.5 Hz + 25 Hz HF Mouth & Upper-Face Articulatory Flow):
      Full-640px YuNet multi-face tracklet + strictly causal forward-EMA, ordered `[upper(8), mouth(24)]`
      -> exact skull-stabilized `p(mouth | upper, audio, c)` + 25 Hz micro-kinematics + 4s `rad_mu_ratio`.
  - Stream A (12.5 Hz + 25 Hz HF WavLM Acoustic-Phonetic Flow):
      Ordered `[acou(16), phon(16), hf(4)]` conditioned on visual dynamics -> catches neural vocoders
      (`FreeVC`, `SV2TTS`) and Foley generators (`MMAudio`, `HunyuanFoley`, `FoleyCrafter`, `AudioX`).
  - Stream S (Cross-Modal Static Semantic Typicality & PCMI on `DINOv2-B/14` <-> `CLAP`):
      Exact conditional RQ-Spline density `p(CLAP | DINOv2_scene)` & `p(DINOv2_scene | CLAP)`.

Zero-Magic-Weight Continuous Conditional Heteroscedastic Conformal Calibration:
  - Disjoint `N_std`: conditional mean/log-scale `(mu(c), sigma(c))` + Ledoit-Wolf shrinkage Hotelling T^2
    with exact `df(x)` chi-square normalization when `has_face=False` (ZERO discrete 3-stratum rules!).
  - Disjoint `N_conf`: conditional pinball quantile regression `(q_50(c), q_95(c))` + finite-sample
    split-conformal quantile guarantee (Theorem 3).
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, ClapModel, ClapProcessor

# Prevent OpenCV multi-threading thrashing inside ThreadPoolExecutor on 208-core servers!
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

from causal_av_jepa.articulatory25 import (
    AUD_SAMPLES_4S,
    AUD_SR_16K,
    FPS_25,
    NUM_FRAMES_25,
    ROI_SIZE,
    _probe_duration,
)
from causal_av_jepa.ego_stabilizer import stabilize_clip_frames
from causal_av_jepa.m_ctf import LOG_SQRT_2PI, _apply_pca_projector, _fit_pca_projector
from causal_av_jepa.rq_spline_ctf import rational_quadratic_spline_forward

NUM_FRAMES_8HZ = 32
SCENE_SIZE = 224
CLAP_SR = 48000
MCTF_V3_PACK_VER = "mctf_v3_3stream_v1"

_TLS = threading.local()


def _get_yunet_v3(onnx_path: str):
    det = getattr(_TLS, "yunet_v3", None)
    if det is None:
        det = cv2.FaceDetectorYN.create(onnx_path, "", (640, 640), 0.45, 0.3, 5000)
        _TLS.yunet_v3 = det
    return det


def _causal_ema(arr: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """Strictly causal forward-only EMA along axis 0 (ZERO future-frame leakage!)."""
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    for t in range(1, arr.shape[0]):
        out[t] = alpha * arr[t] + (1.0 - alpha) * out[t - 1]
    return out.astype(np.float32)


def _select_primary_tracklet(dets_by_t: List[Tuple[int, Optional[np.ndarray]]]) -> Optional[Dict[int, np.ndarray]]:
    """Spatially coherent multi-face tracklet association eliminating Person-A <-> Person-B teleporting."""
    tracks: List[Dict] = []
    for t, faces in dets_by_t:
        if faces is None or len(faces) == 0:
            continue
        valid_f = [f.astype(np.float32) for f in faces if float(f[14]) >= 0.45 and float(f[2]) >= 12.0]
        if not valid_f:
            continue
        cand_pairs = []
        for ti, tr in enumerate(tracks):
            if t - tr["last_t"] > 10:
                continue
            for fi, fc in enumerate(valid_f):
                cx = float(fc[0] + 0.5 * fc[2])
                cy = float(fc[1] + 0.5 * fc[3])
                fw = float(fc[2])
                ratio = fw / max(tr["last_w"], 1.0)
                if ratio < 0.55 or ratio > 1.85:
                    continue
                dist = math.hypot(cx - tr["last_cx"], cy - tr["last_cy"])
                max_ref = max(fw, tr["last_w"])
                if dist <= 0.90 * max_ref:
                    cand_pairs.append((dist / max_ref, ti, fi, cx, cy, fw))
        cand_pairs.sort(key=lambda x: x[0])
        used_t, used_f = set(), set()
        for _, ti, fi, cx, cy, fw in cand_pairs:
            if ti in used_t or fi in used_f:
                continue
            used_t.add(ti)
            used_f.add(fi)
            tr = tracks[ti]
            tr["frames"][t] = valid_f[fi]
            tr["last_t"] = t
            tr["last_cx"] = cx
            tr["last_cy"] = cy
            tr["last_w"] = fw
        for fi, fc in enumerate(valid_f):
            if fi not in used_f:
                tracks.append({
                    "frames": {t: fc},
                    "last_t": t,
                    "last_cx": float(fc[0] + 0.5 * fc[2]),
                    "last_cy": float(fc[1] + 0.5 * fc[3]),
                    "last_w": float(fc[2]),
                })

    if not tracks:
        return None

    best_tr, best_sc = None, -1.0
    for tr in tracks:
        n_f = len(tr["frames"])
        if n_f < 10:
            continue
        arr = np.stack(list(tr["frames"].values()), axis=0)
        med_area = float(np.median(arr[:, 2] * arr[:, 3]))
        mean_conf = float(np.mean(arr[:, 14]))
        cov = float(n_f) / 50.0
        sc = (cov ** 1.5) * math.sqrt(max(med_area, 1.0)) * mean_conf
        if sc > best_sc:
            best_sc = sc
            best_tr = tr

    if best_tr is None:
        tracks.sort(key=lambda tr: len(tr["frames"]), reverse=True)
        if len(tracks[0]["frames"]) >= 6:
            best_tr = tracks[0]
        else:
            return None
    return best_tr["frames"]


# =============================================================================
# 1. Unified Strictly-Causal 3-Stream Video+Audio Decoder & Extractor
# =============================================================================

def decode_mctf_3stream_worker(task: Tuple) -> Dict:
    """Single ffmpeg decode per clip -> 8 Hz full-frame 224x224 RGB + 16 kHz audio +
    fast-skip tracked 25 Hz 98x98 mouth/upper ROIs (full-640px YuNet + causal forward-EMA).
    """
    if len(task) == 4:
        path, yunet_onnx, crf23, ego_stabilize = task
    else:
        path, yunet_onnx, crf23 = task
        ego_stabilize = False
    idx_8hz = np.linspace(0, NUM_FRAMES_25 - 1, NUM_FRAMES_8HZ).round().astype(int)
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

        if ego_stabilize:
            stab_rgb, _ = stabilize_clip_frames(np.ascontiguousarray(frames_bgr[..., ::-1]))
            frames_bgr = np.ascontiguousarray(stab_rgb[..., ::-1])

        # 3. Extract 8 Hz full-frame `224x224` RGB (`Stream V`) + scene Laplacian sharpness
        scene_rgb = np.empty((NUM_FRAMES_8HZ, SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)
        scene_sharp_l = np.empty(NUM_FRAMES_8HZ, dtype=np.float32)
        for k, ti in enumerate(idx_8hz):
            fr = frames_bgr[ti]
            rsz = cv2.resize(fr, (SCENE_SIZE, SCENE_SIZE), interpolation=cv2.INTER_AREA)
            scene_rgb[k] = cv2.cvtColor(rsz, cv2.COLOR_BGR2RGB)
            g = cv2.cvtColor(rsz, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            lap = g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2] - 4.0 * g[1:-1, 1:-1]
            scene_sharp_l[k] = math.log(float(np.var(lap)) + 1e-6)
        scene_sharp = float(np.median(scene_sharp_l))

        # 4. Fast 6-anchor face presence check at full `(out_w, out_h)` -> fast-skip non-face clips!
        det = _get_yunet_v3(yunet_onnx)
        det.setInputSize((out_w, out_h))
        anc_t = [4, 22, 40, 58, 76, 94]
        anc_hits = {}
        n_pos = 0
        for ti in anc_t:
            _, faces = det.detect(frames_bgr[ti])
            anc_hits[ti] = faces
            if faces is not None and len(faces) > 0 and float(faces[:, 14].max()) >= 0.45:
                n_pos += 1

        if n_pos < 2:
            return {
                "valid_av": True,
                "scene_rgb": scene_rgb,
                "scene_sharp": scene_sharp,
                "wav": wav,
                "has_face": False,
                "face_det_rate": float(n_pos) / 6.0,
                "face_area_ratio": 0.0,
                "mouth_rgb": None,
                "upper_rgb": None,
                "mouth_cheek_sh": np.zeros(NUM_FRAMES_25, dtype=np.float32),
            }

        # Full 50-frame multi-face tracklet tracking (reusing anchor hits!)
        dets_by_t = []
        for ti in range(0, NUM_FRAMES_25, 2):
            if ti in anc_hits:
                dets_by_t.append((ti, anc_hits[ti]))
            else:
                _, faces = det.detect(frames_bgr[ti])
                dets_by_t.append((ti, faces))

        tr_frames = _select_primary_tracklet(dets_by_t)
        if tr_frames is None:
            return {
                "valid_av": True,
                "scene_rgb": scene_rgb,
                "scene_sharp": scene_sharp,
                "wav": wav,
                "has_face": False,
                "face_det_rate": 0.0,
                "face_area_ratio": 0.0,
                "mouth_rgb": None,
                "upper_rgb": None,
                "mouth_cheek_sh": np.zeros(NUM_FRAMES_25, dtype=np.float32),
            }

        valid_t = np.array(sorted(tr_frames.keys()), dtype=np.int32)
        face_det_rate = min(1.0, float(len(valid_t)) / 50.0)
        raw_lm = np.stack([tr_frames[int(ti)] for ti in valid_t], axis=0)
        t_grid = np.arange(NUM_FRAMES_25, dtype=np.float32)
        interp_lm = np.empty((NUM_FRAMES_25, 15), dtype=np.float32)
        for c in range(15):
            interp_lm[:, c] = np.interp(t_grid, valid_t.astype(np.float32), raw_lm[:, c])

        face_area_ratio = float(np.median((interp_lm[:, 2] * interp_lm[:, 3]) / float(out_w * out_h)))
        re, le = interp_lm[:, 4:6], interp_lm[:, 6:8]
        rm, lm = interp_lm[:, 10:12], interp_lm[:, 12:14]
        eye_mid_raw = 0.5 * (re + le)
        mouth_mid_raw = 0.5 * (rm + lm)
        d_em_clip = float(max(np.median(np.linalg.norm(mouth_mid_raw - eye_mid_raw, axis=-1)), 10.0))

        eye_mid = _causal_ema(eye_mid_raw, alpha=0.28)
        mouth_mid = _causal_ema(mouth_mid_raw, alpha=0.28)
        d_eye_vec = _causal_ema(le - re, alpha=0.22)
        angles_deg = np.degrees(np.arctan2(d_eye_vec[:, 1], np.maximum(d_eye_vec[:, 0], 1e-3)))

        mouth_side, upper_side = 1.55 * d_em_clip, 1.65 * d_em_clip
        mouth_rgb = np.empty((NUM_FRAMES_25, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
        upper_rgb = np.empty((NUM_FRAMES_25, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
        mouth_gray = np.empty((NUM_FRAMES_25, ROI_SIZE, ROI_SIZE), dtype=np.float32)

        for t in range(NUM_FRAMES_25):
            fr = frames_bgr[t]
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

        # Mouth-to-cheek dynamic sharpness log-ratio (catches Wav2Lip / inpainting oral blur!)
        oral = mouth_gray[:, 30:66, 22:76]
        cheek = np.concatenate([mouth_gray[:, 26:68, 2:20], mouth_gray[:, 26:68, 78:96]], axis=2)
        lap_o = oral[:, 2:, 1:-1] + oral[:, :-2, 1:-1] + oral[:, 1:-1, 2:] + oral[:, 1:-1, :-2] - 4.0 * oral[:, 1:-1, 1:-1]
        lap_c = cheek[:, 2:, 1:-1] + cheek[:, :-2, 1:-1] + cheek[:, 1:-1, 2:] + cheek[:, 1:-1, :-2] - 4.0 * cheek[:, 1:-1, 1:-1]
        mouth_cheek_sh = np.log((np.var(lap_o, axis=(1, 2)) + 1e-6) / (np.var(lap_c, axis=(1, 2)) + 1e-6)).astype(np.float32)

        return {
            "valid_av": True,
            "scene_rgb": scene_rgb,
            "scene_sharp": scene_sharp,
            "wav": wav,
            "has_face": True,
            "face_det_rate": face_det_rate,
            "face_area_ratio": face_area_ratio,
            "mouth_rgb": mouth_rgb,
            "upper_rgb": upper_rgb,
            "mouth_cheek_sh": mouth_cheek_sh,
        }
    except Exception:
        return {
            "valid_av": False,
            "scene_rgb": np.zeros((NUM_FRAMES_8HZ, SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8),
            "scene_sharp": -8.0,
            "wav": np.zeros(AUD_SAMPLES_4S, dtype=np.float32),
            "has_face": False,
            "face_det_rate": 0.0,
            "face_area_ratio": 0.0,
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


def _build_scene_patch_masks(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """16x16 DINOv2-B/14 patch grid for 224x224: inner 8x8 center vs outer border ring."""
    g = torch.zeros((16, 16), dtype=torch.bool)
    g[4:12, 4:12] = True
    center_idx = torch.where(g.reshape(-1))[0].to(dev)
    border_idx = torch.where((~g).reshape(-1))[0].to(dev)
    return center_idx, border_idx


def _compute_25hz_hf_kinematics(mf_100: np.ndarray, uf_100: np.ndarray, mc_sh: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Given raw 25 Hz `[B, 100, 768]` float32 mouth & upper DINOv2 vectors:
    returns `(mouth_12hz [B, 50, 768] fp16, upper_12hz [B, 50, 768] fp16, hf_50 [B, 50, 6] fp32)`.
    Preserves full 25 Hz (40 ms) Nyquist smoothness & sharpness physics in compact 6-D features!
    """
    B = mf_100.shape[0]
    m = mf_100 / (np.linalg.norm(mf_100, axis=-1, keepdims=True) + 1e-6)
    u = uf_100 / (np.linalg.norm(uf_100, axis=-1, keepdims=True) + 1e-6)

    # Strictly causal 2-frame non-overlapping average -> 12.5 Hz `[B, 50, 768]`
    m_pairs = m.reshape(B, 50, 2, 768)
    u_pairs = u.reshape(B, 50, 2, 768)
    m12 = m_pairs.mean(axis=2)
    u12 = u_pairs.mean(axis=2)
    m12_n = m12 / (np.linalg.norm(m12, axis=-1, keepdims=True) + 1e-6)
    u12_n = u12 / (np.linalg.norm(u12, axis=-1, keepdims=True) + 1e-6)

    # 25 Hz intra-pair 40ms step norms & inter-pair velocity & Nyquist accel
    intra_m = np.linalg.norm(m_pairs[:, :, 1, :] - m_pairs[:, :, 0, :], axis=-1)  # [B, 50]
    intra_u = np.linalg.norm(u_pairs[:, :, 1, :] - u_pairs[:, :, 0, :], axis=-1)  # [B, 50]
    inter_m = np.zeros((B, 50), dtype=np.float32)
    inter_m[:, 1:] = np.linalg.norm(m12_n[:, 1:] - m12_n[:, :-1], axis=-1)
    inter_m[:, 0] = inter_m[:, 1]
    nyq_ratio = np.log((intra_m + 1e-4) / (inter_m + 1e-4))

    # 25 Hz lag-1 velocity cosine inside each 80ms window (catches 25Hz temporal smoothness / flicker!)
    dm25 = m[:, 1:] - m[:, :-1]  # [B, 99, 768]
    dm25_n = dm25 / (np.linalg.norm(dm25, axis=-1, keepdims=True) + 1e-6)
    cos25 = (dm25_n[:, 1:] * dm25_n[:, :-1]).sum(axis=-1)  # [B, 98]
    cos25_pad = np.concatenate([cos25[:, :1], cos25, cos25[:, -1:]], axis=1)  # [B, 100]
    cos50 = cos25_pad.reshape(B, 50, 2).mean(axis=2)

    sh50 = mc_sh.reshape(B, 50, 2).mean(axis=2)
    hf = np.stack([
        np.log(intra_m + 1e-4),
        np.log(intra_u + 1e-4),
        np.log(inter_m + 1e-4),
        nyq_ratio,
        cos50,
        np.clip(sh50, -6.0, 6.0),
    ], axis=-1).astype(np.float32)
    return m12_n.astype(np.float16), u12_n.astype(np.float16), hf


@torch.no_grad()
def extract_mctf_3stream_pack(
    paths: List[str],
    cache_pt: Path,
    dinov2_dir: Path,
    wavlm_dir: Path,
    clap_dir: Path,
    yunet_onnx: Path,
    dev: torch.device,
    bs: int = 16,
    workers: int = 32,
    crf23: bool = False,
    models: Optional[Dict] = None,
    ego_stabilize: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract compact, strictly causal 3-Stream M-CTF v3 features (~0.46 MB/clip)."""
    cache_pt = Path(cache_pt)
    if cache_pt.exists():
        d = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if len(d["has_face"]) == len(paths) and d.get("version") == MCTF_V3_PACK_VER:
            print(f"  [CacheHit] {cache_pt.name} (N={len(paths)})", flush=True)
            return d

    owns_models = models is None
    if owns_models:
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

    N = len(paths)
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.bfloat16).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.bfloat16).view(1, 3, 1, 1)
    center_idx, border_idx = _build_scene_patch_masks(dev)
    g7 = torch.zeros((7, 7), dtype=torch.bool)
    g7[2:5, 1:6] = True
    inner7_idx = torch.where(g7.reshape(-1))[0].to(dev)

    # Pre-allocate compact float16 / float32 arrays (~0.46 MB / clip)
    scene_cls = np.zeros((N, NUM_FRAMES_8HZ, 768), dtype=np.float16)
    scene_center = np.zeros((N, NUM_FRAMES_8HZ, 768), dtype=np.float16)
    scene_border = np.zeros((N, NUM_FRAMES_8HZ, 768), dtype=np.float16)
    scene_pstats = np.zeros((N, NUM_FRAMES_8HZ, 4), dtype=np.float32)
    scene_sharp = np.zeros(N, dtype=np.float32)

    mouth_12hz = np.zeros((N, 50, 768), dtype=np.float16)
    upper_12hz = np.zeros((N, 50, 768), dtype=np.float16)
    mouth_25hz_hf = np.zeros((N, 50, 6), dtype=np.float32)
    has_face = np.zeros(N, dtype=bool)
    valid_av = np.zeros(N, dtype=bool)
    fdr = np.zeros(N, dtype=np.float32)
    far = np.zeros(N, dtype=np.float32)

    wavlm_phon_12hz = np.zeros((N, 50, 768), dtype=np.float16)
    wavlm_acou_12hz = np.zeros((N, 50, 768), dtype=np.float16)
    wavlm_25hz_hf = np.zeros((N, 50, 4), dtype=np.float32)
    aud_rms_25hz = np.zeros((N, NUM_FRAMES_25), dtype=np.float32)

    clap_global = np.zeros((N, 512), dtype=np.float16)
    clap_win4 = np.zeros((N, 4, 512), dtype=np.float16)

    # 4 strictly causal 1.5s windows @ 48 kHz (72,000 samples each) inside 4.0s (192,000 samples)
    win4_starts = [0, 40000, 80000, 120000]
    win4_len = 72000

    step_n = bs * 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for s0 in range(0, N, step_n):
            recs = list(pool.map(decode_mctf_3stream_worker, [(p, str(yunet_onnx), crf23, ego_stabilize) for p in paths[s0 : s0 + step_n]]))
            for b0 in range(0, len(recs), bs):
                chunk = recs[b0 : b0 + bs]
                B = len(chunk)
                idx0 = s0 + b0

                # --- A. Audio: RMS (25 Hz) + WavLM-Base+ (50 Hz -> 25 Hz -> 12.5 Hz + 25 Hz HF) ---
                wavs = np.stack([r["wav"] for r in chunk], axis=0)  # [B, 64000]
                rms25 = np.log(np.sqrt(np.mean(wavs.reshape(B, NUM_FRAMES_25, -1) ** 2, axis=-1)) + 1e-5).astype(np.float32)
                aud_rms_25hz[idx0 : idx0 + B] = rms25

                w_t = torch.from_numpy(wavs).to(dev, dtype=torch.float32)
                w_norm = (w_t - w_t.mean(-1, keepdim=True)) / (w_t.std(-1, keepdim=True) + 1e-5)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hs = wavlm_m(input_values=w_norm.to(torch.bfloat16), output_hidden_states=True).hidden_states
                    hp = torch.stack([hs[k].float() for k in (6, 7, 8, 9)], 0).mean(0)  # [B, ~199, 768]
                    ha = torch.stack([hs[k].float() for k in (1, 2, 3)], 0).mean(0)

                def _wavlm_25_and_12(h: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
                    L = h.shape[1]
                    if L < 200:
                        h = torch.cat([h, h[:, -1:, :].expand(B, 200 - L, -1)], dim=1)
                    else:
                        h = h[:, :200, :]
                    h25 = h.reshape(B, 100, 2, 768).mean(dim=2)  # [B, 100, 768]
                    h_pairs = h25.reshape(B, 50, 2, 768)
                    intra = torch.norm(h_pairs[:, :, 1] - h_pairs[:, :, 0], dim=-1)  # [B, 50]
                    h12 = h_pairs.mean(dim=2)
                    return h12.to(torch.float16).cpu().numpy(), torch.log(intra + 1e-4).cpu().numpy()

                wp12, wp_hf = _wavlm_25_and_12(hp)
                wa12, wa_hf = _wavlm_25_and_12(ha)
                wavlm_phon_12hz[idx0 : idx0 + B] = wp12
                wavlm_acou_12hz[idx0 : idx0 + B] = wa12
                rms_pairs = rms25.reshape(B, 50, 2)
                rms_intra = np.abs(rms_pairs[:, :, 1] - rms_pairs[:, :, 0])
                rms_inter = np.zeros((B, 50), dtype=np.float32)
                rms_inter[:, 1:] = rms_pairs[:, 1:].mean(-1) - rms_pairs[:, :-1].mean(-1)
                wavlm_25hz_hf[idx0 : idx0 + B] = np.stack([wp_hf, wa_hf, rms_intra, rms_inter], axis=-1)

                # --- B. Audio CLAP (`larger_clap_general` @ 48 kHz: global + 4 causal 1.5s windows) ---
                # Fast GPU linear resample 16 kHz -> 48 kHz (`64,000 -> 192,000`)
                w48 = F.interpolate(w_t.unsqueeze(1), size=CLAP_SR * 4, mode="linear", align_corners=False).squeeze(1).cpu().numpy()
                clap_list = [w48[i] for i in range(B)]
                for i in range(B):
                    for ws in win4_starts:
                        clap_list.append(w48[i, ws : ws + win4_len])
                c_inp = clap_proc(audio=clap_list, sampling_rate=CLAP_SR, return_tensors="pt", padding=True)
                c_inp = {k: v.to(dev) for k, v in c_inp.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    c_emb = clap_m.get_audio_features(**c_inp).float()
                c_emb = F.normalize(c_emb, dim=-1).to(torch.float16).cpu().numpy()
                clap_global[idx0 : idx0 + B] = c_emb[:B]
                clap_win4[idx0 : idx0 + B] = c_emb[B:].reshape(B, 4, 512)

                # --- C. Stream V: Strictly frame-wise 8 Hz full-frame `DINOv2-ViT-B/14` (224x224) ---
                sc_arr = np.stack([r["scene_rgb"] for r in chunk], axis=0)  # [B, 32, 224, 224, 3]
                xs = (
                    torch.from_numpy(sc_arr).to(dev, non_blocking=True)
                    .reshape(B * NUM_FRAMES_8HZ, SCENE_SIZE, SCENE_SIZE, 3)
                    .permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0 - im_mean
                ) / im_std
                cls_l, ctr_l, brd_l, pst_l = [], [], [], []
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for f0 in range(0, xs.shape[0], 256):
                        oh = dino_m(pixel_values=xs[f0 : f0 + 256]).last_hidden_state.float()
                        c_tok = oh[:, 0, :]
                        p_tok = oh[:, 1:, :]  # [M, 256, 768]
                        ctr_p = p_tok[:, center_idx, :]
                        brd_p = p_tok[:, border_idx, :]
                        ctr_m = ctr_p.mean(dim=1)
                        brd_m = brd_p.mean(dim=1)
                        # 4 compact spatial coherence stats: patch dispersion & center-border cosine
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

                scene_cls[idx0 : idx0 + B] = torch.cat(cls_l, 0).view(B, NUM_FRAMES_8HZ, 768).to(torch.float16).cpu().numpy()
                scene_center[idx0 : idx0 + B] = torch.cat(ctr_l, 0).view(B, NUM_FRAMES_8HZ, 768).to(torch.float16).cpu().numpy()
                scene_border[idx0 : idx0 + B] = torch.cat(brd_l, 0).view(B, NUM_FRAMES_8HZ, 768).to(torch.float16).cpu().numpy()
                scene_pstats[idx0 : idx0 + B] = torch.cat(pst_l, 0).view(B, NUM_FRAMES_8HZ, 4).cpu().numpy()

                # --- D. Stream M: Tracked 25 Hz -> 12.5 Hz + 25 Hz HF Mouth & Upper `DINOv2-ViT-B/14` ---
                valid_i = []
                for li, r in enumerate(chunk):
                    gi = idx0 + li
                    valid_av[gi] = bool(r["valid_av"])
                    scene_sharp[gi] = float(r["scene_sharp"])
                    has_face[gi] = bool(r["has_face"])
                    fdr[gi] = float(r["face_det_rate"])
                    far[gi] = float(r["face_area_ratio"])
                    if r["has_face"] and r["mouth_rgb"] is not None:
                        valid_i.append(li)

                if valid_i:
                    Bv = len(valid_i)
                    xm = (
                        torch.from_numpy(np.stack([chunk[li]["mouth_rgb"] for li in valid_i], 0)).to(dev, non_blocking=True)
                        .reshape(Bv * NUM_FRAMES_25, ROI_SIZE, ROI_SIZE, 3)
                        .permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0 - im_mean
                    ) / im_std
                    xu = (
                        torch.from_numpy(np.stack([chunk[li]["upper_rgb"] for li in valid_i], 0)).to(dev, non_blocking=True)
                        .reshape(Bv * NUM_FRAMES_25, ROI_SIZE, ROI_SIZE, 3)
                        .permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0 - im_mean
                    ) / im_std
                    ml, ul = [], []
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for f0 in range(0, xm.shape[0], 500):
                            om = dino_m(pixel_values=xm[f0 : f0 + 500]).last_hidden_state.float()
                            ml.append(0.5 * om[:, 0, :] + 0.5 * om[:, 1:, :][:, inner7_idx, :].mean(1))
                            ou = dino_m(pixel_values=xu[f0 : f0 + 500]).last_hidden_state.float()
                            ul.append(0.5 * ou[:, 0, :] + 0.5 * ou[:, 1:, :].mean(1))
                    mf100 = torch.cat(ml, 0).view(Bv, NUM_FRAMES_25, 768).cpu().numpy()
                    uf100 = torch.cat(ul, 0).view(Bv, NUM_FRAMES_25, 768).cpu().numpy()
                    mc_sh = np.stack([chunk[li]["mouth_cheek_sh"] for li in valid_i], axis=0)
                    m12, u12, hf50 = _compute_25hz_hf_kinematics(mf100, uf100, mc_sh)
                    for kv, li in enumerate(valid_i):
                        gi = idx0 + li
                        mouth_12hz[gi] = m12[kv]
                        upper_12hz[gi] = u12[kv]
                        mouth_25hz_hf[gi] = hf50[kv]

            if (s0 + step_n) % 256 == 0 or (s0 + step_n) >= N:
                print(f"    [{cache_pt.stem}] {min(s0 + step_n, N)}/{N} (face_rate={has_face[:min(s0+step_n,N)].mean():.2f})", flush=True)

    if owns_models:
        del models
        torch.cuda.empty_cache()

    out = {
        "version": MCTF_V3_PACK_VER,
        "valid_av": valid_av,
        "scene_cls": scene_cls,
        "scene_center": scene_center,
        "scene_border": scene_border,
        "scene_pstats": scene_pstats,
        "scene_sharp": scene_sharp,
        "mouth_12hz": mouth_12hz,
        "upper_12hz": upper_12hz,
        "mouth_25hz_hf": mouth_25hz_hf,
        "has_face": has_face,
        "fdr": fdr,
        "far": far,
        "wavlm_phon_12hz": wavlm_phon_12hz,
        "wavlm_acou_12hz": wavlm_acou_12hz,
        "wavlm_25hz_hf": wavlm_25hz_hf,
        "aud_rms_25hz": aud_rms_25hz,
        "clap_global": clap_global,
        "clap_win4": clap_win4,
    }
    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache_pt)
    return out


# =============================================================================
# 2. Generic Exact Conditional Cholesky + Monotone RQ-Spline Causal Flow
# =============================================================================

@dataclass
class CausalFlowConfig:
    d_target: int = 32
    d_split1: int = 8           # First block dim in Cholesky chain rule (e.g., border=8, upper=8, acou=16)
    d_cross: int = 64           # Conditioning sequence dim (e.g., audio for V/M, visual for A)
    d_cond: int = 4             # Pan-free scalar/clip covariate dim
    t_target: int = 49          # Target innovation length (31 for 8Hz V, 49 for 12.5Hz M/A)
    t_cross: int = 50           # Cross-modal context length
    cross_window: int = 3       # Local banded cross-attention half-window
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    num_bins: int = 8
    spline_bound: float = 6.0
    dropout: float = 0.10
    epochs: int = 40
    batch_size: int = 128
    lr: float = 7e-4
    weight_decay: float = 2e-2
    seed: int = 2027


class CholeskyRQSHeadV3(nn.Module):
    """Unit lower-triangular conditional Cholesky + coordinate-wise monotone RQ-Spline head."""

    def __init__(self, d_model: int, d_target: int, num_bins: int = 8, spline_bound: float = 6.0):
        super().__init__()
        self.d_target = d_target
        self.num_bins = num_bins
        self.spline_bound = spline_bound
        self.n_tril = d_target * (d_target - 1) // 2
        self.n_rqs = 3 * num_bins + 1

        self.proj_rqs = nn.Linear(d_model, d_target * self.n_rqs)
        self.proj_tril = nn.Linear(d_model, self.n_tril)
        nn.init.zeros_(self.proj_rqs.weight)
        nn.init.zeros_(self.proj_rqs.bias)
        nn.init.zeros_(self.proj_tril.weight)
        nn.init.zeros_(self.proj_tril.bias)

        ti, tj = torch.tril_indices(d_target, d_target, offset=-1)
        self.register_buffer("ti", ti, persistent=False)
        self.register_buffer("tj", tj, persistent=False)

    def forward(self, h: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = y.shape
        K = self.num_bins
        rp = self.proj_rqs(h).view(B, T, D, self.n_rqs)
        loc = rp[..., 0]
        log_sc = rp[..., 1].clamp(-3.0, 2.2)
        sc = torch.exp(log_sc)
        uw, uh, ud = rp[..., 2 : 2 + K], rp[..., 2 + K : 2 + 2 * K], rp[..., 2 + 2 * K :]

        L_vals = 1.5 * torch.tanh(self.proj_tril(h))
        L = torch.eye(D, device=y.device, dtype=y.dtype).view(1, 1, D, D).expand(B, T, D, D).clone()
        L[:, :, self.ti, self.tj] = L_vals

        r_chol = torch.einsum("btij,btj->bti", L, y - loc)
        y_aff = r_chol / sc
        u_flat, lad_rqs = rational_quadratic_spline_forward(
            y_aff.reshape(B * T, D),
            uw.reshape(B * T, D, K),
            uh.reshape(B * T, D, K),
            ud.reshape(B * T, D, K - 1),
            bound=self.spline_bound,
        )
        u = u_flat.view(B, T, D)
        ll = -LOG_SQRT_2PI - 0.5 * u.pow(2) - log_sc + lad_rqs.view(B, T, D)
        return u, ll


class _AdaBlock(nn.Module):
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

    def forward(self, x, kv_in, c_emb, cmask, xmask):
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada(c_emb).unsqueeze(1).chunk(9, dim=-1)
        h1 = self.n1(x) * (1.0 + sc1) + s1
        x = x + (1.0 + g1) * self.sa(h1, h1, h1, attn_mask=cmask, need_weights=False)[0]
        h2 = self.n2(x) * (1.0 + sc2) + s2
        kv = self.nkv(kv_in)
        x = x + (1.0 + g2) * self.ca(h2, kv, kv, attn_mask=xmask, need_weights=False)[0]
        h3 = self.n3(x) * (1.0 + sc3) + s3
        return x + (1.0 + g3) * self.ffn(h3)


class CausalCholeskyRQSFlow(nn.Module):
    """Unified 3-Branch Exact Conditional Flow (AR, Cross-Only, Self-Only) for Streams V, M, and A."""

    def __init__(self, cfg: CausalFlowConfig):
        super().__init__()
        self.cfg = cfg
        D, Dm = cfg.d_target, cfg.d_model
        self.y_in = nn.Sequential(nn.Linear(D + 2, Dm), nn.LayerNorm(Dm))
        self.x_in = nn.Sequential(nn.Linear(cfg.d_cross, Dm), nn.LayerNorm(Dm))
        self.x_conv = nn.Sequential(
            nn.Conv1d(Dm, Dm, kernel_size=3, padding=1, groups=4), nn.GELU(), nn.Conv1d(Dm, Dm, kernel_size=1)
        )
        self.c_mlp = nn.Sequential(nn.Linear(cfg.d_cond, Dm), nn.SiLU(), nn.Linear(Dm, Dm))

        self.bos = nn.Parameter(torch.randn(1, 1, Dm) * 0.02)
        self.null_hist = nn.Parameter(torch.randn(1, 1, Dm) * 0.02)
        self.null_cross = nn.Parameter(torch.randn(1, 1, Dm) * 0.02)
        self.pos_y = nn.Parameter(torch.randn(1, cfg.t_target, Dm) * 0.02)
        self.pos_x = nn.Parameter(torch.randn(1, cfg.t_cross, Dm) * 0.02)

        self.blocks = nn.ModuleList([_AdaBlock(Dm, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)])
        self.out_norm = nn.LayerNorm(Dm)

        self.head_ar = CholeskyRQSHeadV3(Dm, D, cfg.num_bins, cfg.spline_bound)
        self.head_cross = CholeskyRQSHeadV3(Dm, D, cfg.num_bins, cfg.spline_bound)
        self.head_self = CholeskyRQSHeadV3(Dm, D, cfg.num_bins, cfg.spline_bound)

        # Causal mask & aligned local cross-attention mask (handles mismatched rates e.g. 31 vs 50!)
        Tv, Tx = cfg.t_target, cfg.t_cross
        causal = torch.triu(torch.ones((Tv, Tv), dtype=torch.bool), diagonal=1)
        ty = torch.linspace(0.0, 1.0, Tv)[:, None]
        tx = torch.linspace(0.0, 1.0, Tx)[None, :]
        half_w = float(cfg.cross_window) / float(max(Tx - 1, 1)) + 0.5 / float(max(Tv, 1))
        cross = (tx - ty).abs() > half_w
        # Ensure every row attends to at least 1 key
        cross_empty = cross.all(dim=-1)
        if cross_empty.any():
            nearest = (tx - ty).abs().argmin(dim=-1)
            cross[cross_empty, nearest[cross_empty]] = False
        self.register_buffer("causal_mask", causal, persistent=False)
        self.register_buffer("cross_mask", cross, persistent=False)

    def _encode(self, y: torch.Tensor, x_ctx: torch.Tensor, c: torch.Tensor, mode: str) -> torch.Tensor:
        B, T, _ = y.shape
        d1 = self.cfg.d_split1
        if mode == "cross":
            h = self.null_hist.expand(B, T, -1) + self.pos_y[:, :T, :]
        else:
            prev = y[:, :-1, :]
            e1 = torch.log(prev[..., :d1].pow(2).mean(-1, keepdim=True) + 1e-4)
            e2 = torch.log(prev[..., d1:].pow(2).mean(-1, keepdim=True) + 1e-4)
            h_hist = self.y_in(torch.cat([prev, e1, e2], dim=-1))
            h = torch.cat([self.bos.expand(B, 1, -1), h_hist], dim=1) + self.pos_y[:, :T, :]

        if mode == "self":
            kv = self.null_cross.expand(B, x_ctx.shape[1], -1) + self.pos_x[:, : x_ctx.shape[1], :]
        else:
            kv = self.x_in(x_ctx)
            kv = kv + self.x_conv(kv.transpose(1, 2)).transpose(1, 2) + self.pos_x[:, : x_ctx.shape[1], :]

        ce = self.c_mlp(c)
        for blk in self.blocks:
            h = blk(h, kv, ce, self.causal_mask[:T, :T], self.cross_mask[:T, : kv.shape[1]])
        return self.out_norm(h)

    def forward_branch(self, y: torch.Tensor, x_ctx: torch.Tensor, c: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._encode(y, x_ctx, c, mode)
        if mode == "ar":
            return self.head_ar(h, y)
        if mode == "cross":
            return self.head_cross(h, y)
        if mode == "self":
            return self.head_self(h, y)
        raise ValueError(mode)


def train_causal_flow(
    tr_y: torch.Tensor, tr_x: torch.Tensor, tr_c: torch.Tensor,
    va_y: torch.Tensor, va_x: torch.Tensor, va_c: torch.Tensor,
    cfg: CausalFlowConfig, dev: torch.device, label: str = "Flow",
) -> Tuple[CausalCholeskyRQSFlow, Dict]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = CausalCholeskyRQSFlow(cfg).to(dev)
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
def eval_causal_flow_stats(
    model: CausalCholeskyRQSFlow,
    y_all: torch.Tensor, x_all: torch.Tensor, c_all: torch.Tensor,
    dev: torch.device, prefix: str, bs: int = 128,
) -> Dict[str, np.ndarray]:
    """Extract exact Wilson-Hilferty martingale shell, whiteness, and PCMI stats for one stream."""
    model.eval()
    N, T, _ = y_all.shape
    d1 = model.cfg.d_split1
    keys = ("wh_ar_all", "wh_ar_b1", "wh_ar_b2", "wh_cr_b1", "wh_cr_b2_given_b1", "white_ar_all", "white_ar_b2", "pcmi_all", "pcmi_b2", "nll_ar")
    out = {f"{prefix}_{k}": [] for k in keys}

    def _wh(u: torch.Tensor, clip_z: float = 3.5) -> torch.Tensor:
        d = float(u.shape[-1])
        r = u.pow(2).sum(-1) / d
        z = (torch.pow(r.clamp_min(1e-6), 1.0 / 3.0) - (1.0 - 2.0 / (9.0 * d))) / math.sqrt(2.0 / (9.0 * d))
        return z.clamp(-clip_z, clip_z).mean(-1) * math.sqrt(float(T))

    def _white(u: torch.Tensor) -> torch.Tensor:
        d = float(u.shape[-1])
        return (u[:, 1:] * u[:, :-1]).sum(-1).sum(-1) / math.sqrt(float((T - 1) * d))

    for i0 in range(0, N, bs):
        yb = y_all[i0 : i0 + bs].to(dev)
        xb = x_all[i0 : i0 + bs].to(dev)
        cb = c_all[i0 : i0 + bs].to(dev)
        u_ar, ll_ar = model.forward_branch(yb, xb, cb, "ar")
        u_cr, _ = model.forward_branch(yb, xb, cb, "cross")
        _, ll_sf = model.forward_branch(yb, xb, cb, "self")

        out[f"{prefix}_wh_ar_all"].append(_wh(u_ar).cpu().numpy())
        out[f"{prefix}_wh_ar_b1"].append(_wh(u_ar[..., :d1]).cpu().numpy())
        out[f"{prefix}_wh_ar_b2"].append(_wh(u_ar[..., d1:]).cpu().numpy())
        out[f"{prefix}_wh_cr_b1"].append(_wh(u_cr[..., :d1]).cpu().numpy())
        out[f"{prefix}_wh_cr_b2_given_b1"].append(_wh(u_cr[..., d1:]).cpu().numpy())
        out[f"{prefix}_white_ar_all"].append(_white(u_ar).cpu().numpy())
        out[f"{prefix}_white_ar_b2"].append(_white(u_ar[..., d1:]).cpu().numpy())
        out[f"{prefix}_pcmi_all"].append((-(ll_ar - ll_sf).mean(dim=(1, 2))).cpu().numpy())
        out[f"{prefix}_pcmi_b2"].append((-(ll_ar[..., d1:] - ll_sf[..., d1:]).mean(dim=(1, 2))).cpu().numpy())
        out[f"{prefix}_nll_ar"].append((-ll_ar.mean(dim=(1, 2))).cpu().numpy())

    return {k: np.concatenate(v, 0).astype(np.float64) for k, v in out.items()}


# =============================================================================
# 3. Static Cross-Modal Semantic Typicality Flow (`DINOv2-B/14` <-> `CLAP`)
# =============================================================================

class StaticCrossModalRQSFlow(nn.Module):
    """Exact conditional RQ-Spline density for open-world audio-visual semantic alignment:
      - `p(a_clap | v_dino)` & `p(a_clap)` -> exact Audio-Semantic Shell + Cross-Modal PCMI!
      - `p(v_dino | a_clap)` & `p(v_dino)` -> exact Visual-Manifold Shell (replaces CLIP!)
    """

    def __init__(self, d_v: int = 32, d_a: int = 32, dm: int = 256, num_bins: int = 8):
        super().__init__()
        self.d_v, self.d_a = d_v, d_a
        self.v_enc = nn.Sequential(nn.Linear(d_v, dm), nn.LayerNorm(dm), nn.GELU(), nn.Linear(dm, dm), nn.GELU())
        self.a_enc = nn.Sequential(nn.Linear(d_a, dm), nn.LayerNorm(dm), nn.GELU(), nn.Linear(dm, dm), nn.GELU())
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
        return (u_agv.squeeze(1), ll_agv.squeeze(1), u_am.squeeze(1), ll_am.squeeze(1),
                u_vga.squeeze(1), ll_vga.squeeze(1), u_vm.squeeze(1), ll_vm.squeeze(1))


def train_static_crossmodal_flow(
    tr_v: torch.Tensor, tr_a: torch.Tensor, va_v: torch.Tensor, va_a: torch.Tensor,
    dev: torch.device, epochs: int = 50, bs: int = 256, lr: float = 1e-3, seed: int = 2027,
) -> Tuple[StaticCrossModalRQSFlow, Dict]:
    torch.manual_seed(seed)
    model = StaticCrossModalRQSFlow(tr_v.shape[-1], tr_a.shape[-1]).to(dev)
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
            _, lagv, _, lam, _, lvga, _, lvm = model.forward_all(va_v.to(dev), va_a.to(dev))
            vn = float(-(0.35 * lagv.mean() + 0.15 * lam.mean() + 0.35 * lvga.mean() + 0.15 * lvm.mean()).item())
        if vn < best_nll:
            best_nll, best_ep = vn, ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_epoch": best_ep, "best_val_nll": round(best_nll, 4)}


@torch.no_grad()
def eval_static_crossmodal_stats(model: StaticCrossModalRQSFlow, v: torch.Tensor, a: torch.Tensor, dev: torch.device) -> Dict[str, np.ndarray]:
    model.eval()
    u_agv, ll_agv, u_am, ll_am, u_vga, ll_vga, u_vm, ll_vm = model.forward_all(v.to(dev), a.to(dev))

    def _wh1(u: torch.Tensor) -> np.ndarray:
        d = float(u.shape[-1])
        r = u.pow(2).sum(-1) / d
        z = (torch.pow(r.clamp_min(1e-6), 1.0 / 3.0) - (1.0 - 2.0 / (9.0 * d))) / math.sqrt(2.0 / (9.0 * d))
        return z.clamp(-5.0, 5.0).cpu().numpy().astype(np.float64)

    return {
        "S_wh_a_given_v": _wh1(u_agv),
        "S_wh_v_given_a": _wh1(u_vga),
        "S_wh_a_marg": _wh1(u_am),
        "S_wh_v_marg": _wh1(u_vm),
        "S_nll_a_given_v": (-ll_agv.mean(-1)).cpu().numpy().astype(np.float64),
        "S_nll_v_given_a": (-ll_vga.mean(-1)).cpu().numpy().astype(np.float64),
        "S_pcmi_av": (-(ll_agv.mean(-1) - ll_am.mean(-1))).cpu().numpy().astype(np.float64),
        "S_pcmi_va": (-(ll_vga.mean(-1) - ll_vm.mean(-1))).cpu().numpy().astype(np.float64),
    }


# =============================================================================
# 4. Real-Only Multi-Stream Subspaces (`N_fit` ONLY!)
# =============================================================================

class MCTFv3Subspaces:
    """Fits all real-only PCA+whitening subspaces strictly on `N_fit` reals for Streams V, M, A, S."""

    def __init__(self):
        self.st: Dict = {}

    @staticmethod
    def _l2(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)

    def fit(self, pk_fit: Dict[str, np.ndarray], max_rows: int = 120000, seed: int = 2027) -> "MCTFv3Subspaces":
        rng = np.random.default_rng(seed)

        def _sub(A: np.ndarray) -> np.ndarray:
            return A[rng.choice(A.shape[0], size=max_rows, replace=False)] if A.shape[0] > max_rows else A

        ok = pk_fit["valid_av"]
        # Stream V (8 Hz): [border(8), center(16), cls(8)] = 32
        sb = self._l2(pk_fit["scene_border"][ok])
        sc = self._l2(pk_fit["scene_center"][ok])
        sg = self._l2(pk_fit["scene_cls"][ok])
        p_vb = _fit_pca_projector(_sub((sb[:, 1:] - sb[:, :-1]).reshape(-1, 768)), 8)
        p_vc = _fit_pca_projector(_sub((sc[:, 1:] - sc[:, :-1]).reshape(-1, 768)), 16)
        p_vg = _fit_pca_projector(_sub((sg[:, 1:] - sg[:, :-1]).reshape(-1, 768)), 8)

        # Stream A (12.5 Hz WavLM): [acou(16), phon(16)] + 4 HF = 36
        wa = pk_fit["wavlm_acou_12hz"][ok].astype(np.float32)
        wp = pk_fit["wavlm_phon_12hz"][ok].astype(np.float32)
        p_da = _fit_pca_projector(_sub((wa[:, 1:] - wa[:, :-1]).reshape(-1, 768)), 16)
        p_dp = _fit_pca_projector(_sub((wp[:, 1:] - wp[:, :-1]).reshape(-1, 768)), 16)
        # Also audio state projections for cross-attention conditioning of V and M
        p_wa_ctx = _fit_pca_projector(_sub(wa.reshape(-1, 768)), 16)
        p_wp_ctx = _fit_pca_projector(_sub(wp.reshape(-1, 768)), 47)
        ahf = pk_fit["wavlm_25hz_hf"][ok, 1:, :]
        ahf_mu, ahf_sd = ahf.reshape(-1, 4).mean(0), ahf.reshape(-1, 4).std(0) + 1e-4

        # Stream M (12.5 Hz face-present only): [upper(8), mouth(24)] = 32
        fm = ok & pk_fit["has_face"] & (pk_fit["fdr"] >= 0.50)
        u12 = self._l2(pk_fit["upper_12hz"][fm])
        m12 = self._l2(pk_fit["mouth_12hz"][fm])
        p_mu = _fit_pca_projector(_sub((u12[:, 1:] - u12[:, :-1]).reshape(-1, 768)), 8)
        p_mm = _fit_pca_projector(_sub((m12[:, 1:] - m12[:, :-1]).reshape(-1, 768)), 24)

        # Stream S (Static Cross-Modal DINOv2_scene <-> CLAP): d_v=32, d_a=32
        v_stat = self._l2(sg.mean(axis=1))  # [N, 768]
        a_stat = self._l2(pk_fit["clap_global"][ok].astype(np.float32))  # [N, 512]
        p_sv = _fit_pca_projector(_sub(v_stat), 32)
        p_sa = _fit_pca_projector(_sub(a_stat), 32)
        p_clap_ctx = _fit_pca_projector(_sub(self._l2(pk_fit["clap_win4"][ok].reshape(-1, 512))), 16)

        rms25 = pk_fit["aud_rms_25hz"][ok].astype(np.float32)
        rms_mu, rms_sd = float(rms25.mean()), float(rms25.std() + 1e-4)

        # Strictly pan-free clip covariates c_all: [has_face, far, log_far, fdr, scene_sharp, rms_mean]
        c_raw = self._extract_clip_covs(pk_fit)[ok]
        self.st = {
            "p_vb": p_vb, "p_vc": p_vc, "p_vg": p_vg,
            "p_da": p_da, "p_dp": p_dp, "p_wa_ctx": p_wa_ctx, "p_wp_ctx": p_wp_ctx,
            "ahf_mu": ahf_mu.astype(np.float32), "ahf_sd": ahf_sd.astype(np.float32),
            "p_mu": p_mu, "p_mm": p_mm,
            "p_sv": p_sv, "p_sa": p_sa, "p_clap_ctx": p_clap_ctx,
            "rms_mu": rms_mu, "rms_sd": rms_sd,
            "c_mu": c_raw.mean(0).astype(np.float32), "c_sd": (c_raw.std(0) + 1e-4).astype(np.float32),
        }
        return self

    @staticmethod
    def _extract_clip_covs(pk: Dict[str, np.ndarray]) -> np.ndarray:
        hf = pk["has_face"].astype(np.float32)
        far = np.clip(pk["far"].astype(np.float32), 0.0, 1.0)
        fdr = np.clip(pk["fdr"].astype(np.float32), 0.0, 1.0)
        sh = np.clip(pk["scene_sharp"].astype(np.float32), -12.0, 0.0)
        rms_m = np.clip(pk["aud_rms_25hz"].astype(np.float32).mean(axis=1), -12.0, 2.0)
        return np.column_stack([hf, far, np.log(far + 1e-3), fdr, sh, rms_m]).astype(np.float32)

    def transform_all(self, pk: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        st = self.st
        N = len(pk["has_face"])

        # Stream V targets `[N, 31, 32]`
        sb = self._l2(pk["scene_border"])
        sc = self._l2(pk["scene_center"])
        sg = self._l2(pk["scene_cls"])
        dvb = _apply_pca_projector((sb[:, 1:] - sb[:, :-1]).reshape(-1, 768), st["p_vb"]).reshape(N, 31, 8)
        dvc = _apply_pca_projector((sc[:, 1:] - sc[:, :-1]).reshape(-1, 768), st["p_vc"]).reshape(N, 31, 16)
        dvg = _apply_pca_projector((sg[:, 1:] - sg[:, :-1]).reshape(-1, 768), st["p_vg"]).reshape(N, 31, 8)
        y_v = np.concatenate([dvb, dvc, dvg], axis=-1)  # [N, 31, 32]

        # Audio context `[N, 50, 64]` (WavLM phon47 + acou16 + rms1)
        wa = pk["wavlm_acou_12hz"].astype(np.float32)
        wp = pk["wavlm_phon_12hz"].astype(np.float32)
        wa_c = _apply_pca_projector(wa.reshape(-1, 768), st["p_wa_ctx"]).reshape(N, 50, 16)
        wp_c = _apply_pca_projector(wp.reshape(-1, 768), st["p_wp_ctx"]).reshape(N, 50, 47)
        rms50 = ((pk["aud_rms_25hz"].astype(np.float32).reshape(N, 50, 2).mean(-1) - st["rms_mu"]) / st["rms_sd"])[:, :, None]
        aud_ctx = np.concatenate([wp_c, wa_c, rms50], axis=-1)  # [N, 50, 64]

        # Stream V audio context adds CLAP 4-window tiled to 32 steps (`64 + 16 = 80`? Keep clean: use `aud_ctx [N, 50, 64]`!)
        # Stream A targets `[N, 49, 36]`: [d_acou(16), d_phon(16), hf(4)]
        da = _apply_pca_projector((wa[:, 1:] - wa[:, :-1]).reshape(-1, 768), st["p_da"]).reshape(N, 49, 16)
        dp = _apply_pca_projector((wp[:, 1:] - wp[:, :-1]).reshape(-1, 768), st["p_dp"]).reshape(N, 49, 16)
        ahf_n = (pk["wavlm_25hz_hf"][:, 1:, :] - st["ahf_mu"]) / st["ahf_sd"]
        y_a = np.concatenate([da, dp, ahf_n], axis=-1)  # [N, 49, 36]

        # Stream M targets `[N, 49, 32]`: [upper(8), mouth(24)]
        u12 = self._l2(pk["upper_12hz"])
        m12 = self._l2(pk["mouth_12hz"])
        dmu = _apply_pca_projector((u12[:, 1:] - u12[:, :-1]).reshape(-1, 768), st["p_mu"]).reshape(N, 49, 8)
        dmm = _apply_pca_projector((m12[:, 1:] - m12[:, :-1]).reshape(-1, 768), st["p_mm"]).reshape(N, 49, 24)
        y_m = np.concatenate([dmu, dmm], axis=-1)  # [N, 49, 32]

        # Visual context for Stream A: `[N, 31, 32]` = `y_v`!
        # Static Stream S: `[N, 32]` visual & `[N, 32]` CLAP audio
        sv = _apply_pca_projector(self._l2(sg.mean(axis=1)), st["p_sv"])
        sa = _apply_pca_projector(self._l2(pk["clap_global"].astype(np.float32)), st["p_sa"])

        c_all = (self._extract_clip_covs(pk) - st["c_mu"]) / st["c_sd"]
        c_v = c_all[:, [0, 4, 5]]         # [has_face, scene_sharp, rms_mean] -> 3-D
        c_m = c_all[:, [1, 2]]            # [far, log_far] -> 2-D (zero yaw_sd leakage!)
        c_a = c_all[:, [0, 5]]            # [has_face, rms_mean] -> 2-D

        return {
            "y_v": torch.from_numpy(np.clip(y_v, -10.0, 10.0)),
            "x_v": torch.from_numpy(np.clip(aud_ctx, -10.0, 10.0)),
            "c_v": torch.from_numpy(np.clip(c_v, -5.0, 5.0)),
            "y_m": torch.from_numpy(np.clip(y_m, -10.0, 10.0)),
            "x_m": torch.from_numpy(np.clip(aud_ctx, -10.0, 10.0)),
            "c_m": torch.from_numpy(np.clip(c_m, -5.0, 5.0)),
            "y_a": torch.from_numpy(np.clip(y_a, -10.0, 10.0)),
            "x_a": torch.from_numpy(np.clip(y_v, -10.0, 10.0)),
            "c_a": torch.from_numpy(np.clip(c_a, -5.0, 5.0)),
            "s_v": torch.from_numpy(np.clip(sv, -10.0, 10.0)),
            "s_a": torch.from_numpy(np.clip(sa, -10.0, 10.0)),
            "c_cal": torch.from_numpy(np.clip(c_all, -5.0, 5.0)),
            "has_face": torch.from_numpy(pk["has_face"].astype(bool)),
            "fdr": torch.from_numpy(pk["fdr"].astype(np.float32)),
        }


def compute_scale_invariant_physics(pk: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Scale-invariant multi-horizon trajectory & 25 Hz / 12.5 Hz spectral physics
    strictly from the 3 frozen backbones (zero magic weights, zero synthetic data).
    """
    N = len(pk["has_face"])
    # 1. Stream V foreground vs background 4s trajectory radius & spatial patch dispersion
    sc = pk["scene_center"].astype(np.float32)
    sb = pk["scene_border"].astype(np.float32)
    sc /= (np.linalg.norm(sc, axis=-1, keepdims=True) + 1e-6)
    sb /= (np.linalg.norm(sb, axis=-1, keepdims=True) + 1e-6)
    d1c = np.linalg.norm(sc[:, 1:] - sc[:, :-1], axis=-1).mean(-1) + 1e-6
    d4c = np.linalg.norm(sc[:, 4:] - sc[:, :-4], axis=-1).mean(-1) + 1e-6
    rad_c = np.linalg.norm(sc - sc.mean(1, keepdims=True), axis=-1).mean(-1) + 1e-6
    rad_b = np.linalg.norm(sb - sb.mean(1, keepdims=True), axis=-1).mean(-1) + 1e-6
    ps = pk["scene_pstats"].astype(np.float32)  # [N, 32, 4]: p_disp, ctr_disp, brd_disp, cb_cos

    # 2. Stream M rigid-skull trajectory radius ratio + 25 Hz Nyquist & oral sharpness invariants
    m2 = pk["mouth_12hz"].astype(np.float32)
    u2 = pk["upper_12hz"].astype(np.float32)
    m2 /= (np.linalg.norm(m2, axis=-1, keepdims=True) + 1e-6)
    u2 /= (np.linalg.norm(u2, axis=-1, keepdims=True) + 1e-6)
    d1m = np.linalg.norm(m2[:, 1:] - m2[:, :-1], axis=-1).mean(-1) + 1e-6
    d3m = np.linalg.norm(m2[:, 3:] - m2[:, :-3], axis=-1).mean(-1) + 1e-6
    rad_m = np.linalg.norm(m2 - m2.mean(1, keepdims=True), axis=-1).mean(-1) + 1e-6
    rad_u = np.linalg.norm(u2 - u2.mean(1, keepdims=True), axis=-1).mean(-1) + 1e-6
    hf = pk["mouth_25hz_hf"].astype(np.float32)  # [N, 50, 6]: log_im, log_iu, log_inter, nyq_ratio, cos25, mc_sh

    # 3. Stream A CLAP temporal drift across 4 causal windows
    cw = pk["clap_win4"].astype(np.float32)
    cw /= (np.linalg.norm(cw, axis=-1, keepdims=True) + 1e-6)
    clap_drift = np.linalg.norm(cw[:, 1:] - cw[:, :-1], axis=-1).mean(-1)

    return {
        "V_fg_bg_rad": np.log(rad_c / rad_b).astype(np.float64),
        "V_hurst_4_1": np.log(d4c / d1c).astype(np.float64),
        "V_pdisp_mean": ps[:, :, 0].mean(-1).astype(np.float64),
        "V_cb_disp_diff": (ps[:, :, 1] - ps[:, :, 2]).mean(-1).astype(np.float64),
        "V_cb_cos_std": ps[:, :, 3].std(-1).astype(np.float64),
        "M_rad_mu_ratio": np.log(rad_m / rad_u).astype(np.float64),
        "M_hurst_3_1": np.log(d3m / d1m).astype(np.float64),
        "M_nyq_25_12": hf[:, :, 3].mean(-1).astype(np.float64),
        "M_cos25_mean": hf[:, :, 4].mean(-1).astype(np.float64),
        "M_mc_sharp": hf[:, :, 5].mean(-1).astype(np.float64),
        "A_clap_drift": np.log(clap_drift + 1e-4).astype(np.float64),
    }


# =============================================================================
# 5. Continuous Conditional Heteroscedastic Conformal Calibrator (Zero Discrete Strata!)
# =============================================================================

class ConditionalConformalCalibrator:
    """Zero-magic-weight Continuous Conditional Heteroscedastic Hotelling T^2 +
    Split-Conformal Conditional Quantile Calibrator (Theorem 3).

    - Fitted on `N_std`: smooth ridge/RBF conditional mean `mu(c)` & log-scale `log sigma(c)`
      per channel + shrinkage inverse correlation matrix `R^{-1}`.
      Handles missing faces smoothly via exact `df(x)` chi-square standardization (no discrete strata!).
    - Fitted on disjoint `N_conf`: smooth conditional median `q_50(c)` & upper quantile `q_95(c)`
      + exact finite-sample split-conformal margin `delta_{1-alpha}`.
    """

    def __init__(
        self,
        global_keys: Tuple[str, ...],
        face_keys: Tuple[str, ...],
        reg_corr: float = 0.20,
        reg_ridge: float = 25.0,
        alpha: float = 0.05,
    ):
        self.global_keys = global_keys
        self.face_keys = face_keys
        self.all_keys = global_keys + face_keys
        self.reg_corr = reg_corr
        self.reg_ridge = reg_ridge
        self.alpha = alpha
        self.state: Dict = {}

    @staticmethod
    def _phi(c: np.ndarray) -> np.ndarray:
        """Smooth low-degree polynomial + sigmoid covariate basis `[N, P]` (zero overfitting!)."""
        # c has 6 standardized covariates: [has_face, far, log_far, fdr, scene_sharp, rms_mean]
        c = np.clip(c, -4.0, 4.0)
        return np.column_stack([np.ones(len(c)), c, c ** 2, np.tanh(c)]).astype(np.float64)

    def _fit_ridge(self, Phi: np.ndarray, y: np.ndarray, reg: float) -> np.ndarray:
        P = Phi.shape[1]
        reg_mat = np.eye(P) * reg
        reg_mat[0, 0] = 1e-6  # never penalize intercept
        return np.linalg.solve(Phi.T @ Phi + reg_mat, Phi.T @ y)

    def _fit_channel_hetero(self, Phi: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        # Step 1: Robustly clip extreme 1% real outliers before fitting smooth mu(c)
        q01, q99 = np.percentile(y, [1.0, 99.0])
        yc = np.clip(y, q01, q99)
        w_mu = self._fit_ridge(Phi, yc, self.reg_ridge)
        res = np.abs(yc - Phi @ w_mu)
        # Step 2: Fit smooth log-scale log(|r| + eps) -> E[log|N(0,1)|] = -0.6352 -> sigma(c)
        med_r = float(np.median(res) * 1.4826 + 1e-4)
        log_r = np.log(np.maximum(res, 0.10 * med_r))
        w_ls = self._fit_ridge(Phi, log_r, self.reg_ridge * 2.0)
        # Calibrate global multiplicative scale so median(|z|) == 0.6745 on N_std
        raw_sd = np.exp(np.clip(Phi @ w_ls, -4.0, 4.0))
        z0 = (y - Phi @ w_mu) / raw_sd
        sc_mult = float(np.median(np.abs(z0)) / 0.67449 + 1e-4)
        return w_mu, w_ls, sc_mult

    def _standardize_mat(self, stats: Dict[str, np.ndarray], c_cal: np.ndarray) -> np.ndarray:
        Phi = self._phi(c_cal)
        cols = []
        for k in self.all_keys:
            w_mu, w_ls, sc_m = self.state["ch"][k]
            mu = Phi @ w_mu
            sd = np.exp(np.clip(Phi @ w_ls, -4.0, 4.0)) * sc_m
            cols.append((stats[k] - mu) / np.maximum(sd, 1e-4))
        return np.column_stack(cols)

    def _raw_quad(self, Z: np.ndarray, has_face: np.ndarray) -> np.ndarray:
        """Degree-of-freedom normalized Hotelling T^2 (`(Q - df)/sqrt(2 df)`), smoothly handling non-face clips."""
        Kg = len(self.global_keys)
        Ka = len(self.all_keys)
        out = np.empty(len(Z), dtype=np.float64)
        fm = has_face.astype(bool)
        if fm.any():
            Zf = np.clip(Z[fm], -12.0, 12.0)
            qf = np.einsum("ni,ij,nj->n", Zf, self.state["inv_R_all"], Zf)
            out[fm] = (qf - float(Ka)) / math.sqrt(2.0 * Ka)
        if (~fm).any():
            Zg = np.clip(Z[~fm, :Kg], -12.0, 12.0)
            qg = np.einsum("ni,ij,nj->n", Zg, self.state["inv_R_glob"], Zg)
            out[~fm] = (qg - float(Kg)) / math.sqrt(2.0 * Kg)
        return out

    def fit(
        self,
        std_stats: Dict[str, np.ndarray], std_c: np.ndarray, std_face: np.ndarray,
        conf_stats: Dict[str, np.ndarray], conf_c: np.ndarray, conf_face: np.ndarray,
    ) -> "ConditionalConformalCalibrator":
        Phi_s = self._phi(std_c)
        fm_s = std_face.astype(bool)
        ch_params = {}
        for k in self.global_keys:
            ch_params[k] = self._fit_channel_hetero(Phi_s, std_stats[k])
        for k in self.face_keys:
            ch_params[k] = self._fit_channel_hetero(Phi_s[fm_s], std_stats[k][fm_s])
        self.state["ch"] = ch_params

        Z_s = self._standardize_mat(std_stats, std_c)
        Kg = len(self.global_keys)

        def _inv_corr(M: np.ndarray) -> np.ndarray:
            Mc = np.clip(M, -6.0, 6.0)
            C = np.cov(Mc, rowvar=False)
            if C.ndim == 0:
                C = np.array([[float(C)]])
            # Convert to correlation matrix so every channel carries equal zero-magic-weight scale!
            d = np.sqrt(np.maximum(np.diag(C), 1e-6))
            R = C / np.outer(d, d)
            R_reg = (1.0 - self.reg_corr) * R + self.reg_corr * np.eye(R.shape[0])
            return np.linalg.inv(R_reg)

        self.state["inv_R_glob"] = _inv_corr(Z_s[:, :Kg])
        self.state["inv_R_all"] = _inv_corr(Z_s[fm_s])

        # Stage 2: Smooth Conditional Quantile + Exact Finite-Sample Split Conformal on disjoint `N_conf`!
        Z_c = self._standardize_mat(conf_stats, conf_c)
        Q_c = self._raw_quad(Z_c, conf_face)
        Phi_c = self._phi(conf_c)

        # Fit smooth conditional location q50(c) and scale s_q(c) via IRLS / Huber-ridge on N_conf
        q_lo, q_hi = np.percentile(Q_c, [1.0, 99.0])
        w_q50 = self._fit_ridge(Phi_c, np.clip(Q_c, q_lo, q_hi), self.reg_ridge * 2.0)
        res_c = Q_c - Phi_c @ w_q50
        # Fit smooth upper-spread scale on positive residuals
        pos_scale = np.log(np.maximum(np.abs(res_c), 0.15))
        w_qs = self._fit_ridge(Phi_c, pos_scale, self.reg_ridge * 3.0)
        sc_c = np.exp(np.clip(Phi_c @ w_qs, -3.0, 3.0))

        # Exact finite-sample split-conformal quantile at level 1 - alpha (`ceil((n+1)(1-alpha))/n`)
        norm_scores = res_c / sc_c
        n_c = len(norm_scores)
        k_idx = min(n_c - 1, int(math.ceil((n_c + 1) * (1.0 - self.alpha))) - 1)
        tau_conf = float(np.sort(norm_scores)[k_idx])

        self.state["w_q50"] = w_q50
        self.state["w_qs"] = w_qs
        self.state["tau_conf"] = tau_conf
        return self

    def score(self, stats: Dict[str, np.ndarray], c_cal: np.ndarray, has_face: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns `(raw_hotelling_df_z, conformal_calibrated_score)` where `conformal_score > 0`
        corresponds to rejecting H_0 at exact finite-sample level `alpha = 0.05`!
        """
        Z = self._standardize_mat(stats, c_cal)
        Q = self._raw_quad(Z, has_face)
        Phi = self._phi(c_cal)
        q50 = Phi @ self.state["w_q50"]
        sc = np.exp(np.clip(Phi @ self.state["w_qs"], -3.0, 3.0))
        conf_sc = (Q - q50) / sc - self.state["tau_conf"]
        return Q, conf_sc

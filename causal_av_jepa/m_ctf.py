# -*- coding: utf-8 -*-
"""M-CTF: Martingale Conditional Typicality Flows for One-Class Audio-Visual Forensics.

Stage 0 Core Module (25 Hz Audio-Conditioned Articulatory & Micro-Expression Flow):
  - Strictly frame-wise visual backbone (`DINOv2-ViT-B/14`) -> ZERO future-frame leakage,
    preserving exact causal filtration F_{t-1} for Theorem 1 (Martingale CLT).
  - Phonetic + acoustic speech backbone (`WavLM-Base+`, 50 Hz -> exact 25 Hz aligned).
  - Real-only temporal innovation subspace (Δz_t = P^T (z_t - z_{t-1}) in R^32:
    24 mouth + 8 upper-face dims) eliminating static speaker identity & lighting nuisance.
  - Causal Cross-Attention Transformer + Coordinate-wise Monotone RQ-Spline Head trained
    100% on authentic real videos with dual-dropout (`p_hist_drop=0.35`, `p_aud_drop=0.15`),
    enabling three zero-hyperparameter pivotal statistics from ONE single trained model:
      1. Audio-Only Conditioned Shell Typicality `T_shell_a2m` (un-spoofable by smooth history)
      2. Autoregressive Conditioned Shell & Whiteness `(T_shell_ar, T_white_ar)` (anti-cancellation)
      3. Pointwise Conditional Mutual Information Deficit `T_pcmi` (lip-audio desync)
  - Disjoint-reference zero-weight Hotelling T^2 quadratic aggregation + Continuous
    Conditional Conformal quantile calibration (zero discrete 3-stratum hard rules).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from causal_av_jepa.articulatory25 import (
    AUD_SAMPLES_4S,
    NUM_FRAMES_25,
    ROI_SIZE,
    decode_and_track_25fps_worker,
)
from causal_av_jepa.rq_spline_ctf import rational_quadratic_spline_forward


LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


# =============================================================================
# 1. Strictly Frame-Wise DINOv2-ViT-B/14 + 25 Hz WavLM-Base+ Feature Extractor
# =============================================================================

@torch.no_grad()
def extract_mctf_mouth_wavlm_pack(
    paths: List[str],
    cache_pt: Path,
    dinov2_dir: Path,
    wavlm_dir: Path,
    yunet_onnx: Path,
    dev: torch.device,
    bs: int = 8,
    workers: int = 16,
    normalize_codec: bool = False,
    dino_model: Optional[nn.Module] = None,
    wavlm_model: Optional[nn.Module] = None,
) -> Dict[str, np.ndarray]:
    """Extract cached 25 Hz (`T=100`) frame-independent DINOv2-B/14 mouth+upper features
    and 25 Hz aligned WavLM-Base+ phonetic+acoustic features for a list of video paths.
    """
    cache_pt = Path(cache_pt)
    if cache_pt.exists():
        d = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if len(d["has_face"]) == len(paths) and d.get("version") == "mctf_s0_v1":
            print(f"  [CacheHit] {cache_pt.name} (N={len(paths)})", flush=True)
            return d

    owns_models = False
    if dino_model is None or wavlm_model is None:
        owns_models = True
        dino_model = AutoModel.from_pretrained(str(dinov2_dir)).to(dev, dtype=torch.bfloat16).eval()
        wavlm_model = AutoModel.from_pretrained(str(wavlm_dir)).to(dev, dtype=torch.bfloat16).eval()

    N = len(paths)
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.bfloat16).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.bfloat16).view(1, 3, 1, 1)

    # Pre-allocate compact float16 arrays
    mouth_feat = np.zeros((N, NUM_FRAMES_25, 768), dtype=np.float16)
    upper_feat = np.zeros((N, NUM_FRAMES_25, 768), dtype=np.float16)
    wavlm_phon = np.zeros((N, NUM_FRAMES_25, 768), dtype=np.float16)
    wavlm_acou = np.zeros((N, NUM_FRAMES_25, 768), dtype=np.float16)
    aud_rms = np.zeros((N, NUM_FRAMES_25), dtype=np.float32)
    has_face = np.zeros(N, dtype=bool)
    fdr = np.zeros(N, dtype=np.float32)
    far = np.zeros(N, dtype=np.float32)
    opt_art16 = np.zeros((N, NUM_FRAMES_25, 16), dtype=np.float32)

    # Inner mouth patch mask on 7x7 grid (`rows 2..4, cols 1..5`) for sharp oral focus
    grid_mask = torch.zeros((7, 7), dtype=torch.bool)
    grid_mask[2:5, 1:6] = True
    inner_idx = torch.where(grid_mask.reshape(-1))[0].to(dev)  # 15 inner-mouth patches

    step_n = bs * 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for s0 in range(0, N, step_n):
            sub_p = paths[s0 : s0 + step_n]
            tasks = [(p, None, normalize_codec, str(yunet_onnx)) for p in sub_p]
            recs = list(pool.map(decode_and_track_25fps_worker, tasks))

            for b0 in range(0, len(recs), bs):
                chunk = recs[b0 : b0 + bs]
                B = len(chunk)
                idx_start = s0 + b0

                # 1. Audio RMS (exact 40ms frames) & WavLM-Base+ (50 Hz -> 25 Hz)
                wavs = np.stack([r["wav"] for r in chunk], axis=0)  # [B, 64000]
                wav_frames = wavs.reshape(B, NUM_FRAMES_25, AUD_SAMPLES_4S // NUM_FRAMES_25)
                rms_b = np.log(np.sqrt(np.mean(wav_frames ** 2, axis=-1)) + 1e-5).astype(np.float32)
                aud_rms[idx_start : idx_start + B] = rms_b

                # Standard per-utterance zero-mean unit-var input for WavLM (matches WavLMFeatureExtractor)
                w_t = torch.from_numpy(wavs).to(dev, dtype=torch.float32)
                w_norm = (w_t - w_t.mean(dim=-1, keepdim=True)) / (w_t.std(dim=-1, keepdim=True) + 1e-5)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    w_out = wavlm_model(input_values=w_norm.to(torch.bfloat16), output_hidden_states=True)
                    hs = w_out.hidden_states  # tuple of 13 tensors [B, ~199, 768]
                    # Middle-upper layers (6..9): sharpest phonetic/articulatory alignment
                    h_phon = torch.stack([hs[k].float() for k in (6, 7, 8, 9)], dim=0).mean(dim=0)
                    # Early acoustic layers (1..3): voicing, onset, vocoder texture
                    h_acou = torch.stack([hs[k].float() for k in (1, 2, 3)], dim=0).mean(dim=0)

                def _to_25hz(h: torch.Tensor) -> np.ndarray:
                    # Resample ~199 frames @ 50Hz -> exact 200 -> pool pairs -> exact 100 @ 25Hz
                    L = h.shape[1]
                    if L < 200:
                        h = torch.cat([h, h[:, -1:, :].expand(B, 200 - L, -1)], dim=1)
                    else:
                        h = h[:, :200, :]
                    return h.reshape(B, NUM_FRAMES_25, 2, 768).mean(dim=2).to(torch.float16).cpu().numpy()

                wavlm_phon[idx_start : idx_start + B] = _to_25hz(h_phon)
                wavlm_acou[idx_start : idx_start + B] = _to_25hz(h_acou)

                # 2. Strictly frame-independent DINOv2-ViT-B/14 on mouth & upper ROIs
                valid_i = []
                for li, r in enumerate(chunk):
                    gi = idx_start + li
                    has_face[gi] = bool(r["has_face"])
                    fdr[gi] = float(r["face_det_rate"])
                    far[gi] = float(r["face_area_ratio"])
                    opt_art16[gi] = r["opt_art16"]
                    if r["has_face"] and r["mouth_rgb"].shape[0] == NUM_FRAMES_25:
                        valid_i.append(li)

                if valid_i:
                    m_arr = np.stack([chunk[li]["mouth_rgb"] for li in valid_i], axis=0)  # [Bv, 100, 98, 98, 3]
                    u_arr = np.stack([chunk[li]["upper_rgb"] for li in valid_i], axis=0)
                    Bv = len(valid_i)
                    xm = (
                        torch.from_numpy(m_arr).to(dev, non_blocking=True)
                        .reshape(Bv * NUM_FRAMES_25, ROI_SIZE, ROI_SIZE, 3)
                        .permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0 - im_mean
                    ) / im_std
                    xu = (
                        torch.from_numpy(u_arr).to(dev, non_blocking=True)
                        .reshape(Bv * NUM_FRAMES_25, ROI_SIZE, ROI_SIZE, 3)
                        .permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0 - im_mean
                    ) / im_std

                    # Process in chunks of 400 frames to keep peak VRAM tiny
                    m_out_l, u_out_l = [], []
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for f0 in range(0, xm.shape[0], 400):
                            om = dino_model(pixel_values=xm[f0 : f0 + 400]).last_hidden_state.float()
                            # Blend CLS + inner-mouth patches for high sensitivity to oral closure
                            m_vec = 0.5 * om[:, 0, :] + 0.5 * om[:, 1:, :][:, inner_idx, :].mean(dim=1)
                            m_out_l.append(m_vec)

                            ou = dino_model(pixel_values=xu[f0 : f0 + 400]).last_hidden_state.float()
                            u_vec = 0.5 * ou[:, 0, :] + 0.5 * ou[:, 1:, :].mean(dim=1)
                            u_out_l.append(u_vec)

                    m_f = torch.cat(m_out_l, dim=0).view(Bv, NUM_FRAMES_25, 768).to(torch.float16).cpu().numpy()
                    u_f = torch.cat(u_out_l, dim=0).view(Bv, NUM_FRAMES_25, 768).to(torch.float16).cpu().numpy()
                    for k_v, li in enumerate(valid_i):
                        gi = idx_start + li
                        mouth_feat[gi] = m_f[k_v]
                        upper_feat[gi] = u_f[k_v]

            if (s0 + step_n) % 256 == 0 or (s0 + step_n) >= N:
                print(f"    [{cache_pt.stem}] {min(s0 + step_n, N)}/{N}", flush=True)

    if owns_models:
        del dino_model, wavlm_model
        torch.cuda.empty_cache()

    out = {
        "version": "mctf_s0_v1",
        "mouth_feat": mouth_feat,
        "upper_feat": upper_feat,
        "wavlm_phon": wavlm_phon,
        "wavlm_acou": wavlm_acou,
        "aud_rms": aud_rms,
        "has_face": has_face,
        "fdr": fdr,
        "far": far,
        "opt_art16": opt_art16,
    }
    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache_pt)
    return out


# =============================================================================
# 2. Real-Only Temporal Innovation Whitening Subspace (`N_fit` ONLY!)
# =============================================================================

def _fit_pca_projector(X: np.ndarray, k: int, eps: float = 1e-3) -> Dict[str, np.ndarray]:
    """Fit orthonormal PCA + whitening projector on `[M, D]` real frames."""
    X = np.asarray(X, dtype=np.float32)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    # Use torch SVD on GPU if available for speed
    tX = torch.from_numpy(Xc)
    if torch.cuda.is_available():
        tX = tX.cuda()
    cov = (tX.T @ tX) / float(max(tX.shape[0] - 1, 1))
    evals, evecs = torch.linalg.eigh(cov.float())
    idx = torch.argsort(evals, descending=True)[:k]
    ev = evals[idx].clamp_min(eps)
    V = evecs[:, idx]  # [D, k]
    proj = (V / torch.sqrt(ev).unsqueeze(0)).cpu().numpy().astype(np.float32)
    return {"mu": mu.squeeze(0).astype(np.float32), "proj": proj}


def _apply_pca_projector(X: np.ndarray, p: Dict[str, np.ndarray]) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float32) - p["mu"]) @ p["proj"]).astype(np.float32)


class TemporalInnovationSubspace:
    """Projects raw 25 Hz DINOv2 mouth+upper sequences into appearance-free temporal
    innovations `Δz_t in R^{d_m + d_u}` and WavLM into compact audio controls `a_t in R^{d_a}`.
    """

    def __init__(self, d_mouth: int = 24, d_upper: int = 8, d_phon: int = 48, d_acou: int = 15):
        self.d_mouth = d_mouth
        self.d_upper = d_upper
        self.d_phon = d_phon
        self.d_acou = d_acou
        self.d_vis = d_mouth + d_upper
        self.d_aud = d_phon + d_acou + 1  # +1 normalized log-RMS
        self.state: Dict = {}

    @staticmethod
    def _l2_norm(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)

    def fit(self, pk_fit: Dict[str, np.ndarray], max_frames: int = 120000, seed: int = 2027) -> "TemporalInnovationSubspace":
        rng = np.random.default_rng(seed)
        valid = pk_fit["has_face"] & (pk_fit["fdr"] >= 0.50)
        mf = self._l2_norm(pk_fit["mouth_feat"][valid])
        uf = self._l2_norm(pk_fit["upper_feat"][valid])
        dm = (mf[:, 1:, :] - mf[:, :-1, :]).reshape(-1, 768)
        du = (uf[:, 1:, :] - uf[:, :-1, :]).reshape(-1, 768)
        wp = pk_fit["wavlm_phon"][valid].astype(np.float32).reshape(-1, 768)
        wa = pk_fit["wavlm_acou"][valid].astype(np.float32).reshape(-1, 768)
        rms = pk_fit["aud_rms"][valid].astype(np.float32)

        def _sub(A: np.ndarray) -> np.ndarray:
            if A.shape[0] > max_frames:
                return A[rng.choice(A.shape[0], size=max_frames, replace=False)]
            return A

        p_dm = _fit_pca_projector(_sub(dm), self.d_mouth)
        p_du = _fit_pca_projector(_sub(du), self.d_upper)
        p_wp = _fit_pca_projector(_sub(wp), self.d_phon)
        p_wa = _fit_pca_projector(_sub(wa), self.d_acou)

        far_v = np.clip(pk_fit["far"][valid].astype(np.float32), 0.0, 1.0)
        c_raw = np.column_stack([far_v, np.log(far_v + 1e-3)])
        self.state = {
            "p_dm": p_dm, "p_du": p_du, "p_wp": p_wp, "p_wa": p_wa,
            "rms_mu": float(rms.mean()), "rms_sd": float(rms.std() + 1e-4),
            "c_mu": c_raw.mean(axis=0).astype(np.float32),
            "c_sd": (c_raw.std(axis=0) + 1e-4).astype(np.float32),
            "d_mouth": self.d_mouth, "d_upper": self.d_upper,
            "d_phon": self.d_phon, "d_acou": self.d_acou,
        }
        return self

    def transform(self, pk: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        st = self.state
        N = len(pk["has_face"])
        mf = self._l2_norm(pk["mouth_feat"])
        uf = self._l2_norm(pk["upper_feat"])
        dm = _apply_pca_projector((mf[:, 1:, :] - mf[:, :-1, :]).reshape(-1, 768), st["p_dm"]).reshape(N, NUM_FRAMES_25 - 1, self.d_mouth)
        du = _apply_pca_projector((uf[:, 1:, :] - uf[:, :-1, :]).reshape(-1, 768), st["p_du"]).reshape(N, NUM_FRAMES_25 - 1, self.d_upper)
        dv = np.concatenate([dm, du], axis=-1)  # [N, 99, 32]

        wp = _apply_pca_projector(pk["wavlm_phon"].astype(np.float32).reshape(-1, 768), st["p_wp"]).reshape(N, NUM_FRAMES_25, self.d_phon)
        wa = _apply_pca_projector(pk["wavlm_acou"].astype(np.float32).reshape(-1, 768), st["p_wa"]).reshape(N, NUM_FRAMES_25, self.d_acou)
        rms_n = ((pk["aud_rms"].astype(np.float32) - st["rms_mu"]) / st["rms_sd"])[:, :, None]
        aud = np.concatenate([wp, wa, rms_n], axis=-1)  # [N, 100, 64]

        far_v = np.clip(pk["far"].astype(np.float32), 0.0, 1.0)
        c_raw = np.column_stack([far_v, np.log(far_v + 1e-3)])
        c_geom = (c_raw - st["c_mu"]) / st["c_sd"]

        # Clamp extreme codec glitches mildly at +-10 sigma for spline numerical hygiene
        return {
            "dv": torch.from_numpy(np.clip(dv, -10.0, 10.0)),
            "aud": torch.from_numpy(np.clip(aud, -10.0, 10.0)),
            "c_geom": torch.from_numpy(np.clip(c_geom, -6.0, 6.0)),
            "aud_rms_n": torch.from_numpy(rms_n.squeeze(-1)),
            "has_face": torch.from_numpy(pk["has_face"].astype(bool)),
            "fdr": torch.from_numpy(pk["fdr"].astype(np.float32)),
            "far": torch.from_numpy(far_v),
        }


# =============================================================================
# 3. Causal Cross-Attention Conditional Monotone RQ-Spline Flow
# =============================================================================

@dataclass
class MCTFMouthConfig:
    d_vis: int = 32
    d_mouth: int = 24
    d_aud: int = 64
    d_geom: int = 2
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    aud_window: int = 5          # +-5 frames @ 25 Hz = +-200 ms co-articulation window
    num_bins: int = 8
    spline_bound: float = 6.0
    dropout: float = 0.15
    p_hist_drop: float = 0.35    # Forces strong audio-only prediction branch!
    p_aud_drop: float = 0.15     # Enables exact PCMI log p(V|V_<t,A) - log p(V|V_<t)
    epochs: int = 65
    batch_size: int = 64
    lr: float = 8e-4
    weight_decay: float = 1.5e-2
    seed: int = 2027


class AdaLNZeroCausalBlock(nn.Module):
    """Causal Self-Attention + Banded Audio Cross-Attention + FFN with pan-free AdaLN-Zero."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        # AdaLN-Zero: (shift1, scale1, gate1, shift2, scale2, gate2, shift3, scale3, gate3)
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 9 * d_model),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        aud_kv: torch.Tensor,
        c_emb: torch.Tensor,
        causal_mask: torch.Tensor,
        cross_mask: torch.Tensor,
    ) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada(c_emb).unsqueeze(1).chunk(9, dim=-1)

        h1 = self.norm1(x) * (1.0 + sc1) + s1
        sa_out, _ = self.self_attn(h1, h1, h1, attn_mask=causal_mask, need_weights=False)
        x = x + (1.0 + g1) * sa_out

        h2 = self.norm2(x) * (1.0 + sc2) + s2
        kv = self.norm_kv(aud_kv)
        ca_out, _ = self.cross_attn(h2, kv, kv, attn_mask=cross_mask, need_weights=False)
        x = x + (1.0 + g2) * ca_out

        h3 = self.norm3(x) * (1.0 + sc3) + s3
        x = x + (1.0 + g3) * self.ffn(h3)
        return x


class MouthAudioConditionalFlow(nn.Module):
    """Unified 25 Hz Audio-Conditioned Visual Innovation Monotone RQ-Spline Flow."""

    def __init__(self, cfg: MCTFMouthConfig):
        super().__init__()
        self.cfg = cfg
        D, Dm = cfg.d_vis, cfg.d_model
        self.vis_in = nn.Sequential(nn.Linear(D, Dm), nn.LayerNorm(Dm))
        self.aud_in = nn.Sequential(nn.Linear(cfg.d_aud, Dm), nn.LayerNorm(Dm))
        self.geom_mlp = nn.Sequential(
            nn.Linear(cfg.d_geom, Dm),
            nn.SiLU(),
            nn.Linear(Dm, Dm),
        )
        # Learnable BOS, null-history, and null-audio tokens
        self.bos_vis = nn.Parameter(torch.randn(1, 1, Dm) * 0.02)
        self.null_vis = nn.Parameter(torch.randn(1, 1, Dm) * 0.02)
        self.null_aud = nn.Parameter(torch.randn(1, 1, Dm) * 0.02)
        self.pos_vis = nn.Parameter(torch.randn(1, NUM_FRAMES_25 - 1, Dm) * 0.02)
        self.pos_aud = nn.Parameter(torch.randn(1, NUM_FRAMES_25, Dm) * 0.02)

        # Light 1D depthwise-separable temporal conv on audio to capture sharp phonetic onsets
        self.aud_conv = nn.Sequential(
            nn.Conv1d(Dm, Dm, kernel_size=5, padding=2, groups=4),
            nn.GELU(),
            nn.Conv1d(Dm, Dm, kernel_size=1),
        )

        self.blocks = nn.ModuleList([
            AdaLNZeroCausalBlock(Dm, cfg.n_heads, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])
        self.out_norm = nn.LayerNorm(Dm)

        # Per-coordinate affine + K-bin monotone RQ-Spline parameter head
        # Params per dim: loc(1) + log_scale(1) + widths(K) + heights(K) + inner_derivs(K-1) = 3K + 1
        self.n_params_per_dim = 3 * cfg.num_bins + 1
        self.head = nn.Linear(Dm, D * self.n_params_per_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # Precompute exact causal mask [99, 99] and banded co-articulation mask [99, 100]
        T_v = NUM_FRAMES_25 - 1
        T_a = NUM_FRAMES_25
        causal = torch.triu(torch.ones((T_v, T_v), dtype=torch.bool), diagonal=1)
        # Innovation dv_t corresponds to transition from frame t -> t+1 (centered near audio t+0.5)
        t_v = torch.arange(T_v)[:, None]
        t_a = torch.arange(T_a)[None, :]
        cross = (t_a < (t_v - cfg.aud_window)) | (t_a > (t_v + 1 + cfg.aud_window))
        self.register_buffer("causal_mask", causal, persistent=False)
        self.register_buffer("cross_mask", cross, persistent=False)

    def forward_density(
        self,
        dv: torch.Tensor,
        aud: torch.Tensor,
        c_geom: torch.Tensor,
        drop_hist_mask: Optional[torch.Tensor] = None,
        drop_aud_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact Rosenblatt latent innovations `u`, per-dim log-prob `ll`, and affine scale `scale`.

        Args:
            dv: `[B, 99, D]` target visual innovations
            aud: `[B, 100, d_aud]` audio phonetic+acoustic sequence
            c_geom: `[B, 2]` strictly pan-free framing geometry
            drop_hist_mask: optional `[B]` bool tensor (True = mask out past visual history -> pure A2M!)
            drop_aud_mask: optional `[B]` bool tensor (True = mask out audio -> pure visual AR!)
        Returns:
            `(u [B, 99, D], ll [B, 99, D], scale [B, 99, D])`
        """
        B, T_v, D = dv.shape
        K = self.cfg.num_bins

        # Strictly causal shift: position t receives ONLY dv_{<t} (shifted right by 1 with BOS)
        x_hist = self.vis_in(dv[:, :-1, :])  # [B, T_v - 1, Dm]
        bos = self.bos_vis.expand(B, 1, -1)
        x = torch.cat([bos, x_hist], dim=1)  # [B, T_v, Dm]

        if drop_hist_mask is not None and drop_hist_mask.any():
            null_v = self.null_vis.expand(B, T_v, -1)
            x = torch.where(drop_hist_mask.view(B, 1, 1), null_v, x)
        x = x + self.pos_vis[:, :T_v, :]

        a = self.aud_in(aud)
        a = a + self.aud_conv(a.transpose(1, 2)).transpose(1, 2)
        if drop_aud_mask is not None and drop_aud_mask.any():
            null_a = self.null_aud.expand(B, a.shape[1], -1)
            a = torch.where(drop_aud_mask.view(B, 1, 1), null_a, a)
        a = a + self.pos_aud[:, : a.shape[1], :]

        c_emb = self.geom_mlp(c_geom)
        for blk in self.blocks:
            x = blk(x, a, c_emb, self.causal_mask[:T_v, :T_v], self.cross_mask[:T_v, : a.shape[1]])

        h = self.out_norm(x)
        raw_p = self.head(h).view(B, T_v, D, self.n_params_per_dim)

        loc = raw_p[..., 0]
        log_scale = raw_p[..., 1].clamp(-3.5, 2.5)
        scale = torch.exp(log_scale)
        uw = raw_p[..., 2 : 2 + K]
        uh = raw_p[..., 2 + K : 2 + 2 * K]
        ud = raw_p[..., 2 + 2 * K :]

        y_aff = (dv - loc) / scale
        lad_aff = -log_scale

        u_flat, lad_rqs_flat = rational_quadratic_spline_forward(
            y_aff.reshape(B * T_v, D),
            uw.reshape(B * T_v, D, K),
            uh.reshape(B * T_v, D, K),
            ud.reshape(B * T_v, D, K - 1),
            bound=self.cfg.spline_bound,
        )
        u = u_flat.view(B, T_v, D)
        lad_rqs = lad_rqs_flat.view(B, T_v, D)
        ll = -LOG_SQRT_2PI - 0.5 * u.pow(2) + lad_aff + lad_rqs
        return u, ll, scale


def train_mouth_audio_flow(
    tr_data: Dict[str, torch.Tensor],
    va_data: Dict[str, torch.Tensor],
    cfg: MCTFMouthConfig,
    dev: torch.device,
) -> Tuple[MouthAudioConditionalFlow, Dict]:
    """Train MouthAudioConditionalFlow 100% on real videos via exact conditional MLE."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = MouthAudioConditionalFlow(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)

    dv_tr = tr_data["dv"].to(dev)
    aud_tr = tr_data["aud"].to(dev)
    cg_tr = tr_data["c_geom"].to(dev)

    dv_va = va_data["dv"].to(dev)
    aud_va = va_data["aud"].to(dev)
    cg_va = va_data["c_geom"].to(dev)

    N_tr = dv_tr.shape[0]
    best_nll = float("inf")
    best_sd = None
    best_ep = 0

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=dev)
        tr_loss_sum, tr_cnt = 0.0, 0
        for i0 in range(0, N_tr, cfg.batch_size):
            idx = perm[i0 : i0 + cfg.batch_size]
            B = idx.shape[0]
            # Mild real-only Gaussian feature jitter (sigma=0.03) + dual dropout
            dv_b = dv_tr[idx] + 0.03 * torch.randn_like(dv_tr[idx])
            aud_b = aud_tr[idx] + 0.03 * torch.randn_like(aud_tr[idx])
            cg_b = cg_tr[idx]

            r_mode = torch.rand(B, device=dev)
            drop_hist = r_mode < cfg.p_hist_drop
            drop_aud = (r_mode >= cfg.p_hist_drop) & (r_mode < cfg.p_hist_drop + cfg.p_aud_drop)

            _, ll, _ = model.forward_density(dv_b, aud_b, cg_b, drop_hist_mask=drop_hist, drop_aud_mask=drop_aud)
            loss = -ll.mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item()) * B
            tr_cnt += B
        sched.step()

        # Validate on BOTH full AR and pure A2M (un-spoofable CFG branch!)
        model.eval()
        with torch.no_grad():
            va_ar_l, va_a2m_l = [], []
            for i0 in range(0, dv_va.shape[0], cfg.batch_size):
                dv_b, aud_b, cg_b = dv_va[i0 : i0 + cfg.batch_size], aud_va[i0 : i0 + cfg.batch_size], cg_va[i0 : i0 + cfg.batch_size]
                B = dv_b.shape[0]
                _, ll_ar, _ = model.forward_density(dv_b, aud_b, cg_b)
                _, ll_a2m, _ = model.forward_density(dv_b, aud_b, cg_b, drop_hist_mask=torch.ones(B, dtype=torch.bool, device=dev))
                va_ar_l.append(-ll_ar.mean(dim=(1, 2)))
                va_a2m_l.append(-ll_a2m.mean(dim=(1, 2)))
            nll_ar = float(torch.cat(va_ar_l).mean().item())
            nll_a2m = float(torch.cat(va_a2m_l).mean().item())
            nll_comb = 0.5 * (nll_ar + nll_a2m)

        if nll_comb < best_nll:
            best_nll = nll_comb
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 10, 25, 45, cfg.epochs):
            print(
                f"  [Ep {ep:02d}/{cfg.epochs}] tr_nll={tr_loss_sum/tr_cnt:.4f} | "
                f"va_ar={nll_ar:.4f} va_a2m={nll_a2m:.4f} (best={best_nll:.4f} @ ep {best_ep})",
                flush=True,
            )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_epoch": best_ep, "best_val_nll": round(best_nll, 4), "n_params": sum(p.numel() for p in model.parameters())}


# =============================================================================
# 4. Zero-Hyperparameter Martingale Statistics & Disjoint Hotelling T^2
# =============================================================================

@torch.no_grad()
def compute_mctf_stats(
    model: MouthAudioConditionalFlow,
    data: Dict[str, torch.Tensor],
    dev: torch.device,
    bs: int = 64,
) -> Dict[str, np.ndarray]:
    """Run all 3 branches of ONE trained MouthAudioConditionalFlow to produce exact
    Rosenblatt martingale typicality, whiteness, PCMI, and diagnostic NLL channels.
    """
    model.eval()
    dv_all, aud_all, cg_all = data["dv"], data["aud"], data["c_geom"]
    rms_all = data["aud_rms_n"]  # [N, 100]
    N, T, D = dv_all.shape
    Dm = model.cfg.d_mouth

    out_lists: Dict[str, List[np.ndarray]] = {k: [] for k in (
        "T_shell_ar", "T_shell_a2m", "T_shell_a2m_mouth", "T_shell_a2m_upper",
        "T_shell_a2m_active", "T_white_ar", "T_white_a2m",
        "T_pcmi", "T_pcmi_mouth", "nll_ar", "nll_a2m", "u_a2m_std",
        "scale_a2m_mean", "dv_rms_ratio",
    )}

    for i0 in range(0, N, bs):
        dv = dv_all[i0 : i0 + bs].to(dev)
        aud = aud_all[i0 : i0 + bs].to(dev)
        cg = cg_all[i0 : i0 + bs].to(dev)
        rms = rms_all[i0 : i0 + bs, :-1].to(dev)  # [B, 99]
        B = dv.shape[0]
        ones_b = torch.ones(B, dtype=torch.bool, device=dev)

        # Pass 1: Full Causal Autoregressive (Visual History + Audio)
        u_ar, ll_ar, _ = model.forward_density(dv, aud, cg)
        # Pass 2: Audio-Only Conditioned Visual Flow (ZERO Visual History -> Un-spoofable by smooth history!)
        u_a2m, ll_a2m, sc_a2m = model.forward_density(dv, aud, cg, drop_hist_mask=ones_b)
        # Pass 3: Visual-Only Autoregressive (ZERO Audio -> Exact PCMI baseline!)
        _, ll_noaud, _ = model.forward_density(dv, aud, cg, drop_aud_mask=ones_b)

        def _shell(u: torch.Tensor) -> torch.Tensor:
            d = u.shape[-1]
            st = (u.pow(2).sum(dim=-1) - float(d)) / math.sqrt(2.0 * d)
            return st.sum(dim=-1) / math.sqrt(float(T))

        def _white(u: torch.Tensor) -> torch.Tensor:
            d = u.shape[-1]
            ip = (u[:, 1:, :] * u[:, :-1, :]).sum(dim=-1)
            return ip.sum(dim=-1) / math.sqrt(float((T - 1) * d))

        # Voiced-frame weighted A2M shell (weights active speech frames more strongly when RMS > median)
        w_act = torch.sigmoid(2.0 * rms)  # [B, 99]
        st_a2m = (u_a2m.pow(2).sum(dim=-1) - float(D)) / math.sqrt(2.0 * D)
        t_shell_act = (w_act * st_a2m).sum(dim=-1) / torch.sqrt(w_act.pow(2).sum(dim=-1) + 1e-4)

        # PCMI deficit: -(log p(V|V_<t, A) - log p(V|V_<t)) -> larger = worse audio-lip sync!
        pcmi_def = -(ll_ar - ll_noaud).mean(dim=(1, 2))
        pcmi_def_m = -(ll_ar[..., :Dm] - ll_noaud[..., :Dm]).mean(dim=(1, 2))

        out_lists["T_shell_ar"].append(_shell(u_ar).cpu().numpy())
        out_lists["T_shell_a2m"].append(_shell(u_a2m).cpu().numpy())
        out_lists["T_shell_a2m_mouth"].append(_shell(u_a2m[..., :Dm]).cpu().numpy())
        out_lists["T_shell_a2m_upper"].append(_shell(u_a2m[..., Dm:]).cpu().numpy())
        out_lists["T_shell_a2m_active"].append(t_shell_act.cpu().numpy())
        out_lists["T_white_ar"].append(_white(u_ar).cpu().numpy())
        out_lists["T_white_a2m"].append(_white(u_a2m).cpu().numpy())
        out_lists["T_pcmi"].append(pcmi_def.cpu().numpy())
        out_lists["T_pcmi_mouth"].append(pcmi_def_m.cpu().numpy())
        out_lists["nll_ar"].append((-ll_ar.mean(dim=(1, 2))).cpu().numpy())
        out_lists["nll_a2m"].append((-ll_a2m.mean(dim=(1, 2))).cpu().numpy())
        out_lists["u_a2m_std"].append(u_a2m.std(dim=(1, 2)).cpu().numpy())
        out_lists["scale_a2m_mean"].append(sc_a2m.mean(dim=(1, 2)).cpu().numpy())
        out_lists["dv_rms_ratio"].append((dv.pow(2).mean(dim=(1, 2)).sqrt() / (sc_a2m.mean(dim=(1, 2)) + 1e-4)).cpu().numpy())

    return {k: np.concatenate(v, axis=0).astype(np.float64) for k, v in out_lists.items()}


class ZeroWeightHotellingScorer:
    """Zero-magic-weight quadratic Wald / Hotelling T^2 scorer fitted strictly on disjoint `N_std` reals."""

    def __init__(self, keys: Tuple[str, ...] = ("T_shell_a2m_mouth", "T_shell_a2m_upper", "T_shell_ar", "T_white_ar", "T_white_a2m", "T_pcmi_mouth"), reg: float = 0.15):
        self.keys = keys
        self.reg = reg
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.inv_corr: Optional[np.ndarray] = None

    def _mat(self, stats: Dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([stats[k] for k in self.keys]).astype(np.float64)

    def fit(self, std_stats: Dict[str, np.ndarray], mask: Optional[np.ndarray] = None) -> "ZeroWeightHotellingScorer":
        X = self._mat(std_stats)
        if mask is not None:
            X = X[mask]
        # Robust median/MAD scaling on disjoint reals handles residual heavy tails cleanly
        self.mu = np.median(X, axis=0)
        mad = np.median(np.abs(X - self.mu), axis=0) * 1.4826
        self.sd = np.maximum(mad, 1e-4)
        Z = np.clip((X - self.mu) / self.sd, -8.0, 8.0)
        C = np.cov(Z, rowvar=False)
        if C.ndim == 0:
            C = np.array([[float(C)]])
        # Shrinkage toward identity (Ledoit-Wolf style) for stability
        K = C.shape[0]
        C_reg = (1.0 - self.reg) * C + self.reg * np.eye(K)
        self.inv_corr = np.linalg.inv(C_reg)
        return self

    def score(self, stats: Dict[str, np.ndarray]) -> np.ndarray:
        assert self.mu is not None and self.sd is not None and self.inv_corr is not None
        Z = (self._mat(stats) - self.mu) / self.sd
        return np.einsum("ni,ij,nj->n", Z, self.inv_corr, Z)

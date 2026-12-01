# -*- coding: utf-8 -*-
"""GPU-Accelerated 50Hz (20ms) Physical Acoustic Quantity Extractor.

Extracts 8 interpretable physical-acoustic features per 20ms frame from raw 16kHz
waveforms [B, 64000] -> [B, 200, 8]:
  0: rms_db             - Standardized log-RMS energy envelope
  1: onset_flux         - Half-wave rectified spectral flux (collision/transient onset!)
  2: spec_centroid      - Normalized spectral centroid (material stiffness / brightness)
  3: hf_lf_ratio        - High-freq (>2.5kHz) vs Low-freq (<800Hz) log-energy ratio
                          (governed by distance air absorption & surface damping)
  4: drr_proxy          - Direct-to-Reverberant Ratio proxy (early peak vs 120ms tail decay)
  5: band_low           - Log-energy 50 - 500 Hz (heavy body resonance / thud)
  6: band_mid           - Log-energy 500 - 2500 Hz (mid-range impact / vocal formants)
  7: band_high          - Log-energy 2500 - 8000 Hz (sharp transient / friction / sibilance)
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_physical_audio_50hz(
    wav_16k: torch.Tensor,
    target_steps: int = 200,
    sample_rate: int = 16000,
) -> torch.Tensor:
    """Compute [B, target_steps, 8] physical acoustic features on GPU/CPU.

    Args:
        wav_16k: [B, L] float32 waveform at 16,000 Hz (e.g., L = 64000 for 4.0s).
        target_steps: 200 steps for 4.0s (exact 20.0ms / 50Hz grid).
    """
    device = wav_16k.device
    B, L = wav_16k.shape
    n_fft = 512      # 32ms window
    hop = 320        # 20ms exact stride @ 16kHz -> 50 Hz!
    win = torch.hann_window(n_fft, device=device, dtype=torch.float32)

    spec = torch.stft(
        wav_16k.float(),
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        return_complex=True,
    )  # [B, F=257, T_stft]
    mag = spec.abs() + 1e-7
    power = mag.pow(2)
    log_mag = torch.log(mag)

    # Trim or pad T_stft (typically 201 for L=64000) to exact target_steps (200)
    if mag.shape[-1] > target_steps:
        mag = mag[:, :, :target_steps]
        power = power[:, :, :target_steps]
        log_mag = log_mag[:, :, :target_steps]
    elif mag.shape[-1] < target_steps:
        pad_t = target_steps - mag.shape[-1]
        mag = F.pad(mag, (0, pad_t))
        power = F.pad(power, (0, pad_t))
        log_mag = F.pad(log_mag, (0, pad_t))

    # Frequency grid in Hz: [1, 257, 1]
    freqs = torch.linspace(0.0, sample_rate / 2.0, steps=mag.shape[1], device=device).view(1, -1, 1)

    # 0. Log-RMS energy [B, T]
    rms_db = 0.5 * torch.log(power.mean(dim=1) + 1e-10)

    # 1. Half-wave rectified spectral flux (sharp acoustic onset detector) [B, T]
    diff_log = torch.zeros_like(log_mag)
    diff_log[:, :, 1:] = F.relu(log_mag[:, :, 1:] - log_mag[:, :, :-1])
    onset_flux = diff_log.mean(dim=1)

    # 2. Normalized Spectral Centroid in [0, 1] [B, T]
    spec_centroid = (mag * freqs).sum(dim=1) / (mag.sum(dim=1) * (sample_rate / 2.0) + 1e-7)

    # Frequency band masks (512-pt FFT @ 16kHz => 31.25 Hz / bin)
    # low: bins 2..16 (~62..500 Hz), mid: 16..80 (500..2500 Hz), high: 80..256 (2500..8000 Hz)
    band_low = torch.log(power[:, 2:16, :].mean(dim=1) + 1e-10)
    band_mid = torch.log(power[:, 16:80, :].mean(dim=1) + 1e-10)
    band_high = torch.log(power[:, 80:, :].mean(dim=1) + 1e-10)

    # 3. High-to-Low frequency log-energy ratio [B, T]
    hf_lf_ratio = band_high - band_low

    # 4. DRR proxy: instantaneous energy minus trailing 6-step (120ms) reverberant tail average
    # Causal average of past [t-7 .. t-2] frames:
    padded_rms = F.pad(rms_db.unsqueeze(1), (7, 0), mode="replicate")  # [B, 1, T+7]
    tail_avg = F.avg_pool1d(padded_rms[:, :, :-2], kernel_size=6, stride=1).squeeze(1)  # [B, T]
    drr_proxy = rms_db - tail_avg

    feats = torch.stack(
        [rms_db, onset_flux, spec_centroid, hf_lf_ratio, drr_proxy, band_low, band_mid, band_high],
        dim=-1,
    )  # [B, T, 8]

    # Per-channel robust standardization within clip (preserving onset spikes & relative dynamics
    # while keeping global level scale bounded across recording devices; keep raw level offset in ch 0/3)
    # Note: we standardize using fixed physical reference constants so cross-clip absolute anomalies remain visible!
    ref_mean = torch.tensor([-5.0, 0.12, 0.25, -2.5, 0.0, -7.0, -8.5, -10.5], device=device)
    ref_std = torch.tensor([2.5, 0.15, 0.12, 2.0, 1.0, 3.0, 3.0, 3.0], device=device)
    feats_norm = ((feats - ref_mean) / ref_std).clamp(-6.0, 6.0)
    return feats_norm

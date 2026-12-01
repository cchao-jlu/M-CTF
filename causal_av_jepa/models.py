# -*- coding: utf-8 -*-
"""Causal AV-JEPA: Cross-Modal Physical World Model for Multimodal AIGC Forensics.

Core architectural components:
1. KinematicsContextDecomposer:
   Decomposes dense V-JEPA 2 spatiotemporal patch tokens z^v [B, T_v, P, D_v] into:
   - Static scene/material context c^v [B, P, D]
   - First-order latent velocity dz^v [B, T_v, P, D]
   - Second-order latent impulse / acceleration d2z^v [B, T_v, P, D]

2. AcousticContactAttention:
   Uses high-temporal-resolution (50 Hz, 20ms) acoustic transient queries to attend
   over spatial patches P at each visual step t, isolating the 1-3 sounding/contact
   patches p* and preventing background tokens from diluting localized anomalies.

3. HeteroscedasticBidirectionalPredictor:
   - Forward (V -> A): Predicts expected 50Hz acoustic latents z_hat^a and log-variance
     log_var^a from visual scene context + contact kinematics (down-weighting off-screen
     ambient noise while strictly penalizing errors during low-uncertainty impacts).
   - Inverse (A -> V): Predicts expected contact kinematic impulse dz_hat^v and log_var^v
     from acoustic transients.
   - Intra-Visual Causal World Predictor (V_t -> V_{t+k}): Captures visual-only physics
     violations (for Fake-Video / Real-Audio and Fake-Video / Fake-Audio) alongside
     ReStraV-inspired latent trajectory curvature.
   - Regularized end-to-end with SIGReg (isotropic Gaussian latent prior).

4. Three Physical Causality Probes (Zero-Fake Self-Supervised):
   - Micro-Lag Causal Asymmetry (detects acausal pre-ringing delta_tau < 0 in bidirectional
     diffusion/flow V2A & T2AV generators).
   - Impulse-to-Energy Scaling Probe (checks whether visual deceleration magnitude matches
     acoustic onset attack energy given scene/material context).
   - Visual-Scale / Depth-to-Reverberation (DRR & high-freq rolloff) Consistency Probe.
"""

from __future__ import annotations
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sigreg import SIGRegLoss


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalAVJEPA(nn.Module):
    """Self-Supervised Cross-Modal Physical World Model (Trained ONLY on Real Clips)."""

    def __init__(
        self,
        vis_dim: int = 1024,
        aud_dim: int = 768,
        phys_aud_dim: int = 8,
        latent_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        sigreg_weight: float = 0.1,
        num_projections: int = 1024,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.sigreg_weight = sigreg_weight

        # 1. Modality Projectors into shared isotropic latent dimension D (BN + Linear for SIGReg)
        self.vis_state_proj = nn.Sequential(
            nn.Linear(vis_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.vis_kin_proj = nn.Sequential(
            nn.Linear(vis_dim * 2, latent_dim),  # [dz^v, d2z^v]
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.aud_proj = nn.Sequential(
            nn.Linear(aud_dim + phys_aud_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # 2. Acoustic-Triggered Spatial Contact Attention (finds sounding patches p* in P)
        self.contact_q = nn.Linear(latent_dim, latent_dim)
        self.contact_k = nn.Linear(latent_dim, latent_dim)
        self.contact_v = nn.Linear(latent_dim, latent_dim)

        # 3. Temporal Positional Embeddings
        self.max_len = 512
        self.pos_emb_a = nn.Parameter(torch.randn(1, self.max_len, latent_dim) * 0.02)
        self.pos_emb_v = nn.Parameter(torch.randn(1, self.max_len, latent_dim) * 0.02)

        # 4. Forward Predictor P_{v -> a}: Visual kinematics + context -> Expected 50Hz Audio + Uncertainty
        enc_layer_v2a = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=latent_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.v2a_backbone = nn.TransformerEncoder(enc_layer_v2a, num_layers=num_layers, enable_nested_tensor=False)
        self.v2a_mu = nn.Linear(latent_dim, latent_dim)
        self.v2a_logvar = nn.Linear(latent_dim, latent_dim)

        # 5. Inverse Predictor P_{a -> v}: 50Hz Audio -> Expected Visual Contact Kinematics + Uncertainty
        enc_layer_a2v = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=latent_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.a2v_backbone = nn.TransformerEncoder(enc_layer_a2v, num_layers=num_layers, enable_nested_tensor=False)
        self.a2v_mu = nn.Linear(latent_dim, latent_dim)
        self.a2v_logvar = nn.Linear(latent_dim, latent_dim)

        # 6. Intra-Visual Causal World Predictor P_{v_{<=t} -> v_{t+1}} (catches Fake-Video dynamics)
        enc_layer_v2v = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=latent_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.v2v_causal = nn.TransformerEncoder(enc_layer_v2v, num_layers=3, enable_nested_tensor=False)
        self.v2v_mu = nn.Linear(latent_dim, latent_dim)
        self.v2v_logvar = nn.Linear(latent_dim, latent_dim)

        # 7. Self-Supervised Physical Causality Probes (trained on real clips)
        # Probe A: Visual Contact Impulse + Scene Context -> Acoustic Onset Energy & Spectral Centroid
        # phys_aud features: [rms_db, onset_strength, spectral_centroid, hf_lf_ratio,
        #                     drr_proxy, subband_low, subband_mid, subband_high]
        self.impulse_energy_probe = MLPBlock(latent_dim * 2, latent_dim, 2, dropout=dropout)
        self.impulse_energy_logvar = nn.Linear(latent_dim * 2, 2)

        # Probe B: Scene/Object Spatial Scale & Context -> Acoustic DRR & HF Air-Absorption Ratio
        self.depth_acoustics_probe = MLPBlock(latent_dim * 2, latent_dim, 2, dropout=dropout)
        self.depth_acoustics_logvar = nn.Linear(latent_dim * 2, 2)

        # 8. SIGReg Isotropic Gaussian Regularizer
        self.sigreg = SIGRegLoss(num_projections=num_projections)

    @staticmethod
    def _heteroscedastic_nll(
        pred_mu: torch.Tensor,
        pred_logvar: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (mean_loss, per_step_calibrated_surprise [B, T])."""
        # Clamp log-variance for numerical stability on BF16/FP32
        logvar = torch.clamp(pred_logvar, min=-5.0, max=4.0)
        inv_var = torch.exp(-logvar)
        sq_err = (pred_mu - target).pow(2)
        nll_elem = sq_err * inv_var + logvar  # [B, T, D]
        # Standardized residual energy per step (subtracting logvar baseline for pure surprise):
        surprise_step = (sq_err * inv_var).mean(dim=-1)  # [B, T]
        return nll_elem.mean(), surprise_step

    @staticmethod
    def compute_kinematics(z_v_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 1st-order velocity dz^v and 2nd-order acceleration/impulse d2z^v.

        Args:
            z_v_raw: [B, T_v, P, D_v]
        Returns:
            dz_v, d2z_v each of shape [B, T_v, P, D_v]
        """
        dz = torch.zeros_like(z_v_raw)
        dz[:, 1:] = z_v_raw[:, 1:] - z_v_raw[:, :-1]
        dz[:, 0] = dz[:, 1]

        d2z = torch.zeros_like(z_v_raw)
        d2z[:, 1:-1] = z_v_raw[:, 2:] - 2.0 * z_v_raw[:, 1:-1] + z_v_raw[:, :-2]
        d2z[:, 0] = d2z[:, 1]
        d2z[:, -1] = d2z[:, -2]
        return dz, d2z

    @staticmethod
    def compute_latent_curvature(z_seq: torch.Tensor) -> torch.Tensor:
        """Perceptual straightening curvature (ReStraV-inspired) on [B, T, D] -> [B]."""
        if z_seq.shape[1] < 3:
            return torch.zeros(z_seq.shape[0], device=z_seq.device)
        v1 = z_seq[:, 1:-1] - z_seq[:, :-2]
        v2 = z_seq[:, 2:] - z_seq[:, 1:-1]
        cos_sim = F.cosine_similarity(v1, v2, dim=-1, eps=1e-6).clamp(-0.9999, 0.9999)
        angles = torch.acos(cos_sim)  # [B, T-2] in [0, pi]
        return angles.mean(dim=-1)

    @staticmethod
    def compute_micro_lag_asymmetry(
        vis_impulse_50hz: torch.Tensor,
        aud_onset_50hz: torch.Tensor,
        max_lag_steps: int = 10,  # +/- 10 steps @ 50Hz = +/- 200 ms
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute cross-modal micro-temporal lag & acausal pre-ringing anomaly.

        In real physics, mechanical contact precedes or coincides with acoustic arrival
        (lag tau_audio - t_visual >= 0). Bidirectional diffusion/flow V2A & T2AV models
        leak acoustic energy BEFORE visual impact (pre-ringing, lag < 0) or exhibit flat,
        desynchronized cross-correlation.

        Args:
            vis_impulse_50hz: [B, T_a] non-negative visual acceleration norm at contact patches
            aud_onset_50hz:   [B, T_a] non-negative acoustic spectral flux / onset envelope
        Returns:
            acausal_ratio [B]: fraction of cross-correlation mass at strictly negative lags [-200ms, -40ms]
            desync_score  [B]: 1 - peak normalized cross-correlation in causal window [-20ms, +160ms]
        """
        v = vis_impulse_50hz.float()
        a = aud_onset_50hz.float()
        v = (v - v.mean(dim=-1, keepdim=True)) / (v.std(dim=-1, keepdim=True) + 1e-5)
        a = (a - a.mean(dim=-1, keepdim=True)) / (a.std(dim=-1, keepdim=True) + 1e-5)

        corrs = []
        lags = list(range(-max_lag_steps, max_lag_steps + 1))
        T = v.shape[1]
        for lag in lags:
            # lag > 0 means audio lags behind visual contact (causal: a[t + lag] ~ v[t])
            if lag < 0:
                c = (v[:, -lag:] * a[:, : T + lag]).mean(dim=-1)
            elif lag > 0:
                c = (v[:, : T - lag] * a[:, lag:]).mean(dim=-1)
            else:
                c = (v * a).mean(dim=-1)
            corrs.append(c)
        corr_mat = torch.stack(corrs, dim=-1)  # [B, 2*max_lag + 1]
        pos_corr = F.relu(corr_mat) + 1e-4

        # Acausal pre-ringing lags: [-10 .. -2] (i.e. audio leads visual impact by 40..200ms)
        acausal_idx = [i for i, l in enumerate(lags) if l <= -2]
        # Plausible causal lags: [-1 .. +8] (i.e. -20ms frame-quantization tolerance up to +160ms)
        causal_idx = [i for i, l in enumerate(lags) if -1 <= l <= 8]

        acausal_mass = pos_corr[:, acausal_idx].mean(dim=-1)
        causal_peak = corr_mat[:, causal_idx].max(dim=-1).values
        acausal_ratio = acausal_mass / (pos_corr[:, causal_idx].mean(dim=-1) + acausal_mass + 1e-4)
        desync_score = 1.0 - causal_peak.clamp(-1.0, 1.0)
        return acausal_ratio, desync_score

    def forward(
        self,
        z_v_raw: torch.Tensor,
        z_a_raw: torch.Tensor,
        phys_aud: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass returning training losses AND per-clip forensic surprise components.

        Args:
            z_v_raw:  [B, T_v, P, D_v] frozen V-JEPA 2 spatiotemporal patch tokens
            z_a_raw:  [B, T_a, D_a]    frozen 50Hz audio encoder frame tokens
            phys_aud: [B, T_a, 8]      50Hz physical acoustic quantities:
                      0: rms_db, 1: onset_flux, 2: spectral_centroid, 3: hf_lf_ratio,
                      4: drr_reverberant_ratio, 5..7: low/mid/high band energies
        """
        B, T_v, P, _ = z_v_raw.shape
        T_a = z_a_raw.shape[1]

        # 1. Visual State & Kinematics Decomposition
        dz_v, d2z_v = self.compute_kinematics(z_v_raw)
        z_v_state = self.vis_state_proj(z_v_raw)  # [B, T_v, P, D]
        z_v_kin = self.vis_kin_proj(torch.cat([dz_v, d2z_v], dim=-1))  # [B, T_v, P, D]

        # 2. Audio Latent Projection (50 Hz)
        z_a = self.aud_proj(torch.cat([z_a_raw, phys_aud], dim=-1))  # [B, T_a, D]

        # Standardize projected latents along feature dim before SIGReg & cross-prediction
        # (ensuring zero-mean unit-scale anchor while SIGReg enforces full isotropic Gaussianity)
        z_a_norm = F.layer_norm(z_a, (self.latent_dim,))
        z_v_global = F.layer_norm(z_v_state.mean(dim=2), (self.latent_dim,))  # [B, T_v, D]

        # 3. Acoustic-Triggered Spatial Contact Attention at visual frame rate T_v
        # Pool 50Hz audio into T_v bins to query which spatial patch p* is physically active
        z_a_tv = F.adaptive_avg_pool1d(z_a_norm.transpose(1, 2), T_v).transpose(1, 2)  # [B, T_v, D]
        da_tv = torch.zeros_like(z_a_tv)
        da_tv[:, 1:] = z_a_tv[:, 1:] - z_a_tv[:, :-1]

        q = self.contact_q(da_tv + z_a_tv).unsqueeze(2)      # [B, T_v, 1, D]
        k = self.contact_k(z_v_kin + z_v_state)              # [B, T_v, P, D]
        v = self.contact_v(z_v_kin)                          # [B, T_v, P, D]
        attn_logits = (q * k).sum(dim=-1) / math.sqrt(self.latent_dim)  # [B, T_v, P]
        attn_weights = F.softmax(attn_logits, dim=-1)                   # [B, T_v, P]

        # Contact-localized visual kinematics & state: [B, T_v, D]
        z_contact_kin = F.layer_norm((attn_weights.unsqueeze(-1) * v).sum(dim=2), (self.latent_dim,))
        z_contact_state = F.layer_norm(
            (attn_weights.unsqueeze(-1) * z_v_state).sum(dim=2), (self.latent_dim,)
        )

        # 4. Forward World Predictor (V -> A at 50 Hz)
        # Upsample contact kinematics + global scene context from T_v to 50Hz T_a via linear interp
        vis_for_aud = F.interpolate(
            (z_contact_kin + z_v_global).transpose(1, 2),
            size=T_a,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)  # [B, T_a, D]
        h_v2a = self.v2a_backbone(vis_for_aud + self.pos_emb_a[:, :T_a])
        pred_a_mu = self.v2a_mu(h_v2a)
        pred_a_logvar = self.v2a_logvar(h_v2a)
        # Stop-gradient on target z_a_norm? Recall LeWM (arXiv:2603.19312): WITH SIGReg, both
        # branches receive gradients cleanly without collapse!
        loss_v2a, surp_v2a_step = self._heteroscedastic_nll(pred_a_mu, pred_a_logvar, z_a_norm)

        # 5. Inverse World Predictor (A -> V at T_v)
        h_a2v = self.a2v_backbone(z_a_tv + self.pos_emb_v[:, :T_v])
        pred_vkin_mu = self.a2v_mu(h_a2v)
        pred_vkin_logvar = self.a2v_logvar(h_a2v)
        loss_a2v, surp_a2v_step = self._heteroscedastic_nll(
            pred_vkin_mu, pred_vkin_logvar, z_contact_kin
        )

        # 6. Intra-Visual Causal World Predictor (V_{<=t} -> V_{t+1})
        # Strictly causal mask so frame t only sees frames 0..t to predict t+1
        vis_comb = F.layer_norm(z_v_global + z_contact_state, (self.latent_dim,))
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T_v - 1, device=z_v_raw.device)
        h_v2v = self.v2v_causal(
            vis_comb[:, :-1] + self.pos_emb_v[:, : T_v - 1],
            mask=causal_mask,
        )
        pred_vnext_mu = self.v2v_mu(h_v2v)
        pred_vnext_logvar = self.v2v_logvar(h_v2v)
        loss_v2v, surp_v2v_step = self._heteroscedastic_nll(
            pred_vnext_mu, pred_vnext_logvar, vis_comb[:, 1:]
        )

        # 7. Physical Causality Probes
        # Probe 1: Impulse-to-Energy Scaling (predicts [rms_db, onset_flux] pooled to T_v)
        phys_aud_tv = F.adaptive_avg_pool1d(phys_aud.transpose(1, 2), T_v).transpose(1, 2)  # [B, T_v, 8]
        imp_in = torch.cat([z_contact_kin, z_v_global], dim=-1)  # [B, T_v, 2D]
        imp_mu = self.impulse_energy_probe(imp_in)
        imp_logvar = self.impulse_energy_logvar(imp_in)
        loss_imp, surp_imp_step = self._heteroscedastic_nll(imp_mu, imp_logvar, phys_aud_tv[:, :, 0:2])

        # Probe 2: Scene/Spatial Scale -> Acoustic DRR & HF/LF Air-Absorption Ratio (indices 3, 4)
        drr_in = torch.cat([z_contact_state, z_v_global], dim=-1)  # [B, T_v, 2D]
        drr_mu = self.depth_acoustics_probe(drr_in)
        drr_logvar = self.depth_acoustics_logvar(drr_in)
        loss_drr, surp_drr_step = self._heteroscedastic_nll(drr_mu, drr_logvar, phys_aud_tv[:, :, 3:5])

        # Probe 3 (Analytical, Zero-Parameter): Micro-Lag Causal Asymmetry @ 50Hz
        # Contact-weighted raw 2nd-order visual acceleration norm upsampled to 50Hz:
        d2z_norm_tv = (attn_weights * d2z_v.float().norm(dim=-1)).sum(dim=-1, keepdim=True)  # [B, T_v, 1]
        vis_imp_50hz = F.interpolate(
            d2z_norm_tv.transpose(1, 2), size=T_a, mode="linear", align_corners=False
        ).squeeze(1)  # [B, T_a]
        aud_onset_50hz = phys_aud[:, :, 1].float()  # spectral flux onset @ 50Hz
        acausal_ratio, desync_score = self.compute_micro_lag_asymmetry(vis_imp_50hz, aud_onset_50hz)

        # 8. SIGReg Isotropic Gaussian Regularization across visual & audio latents
        loss_sigreg = 0.5 * (self.sigreg(z_a_norm) + self.sigreg(vis_comb))

        total_loss = (
            loss_v2a
            + loss_a2v
            + loss_v2v
            + 0.5 * loss_imp
            + 0.5 * loss_drr
            + self.sigreg_weight * loss_sigreg
        )

        # Raw uncalibrated L2 baseline (for clean ablation comparison!)
        raw_l2_v2a = (pred_a_mu - z_a_norm).pow(2).mean(dim=(1, 2))
        raw_l2_a2v = (pred_vkin_mu - z_contact_kin).pow(2).mean(dim=(1, 2))

        # Per-clip forensic surprise vector (focusing on top-25% peak surprise moments + mean)
        def _agg_top_mean(step_s: torch.Tensor) -> torch.Tensor:
            k = max(1, step_s.shape[1] // 4)
            topk_val = torch.topk(step_s, k=k, dim=-1).values.mean(dim=-1)
            return 0.5 * step_s.mean(dim=-1) + 0.5 * topk_val

        vis_curvature = self.compute_latent_curvature(vis_comb)

        return {
            "loss": total_loss,
            "loss_v2a": loss_v2a.detach(),
            "loss_a2v": loss_a2v.detach(),
            "loss_v2v": loss_v2v.detach(),
            "loss_imp": loss_imp.detach(),
            "loss_drr": loss_drr.detach(),
            "loss_sigreg": loss_sigreg.detach(),
            # Forensic component scores [B] (higher = more anomalous / fake):
            "s_raw_l2": (raw_l2_v2a + raw_l2_a2v).detach(),
            "s_v2a": _agg_top_mean(surp_v2a_step).detach(),
            "s_a2v": _agg_top_mean(surp_a2v_step).detach(),
            "s_v2v": _agg_top_mean(surp_v2v_step).detach(),
            "s_curv": vis_curvature.detach(),
            "s_imp": _agg_top_mean(surp_imp_step).detach(),
            "s_drr": _agg_top_mean(surp_drr_step).detach(),
            "s_acausal": acausal_ratio.detach(),
            "s_desync": desync_score.detach(),
            # Spatiotemporal localization maps for interpretability:
            "attn_map": attn_weights.detach(),        # [B, T_v, P]
            "surp_v2a_curve": surp_v2a_step.detach(), # [B, T_a]
        }

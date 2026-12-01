<div align="center">

# Prefix-Consistent Dual-Head Conditional Typicality Flows<br>for Offline and Anytime One-Class Audio-Visual Forensics

**M-CTF — Synthetic-Free Causal Normalizing Flows with Localized & Sequential Conformal Control**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Training Protocol](https://img.shields.io/badge/Training-100%25%20Authentic%20(0%20Synthetic%20Clips)-0D9488)](#overview)
[![Streaming Latency](https://img.shields.io/badge/Streaming-t%3D0%20Causal%20(RTF%20%3D%200.46x)-1D4ED8)](#anytime-t0-streaming--authentic-scaling)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

[**Overview**](#overview) · [**Guidance-Spectrum Mechanism**](#guidance-spectrum-mechanism) · [**Held-Out Benchmarks**](#held-out-multimodal-benchmarks) · [**Anytime Streaming**](#anytime-t0-streaming--authentic-scaling) · [**Repository Structure**](#repository-structure) · [**Quick Start**](#quick-start)

</div>

---

## Overview

One-class audio-visual forensics authenticates video by modeling the conditional dynamics of natural recordings without synthetic training examples. Modern diffusion and native audio-visual transformers challenge static one-class detectors at both ends of the guidance spectrum:

1. **Guidance-Spectrum Polarization**: Under weak classifier-free guidance (`CFG`), conditional dispersion contracts below the authentic reference ($\sigma_{\mathrm{cond}}^2 < 1$), placing generated trajectories inside the marginal high-density region and inverting one-sided likelihood scores. At the opposite end, dual-stream joint audio-visual diffusion (`LTX-2`) enforces tighter cross-modal attention coupling than reverberant speech, inverting pure synchronization detectors below chance.
2. **Streaming Causality & Multiplicity**: Whole-clip tracklets and clip-level covariance normalization preclude live $t=0$ inference, while repeated single-window thresholding across incoming chunks inflates family-wise false alarms.
3. **Framing Heterogeneity & Camera Motion**: One-dimensional face-scale localization conflates studio portraits with handheld wild-scene faces, whereas conditioning on optical flow exposes thresholds to camera-pan shifts.

**Multimodal Conditional Typicality Flows (`M-CTF`)** addresses these challenges within a unified prefix-consistent architecture built on **three frozen causal encoders** (`DINOv2-B/14`, causal `WavLM-Base+`, and sliding-window `CLAP`), trained exclusively on $N_{\mathrm{fit}} = 22{,}480$ authentic clips (`0` synthetic training or calibration clips):

<p align="center">
  <img src="assets/fig1_overview.png" width="99%" alt="M-CTF Architecture Overview">
</p>

- **Head 1 — Causal Cholesky-RQS Innovation Flows**: Autoregressive rational-quadratic spline flows over coarse ($d_{b_1}=12$) and fine ($d_{b_2}=36$) authentic PCA subspaces isolate step-to-step transition drift and autocorrelation mismatch under low-guidance variance contraction (`Theorem 3.1`).
- **Head 2 — Prefix-Schur Cross-Modal & Kinematic Flows**: Twenty prefix-Schur residual channels and monotone dead-zone typicality shells $E_1(u)$ ($\kappa=1.5$) test bidirectional cross-modal alignment and lip-jaw pose, velocity, and acceleration without penalizing quiet-speech pauses.
- **2-D Motion-Invariant Framing Localization**: Adaptive Gaussian kernel calibration over $(\widetilde{\log\mathrm{FAR}}, u_{\mathrm{ctx}})$ separates studio portraits from cluttered wild scenes with `0.0%` camera-pan threshold shift (`Proposition 3.3`).
- **Anytime $t=0$ Excess Order-Statistic Stopping**: Scalar excess calibration against a face-gated baseline curve $\tau_{\mathrm{base}}(g_t)$ controls family-wise streaming Type-I error in finite samples (`Theorem 3.2`) at `367 ms` per `0.8 s` chunk (`RTF = 0.46x`).

---

## Guidance-Spectrum Mechanism

Multi-seed controlled sweeps across portrait diffusion (`Ditto`) and 5B-parameter open-scene `Wan 2.2` validate the variance-drift decomposition (`Theorem 3.1`):

<p align="center">
  <img src="assets/fig2_cfg_mechanism.png" width="99%" alt="Multi-Seed Guidance-Spectrum Verification">
</p>

| Model | Guidance $w$ | Energy Gap $\Delta\mathcal{E}_{48}$ | `1-Sided` AUC | `Head 2` AUC | `Head 1` AUC | **`M-CTF` AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ditto` | `0.5` | `-0.13` | 5.1 | 60.2 | 94.9 | **96.9** |
| `Ditto` | `1.0` | `-0.11` | 9.0 | 58.2 | 89.5 | **93.4** |
| `Ditto` | `2.0` | `-0.09` | 10.9 | 49.2 | **84.0** | 82.0 |
| `Ditto` | `7.0` | `-0.03` | 18.8 | 48.4 | **85.9** | 78.5 |
| `Ditto` | `12.0` | `-0.00` | 37.1 | 57.8 | **92.2** | 87.5 |
| `Wan 2.2` (5B DiT) | `1.0` | `+0.01` | 58.3 | 51.4 | **86.8** | 77.1 |
| `Wan 2.2` (5B DiT) | `4.0` | `-0.01` | 58.3 | 47.2 | **91.0** | 84.7 |
| `Wan 2.2` (5B DiT) | `7.5` | `+0.01` | 62.5 | 40.3 | **86.8** | 76.4 |

---

## Held-Out Multimodal Benchmarks

All model weights, subspace projections, reference pools, and stopping cutoffs are frozen once on authentic data prior to single-pass evaluation (`FreeTSA` RFC-3161 serials `0x0AD3CCC7` and `0x0ADAB3D7`). Offline evaluation reports threshold-free `AUC` (%) alongside empirical authentic `FPR` (%) and `TPR` (%) at nominal $\alpha = 5\%$:

| Detector | Protocol | `LTX-2-120` (AUC / FPR / TPR) | `Avatar-600` (AUC / FPR / TPR) | `NativeAV-300` (AUC / FPR / TPR) | `OpenT2AV-600` (AUC / FPR / TPR) | **Mean AUC** | **Max FPR** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeMamba*` (Cal.) | Sup. | 63.5 / 20.0 / 38.3 | 67.4 / 37.7 / 63.0 | 79.2 / 2.0 / 14.7 | 75.8 / 2.3 / 16.3 | 71.5 | 37.7% |
| `Open-AVFF*` (Cal.) | Sup. | 55.4 / 6.7 / 11.7 | 48.7 / 20.0 / 15.7 | 55.4 / 2.0 / 4.7 | 42.1 / 5.3 / 3.3 | 50.4 | 20.0% |
| `AVAD` | Real-Only | 33.2 / 16.7 / 11.7 | 42.9 / 28.0 / 23.7 | 23.4 / 4.0 / 0.0 | 31.1 / 4.3 / 0.0 | 32.6 | 28.0% |
| `AVH-Align` | Real-Only | 26.4 / 8.3 / 0.0 | 50.0 / 9.3 / 3.7 | 49.9 / 5.3 / 2.7 | 50.3 / 5.3 / 6.3 | 44.1 | 9.3% |
| `Mondrian-CLIP+CLAP` | Real-Only | 46.4 / 20.0 / 13.3 | 87.7 / 30.3 / 87.7 | 58.5 / 23.3 / 22.7 | 65.0 / 20.3 / 39.7 | 64.4 | 30.3% |
| `D3` (`DINOv2-L`) | Real-Only | 62.0 / 3.3 / **13.3** | 57.3 / 0.3 / 6.3 | 61.9 / 4.0 / 6.7 | 55.7 / 3.3 / 10.0 | 59.2 | 4.0% |
| `ReStraV-TFCurv` | Real-Only | 61.1 / 3.3 / 10.0 | 76.9 / 0.7 / 8.0 | 66.4 / 4.7 / 13.3 | 54.4 / 3.7 / 4.7 | 64.7 | 4.7% |
| `Non-Causal 6-Enc. Flow` | Real-Only | 62.1 / 11.7 / 25.0 | 86.9 / 17.3 / 73.7 | **80.3** / 12.7 / 29.3 | **74.6** / 8.3 / 25.0 | **76.0** | 17.3% |
| **`M-CTF` (Ours, 3-Enc.)** | **Real-Only** | **69.7** / 3.3 / 10.0 | **88.3** / 2.0 / **35.0** | 75.4 / 2.7 / **18.7** | 70.0 / 2.0 / **25.3** | 75.9 | **3.3%** |

---

## Anytime $t=0$ Streaming & Operational Scope

<p align="center">
  <img src="assets/fig3_streaming_and_scaling.png" width="99%" alt="Anytime t=0 Streaming and Authentic Data Scaling">
</p>

- **Real-Time $t=0$ Sequential Control**: End-to-end causal extraction and dual-head scoring run in `367.2 ms` per `0.80 s` chunk (`RTF = 0.459x` on one NVIDIA RTX PRO 6000 GPU). Excess order-statistic stopping (`Theorem 3.2`) holds family-wise `Anytime FPR <= 5.0%` across all five authentic cohorts (`3.75%` worst dev cohort; `5.00%` on post-freeze `LTX-2`) while detecting `EchoMimic` (`92.1%` trajectory AUROC, `45.0%` within-4s TPR) and low-guidance `Ditto` at a `1.6 s` median alarm delay.
- **Operational Scope & Six-Suite Type-I Audit**: Across all six evaluation suites (`1,160` held-out authentic clips), `M-CTF` maintains `FPR <= 3.3%`, and abstains cleanly without false-alarm inflation on late-annealed `Hallo3` ($w(t) \to 1$ driven by authentic speech) and local spatial face swaps (`DFDC-600`):

<p align="center">
  <img src="assets/fig4_boundary_audit.png" width="56%" alt="Operational Scope and Six-Suite FPR Audit">
</p>

---

## Repository Structure

```text
├── assets/                                         # Architecture & benchmark figures
├── causal_av_jepa/                                 # Core causal front-end & dual-head flow modules
│   ├── unified_mctf_causal.py                      # 0.00 s lookahead 3-stream extractor & Head 1 Cholesky-RQS flow
│   ├── ego_stabilizer.py                           # Causal Lucas-Kanade RANSAC interior frame stabilization
│   ├── rq_spline_ctf.py                            # Monotone rational-quadratic spline primitives
│   ├── m_ctf_v3.py                                 # Multi-band (d = 12 + 36) Cholesky-RQS primitives
│   └── m_ctf_final.py                              # Dead-zone shell E_1(u), face gate & conformal p-value transforms
├── scripts/                                        # End-to-end extraction, fitting, calibration & evaluation pipeline
│   ├── phase1c_extract_causal_real.py              # Causal 3-backbone feature extraction (authentic corpus)
│   ├── phase1c_extract_causal_eval.py              # Causal 3-backbone feature extraction (evaluation suites)
│   ├── phase1c_train_and_verify_gate1.py           # Head 1 causal flow training & subspace projection
│   ├── phase1_5b_schur_kinematics_and_tailcal.py   # Head 2 20-channel Prefix-Schur & lip-jaw kinematic flows
│   ├── phase1_5_final_lock_and_verify.py           # 2-D static framing-kernel conformal calibration
│   ├── phase2_t21_cfg_multiseed_eval.py            # Theorem 3.1 variance-drift decomposition & CFG sweeps
│   ├── phase2_t22_prefix_max_streaming.py          # Theorem 3.2 t=0 anytime excess order-statistic streaming
│   ├── phase2_t23_calibration_and_highrecall_pan.py # Proposition 3.3 calibration & camera-motion audit
│   ├── phase2_t24_gate2_prelock.py                 # RFC-3161 cryptographic pre-lock (Serial 0x0AD3CCC7)
│   ├── phase2_stepA_postlock_diagnostics_and_5k.py # Exact 12+36 split, cluster bootstrap & 5k scaling control
│   ├── phase3_stepB_preblind_addendum_lock.py      # Pre-evaluation addendum RFC-3161 lock (Serial 0x0ADAB3D7)
│   ├── phase3_stepC1_generate_hallo3_and_ltx2_blinds.py # Post-freeze LTX-2-120 & Hallo3-100 synthesis
│   ├── phase3_stepC2_singlepass_blind_eval.py      # Single-pass evaluation across all six held-out benchmarks
│   └── paper_figures/                              # Vector figure reproduction scripts
├── tests/
│   └── test_prefix_consistency.py                  # End-to-end prefix-truncation & suffix-swap causality test
├── results/unified_mctf_p1/                        # Locked JSON evaluation reports & FreeTSA RFC-3161 (.tsr) tokens
└── verify_reproducibility.py                       # Fast standalone SHA-256, RFC-3161, theorem & causality verifier
```

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/cchao-jlu/M-CTF.git
cd M-CTF
pip install -r requirements.txt
```

### 2. Verify Cryptographic Lineage, Theoretical Identities & Prefix Causality

Runs in `< 5 seconds` without external video datasets or backbone downloads:

```bash
python3 verify_reproducibility.py
```

### 3. End-to-End Causal Pipeline & Evaluation

Frozen foundation backbones (`facebook/dinov2-base`, `microsoft/wavlm-base-plus`, `laion/larger_clap_general`) and `YuNet` (`face_detection_yunet_2023mar.onnx`) require zero synthetic fine-tuning:

```bash
# 1. Extract strictly causal 3-backbone features on unlabeled authentic clips
python3 -u scripts/phase1c_extract_causal_real.py

# 2. Fit Head 1 causal Cholesky-RQS innovation flows & Head 2 Prefix-Schur flows + 2-D calibration
python3 -u scripts/phase1c_train_and_verify_gate1.py
python3 -u scripts/phase1_5b_schur_kinematics_and_tailcal.py
python3 -u scripts/phase1_5_final_lock_and_verify.py

# 3. Run end-to-end prefix-consistency unit test, CFG sweeps, t=0 streaming & held-out evaluation
python3 -u tests/test_prefix_consistency.py
python3 -u scripts/phase2_t21_cfg_multiseed_eval.py
python3 -u scripts/phase2_t22_prefix_max_streaming.py
python3 -u scripts/phase3_stepC2_singlepass_blind_eval.py

# 4. Regenerate Figures 2-4 directly from locked JSON evaluation reports
python3 -u scripts/paper_figures/generate_figures.py
```

---

## License

Released under the [MIT License](LICENSE).

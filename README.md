<div align="center">

# Beyond One-Sided Likelihoods: Multimodal Conditional Typicality Flows<br>for Causal One-Class Audio-Visual Forensics

**Chao Chen**, **Yiqi Tong**, **Fuzhen Zhuang**  
*Beihang University, Beijing, China*  
`cchao@buaa.edu.cn` · `zhuangfuzhen@buaa.edu.cn`

[![arXiv](https://img.shields.io/badge/arXiv-2612.09929-B31B1B.svg)](https://arxiv.org/abs/2612.09929)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Training Protocol](https://img.shields.io/badge/Training-100%25%20Authentic%20(0%20Synthetic%20Clips)-0D9488)](#overview)
[![Streaming Latency](https://img.shields.io/badge/Streaming-t%3D0%20Causal%20(RTF%20%3D%200.46x)-1D4ED8)](#anytime-t0-streaming--operational-scope)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

[**Paper (arXiv)**](https://arxiv.org/abs/2612.09929) · [**Overview**](#overview) · [**Guidance-Spectrum Mechanism**](#guidance-spectrum-mechanism) · [**Cross-Benchmark Evaluation**](#cross-benchmark-evaluation) · [**Anytime Streaming & Diagnostics**](#anytime-t0-streaming--operational-scope) · [**Repository Structure**](#repository-structure) · [**Quick Start**](#quick-start) · [**Citation**](#citation)

</div>

---

## Overview

One-class audio-visual forensics authenticates media by testing conformity to the conditional law of natural recordings without synthetic supervision. Yet existing detectors rely on one-sided density or synchronization scores that invert across the guidance spectrum:

1. **Bi-Directional Typicality Inversion**: Under weak classifier-free guidance (`CFG`), seed-level conditional dispersion contracts deep inside the authentic high-density core ($\sigma_w^2 < 1$, $\Delta\mathcal{E}(w) < 0$), inverting one-sided likelihood scores below chance (`Proposition 3.1`). Conversely, dual-stream joint audio-visual attention (`LTX-2`) enforces tighter cross-modal coupling without room reverberation than natural speech, inverting similarity detectors below chance.
2. **Streaming Causality & Sequential Multiplicity**: Whole-clip face tracks and clip-level normalization preclude live $t=0$ inference, whereas repeated single-window thresholding across incoming chunks inflates family-wise false alarms and infinite-horizon martingales reduce short-horizon recall.
3. **Framing Heterogeneity & Camera Motion**: Authentic dispersion differs sharply between studio portraits and handheld wild-scene faces at matched face area ratios (`FAR`); 1-D scale pooling inflates wild-face false alarms, whereas optical-flow conditioning exposes thresholds to camera-pan drift.

<p align="center">
  <img src="assets/fig1_motivation.png" width="58%" alt="Conditional Density Landscape vs. Prefix Typicality (M-CTF)">
</p>

**Multimodal Conditional Typicality Flows (`M-CTF`)** formulates real-only authentication as prefix conditional typicality testing over $0.8\text{ s}$ causal steps using **three frozen encoders** (`DINOv2-B/14`, buffered `WavLM-Base+`, and sliding-window `CLAP`), trained exclusively on $N_{\mathrm{fit}} = 22{,}480$ authentic clips (`0` synthetic training, validation, or calibration clips):

<p align="center">
  <img src="assets/fig1_overview.png" width="99%" alt="M-CTF Prefix Conditional Typicality Architecture">
</p>

- **Temporal Innovation Flow ($\mathcal{F}_{\mathrm{innov}}$)**: Autoregressive Cholesky rational-quadratic spline (`Cholesky-RQS`) flows over coarse ($d_{\mathrm{coarse}}=12$) and fine ($d_{\mathrm{fine}}=36$) authentic PCA subspaces condition on causal prefix state $H_{<m}$ to isolate step-to-step transition drift, 3-step variance ratios $\mathrm{VR}_3$, and predictive log-likelihood gain under variance contraction (`Proposition 3.1`).
- **Cross-Modal Schur Residual Flow ($\mathcal{F}_{\mathrm{cross}}$)**: Twenty prefix-Schur subspace Cholesky-RQS flows and orthogonal Mahalanobis complements pair folded two-sided tails $\psi(|u|-c_0)$ (penalizing both decoupling and synthetic over-coupling) with dead-zone typicality shells $\phi_\kappa(u) = \psi(u) + \psi(-u-\kappa)$ ($\kappa=1.5$), suppressing quiet-speech pause variance by $>9\times$ on $[-\kappa, 0]$.
- **Motion-Free 2-D Framing Localization**: Adaptive $k$-NN Gaussian kernel calibration over $c_{\mathrm{loc}} = (\log\mathrm{FAR}, \lambda_{\mathrm{ctx}} u_{\mathrm{ctx}})$ separates handheld wild scenes from studio portraits using static `DINOv2` layout tokens with `0.00%` camera-pan threshold drift (`Proposition 3.3`).
- **Anytime $t=0$ Trajectory-Excess Stopping**: Calibrating trajectory excess $E(X) = \max_{1 \le m \le M}(S_m(X_{1:m}) - \tau_{\mathrm{base}}(g_m))$ via order statistic $\hat{\delta}_M$ guarantees finite-sample family-wise Type-I control from $t=0$ (`Theorem 3.2`) at `367.16 ms` per `0.80 s` chunk (`RTF = 0.46x`), recovering one-sided likelihoods ($\kappa \to \infty$), static alignment ($H_{<m} \equiv \varnothing$), 1-D scale-localized CP ($\lambda_{\mathrm{ctx}} = 0$), and unadjusted sequential rules ($\tau_{\mathrm{base}} \equiv 0$) as special cases.

---

## Guidance-Spectrum Mechanism

Multi-seed controlled sweeps across portrait diffusion (`Ditto`, $8 \text{ speakers} \times 6 \text{ scales} \times 4 \text{ seeds}$) and 5B-DiT open-scene `Wan 2.2` ($6 \text{ scene clusters} \times 5 \text{ scales} \times 4 \text{ seeds}$) directly verify the variance-drift decomposition (`Proposition 3.1`):

<p align="center">
  <img src="assets/fig2_cfg_mechanism.png" width="99%" alt="Multi-Seed Guidance-Spectrum Verification">
</p>

| Model | Guidance $w$ | Energy Gap $\Delta\mathcal{E}(w)$ | `1-Sided` AUC | `Schur` ($\mathcal{F}_{\mathrm{cross}}$) AUC | `Innov.` ($\mathcal{F}_{\mathrm{innov}}$) AUC | **`M-CTF` AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ditto` | `0.5` | `-0.126` | 5.08 | 60.16 | 94.92 | **96.88** |
| `Ditto` | `1.0` | `-0.114` | 8.98 | 58.20 | 89.45 | **93.36** |
| `Ditto` | `2.0` | `-0.086` | 10.94 | 49.22 | **83.98** | 82.03 |
| `Ditto` | `4.0` | `-0.069` | 11.72 | 47.66 | **79.30** | 75.39 |
| `Ditto` | `7.0` | `-0.030` | 18.75 | 48.44 | **85.94** | 78.52 |
| `Ditto` | `12.0` | `-0.004` | 37.11 | 57.81 | **92.19** | 87.50 |
| `Wan 2.2` (5B DiT) | `1.0` | `+0.007` | 58.33 | 51.39 | **86.81** | 77.08 |
| `Wan 2.2` (5B DiT) | `4.0` | `-0.010` | 58.33 | 47.22 | **90.97** | 84.72 |
| `Wan 2.2` (5B DiT) | `7.5` | `+0.014` | 62.50 | 40.28 | **86.81** | 76.39 |

---

## Cross-Benchmark Evaluation

All flow weights, authentic PCA subspaces, 2-D reference pools, and sequential cutoffs are frozen once on authentic splits prior to single-pass held-out evaluation (`FreeTSA` RFC-3161 serials `0x0AD3CCC7` and `0x0ADAB3D7`). Across seven public and held-out multimodal benchmarks (`5,196` clips; `THB`: TalkingHeadBench `THB-600`), offline evaluation at nominal level $\alpha = 5\%$ reports threshold-free `AUROC` (%) and worst-case authentic `FPR` (%) over public (`Dev`) and generative held-out (`Held`) benchmarks:

| Method | Protocol | `FakeAVCeleb` | `MAVOS-DD` | `MVAD` | `THB` | `LTX-2` | `NativeAV` | `OpenT2AV` | **Avg. AUC** | **Dev FPR** | **Held FPR** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeMamba*` (Def.) | Sup. | 50.96 | 71.43 | 70.82 | 67.58 | 63.39 | 79.19 | 75.83 | 68.46 | 98.75% | 97.00% |
| `DeMamba*` (Cal.) | Sup. | 50.93 | 71.44 | 70.82 | 67.44 | 63.47 | 79.16 | 75.84 | 68.44 | 41.25% | 37.67% |
| `Open-AVFF*` (Cal.) | Sup. | 67.10 | 64.88 | 55.80 | 48.65 | 55.38 | 55.38 | 42.13 | 55.62 | 9.50% | 20.00% |
| `AVAD` | Real-Only | **80.60** | 68.73 | 50.73 | 42.85 | 33.17 | 23.41 | 31.09 | 47.23 | 43.33% | 28.00% |
| `AVH-Align` | Real-Only | 71.81 | 49.59 | 56.44 | 50.01 | 26.36 | 49.88 | 50.28 | 50.62 | 12.00% | 9.33% |
| `Mondrian-CLIP+CLAP` | Real-Only | 74.12 | 77.01 | 60.87 | 87.73 | 46.42 | 58.48 | 64.99 | 67.09 | 18.00% | 30.33% |
| `D3` (`CLIP-B/16`) | Real-Only | 40.32 | 54.57 | 60.66 | 46.59 | 67.22 | 61.33 | 54.68 | 55.05 | 8.25% | 6.00% |
| `D3` (`DINOv2-L`) | Real-Only | 49.30 | 52.66 | 61.95 | 57.25 | 61.97 | 61.85 | 55.65 | 57.23 | 8.50% | 4.00% |
| `ReStraV-OC21D` | Real-Only | 49.62 | 52.67 | 46.97 | 62.29 | 45.75 | 48.75 | 53.81 | 51.41 | **4.80%** | **2.00%** |
| `ReStraV-TFCurv` | Real-Only | 62.89 | 54.90 | 48.14 | 76.94 | 61.08 | 66.42 | 54.35 | 60.67 | 9.00% | 4.67% |
| **`M-CTF` (Ours)** | **Real-Only** | 74.68 | **78.12** | **71.80** | **88.29** | **69.69** | **75.43** | **70.03** | **75.43** | 5.00% | 3.33% |

Over the four generative held-out benchmarks (`LTX-2-120`, `THB-600`, `NativeAV-300`, `OpenT2AV-600`), `M-CTF` attains **75.86%** mean AUROC and more than doubles deployed $\alpha=5\%$ recall (`22.25%` vs. `9.08%` for `D3 (DINOv2-L)`) among detectors maintaining held-out `FPR <= 5%`, transferring zero-shot to `Hallo` (`92.89%`), `LivePortrait` (`91.88%`), `AniPortrait` (`91.36%`), Google `Veo 3` (`85.90%`), `Wan 2.6` (`85.57%`), and `Sora 2` (`77.84%`).

---

## Anytime $t=0$ Streaming & Operational Scope

<p align="center">
  <img src="assets/fig3_streaming_and_scaling.png" width="99%" alt="Anytime t=0 Streaming and Authentic Data Scaling">
</p>

- **Real-Time $t=0$ Sequential Control (`Theorem 3.2`)**: End-to-end causal extraction and dual-flow scoring run in `367.16 ms` per `0.80 s` chunk (`RTF = 0.46x` on one NVIDIA RTX PRO 6000 Blackwell GPU). Trajectory-excess order-statistic stopping holds family-wise `Anytime FPR <= 5.00%` across all five authentic stream sources (`3.75%` worst dev source; `5.00%` on post-freeze `LTX-2-120`) while detecting `EchoMimic` (`92.09%` running-max AUROC, `45.00%` within-4s TPR) and weak-guidance `Ditto` (`20.83%` TPR) at a `1.60 s` median alarm delay.
- **Subspace, Framing-Group & Sequential Concentration Diagnostics**: Coarse (`12-D`) vs. fine (`36-D`) subspace analysis confirms persistent fine-band contraction ($\sigma_w^2 = 0.48$ at $w=4.0$), 2-D static framing localization keeps conditional authentic FPR $\le 3.50\%$ across all five framing groups (vs. `11.82%`–`16.75%` under 1-D pooling), and empirical anytime FPR concentrates tightly around the exact $\mathrm{Beta}(29, 568)$ ($4\text{ s}$) and $\mathrm{Beta}(4, 77)$ ($8\text{ s}$) laws:

<p align="center">
  <img src="assets/fig5_appendix_diagnostics.png" width="99%" alt="Subspace, Framing-Group, and Sequential Calibration Diagnostics">
</p>

- **Operational Scope & Six-Suite Type-I Audit**: Across all six held-out benchmarks (`1,160` authentic clips), `M-CTF` maintains per-benchmark `FPR <= 3.33%` (`1.64%` pooled FPR), and abstains cleanly without false-alarm inflation on late-annealed `Hallo3-100` ($w(t) \to 1$ driven by authentic speech) and localized spatial face swaps (`DFDC-600`):

<p align="center">
  <img src="assets/fig4_boundary_audit.png" width="56%" alt="Operational Scope and Held-Out Authentic FPR Analysis">
</p>

---

## Repository Structure

```text
├── assets/                                         # Architecture, mechanism, streaming & diagnostic figures
├── causal_av_jepa/                                 # Core causal front-end & complementary typicality flow modules
│   ├── unified_mctf_causal.py                      # 0.00 s lookahead 3-stream extractor & F_innov Cholesky-RQS flow
│   ├── ego_stabilizer.py                           # Causal Lucas-Kanade RANSAC interior frame stabilization
│   ├── rq_spline_ctf.py                            # Monotone rational-quadratic spline primitives
│   ├── m_ctf_v3.py                                 # Multi-band (d = 12 + 36) Cholesky-RQS primitives
│   └── m_ctf_final.py                              # Dead-zone shell phi_kappa(u), face gate & conformal p-values
├── scripts/                                        # End-to-end extraction, fitting, calibration & evaluation pipeline
│   ├── phase1c_extract_causal_real.py              # Causal 3-backbone feature extraction (authentic corpus)
│   ├── phase1c_extract_causal_eval.py              # Causal 3-backbone feature extraction (evaluation benchmarks)
│   ├── phase1c_train_and_verify_gate1.py           # F_innov causal flow training & subspace projection
│   ├── phase1_5b_schur_kinematics_and_tailcal.py   # F_cross 20-channel Prefix-Schur & lip-jaw kinematic flows
│   ├── phase1_5_final_lock_and_verify.py           # Motion-free 2-D framing-kernel conformal calibration
│   ├── phase2_t21_cfg_multiseed_eval.py            # Proposition 3.1 variance-drift decomposition & CFG sweeps
│   ├── phase2_t22_prefix_max_streaming.py          # Theorem 3.2 t=0 anytime excess order-statistic streaming
│   ├── phase2_t23_calibration_and_highrecall_pan.py # Proposition 3.3 2-D calibration & camera-motion robustness
│   ├── phase2_t24_gate2_prelock.py                 # RFC-3161 cryptographic pre-lock (Serial 0x0AD3CCC7)
│   ├── phase2_stepA_postlock_diagnostics_and_5k.py # Exact 12+36 split, cluster bootstrap & 5k scaling control
│   ├── phase3_stepB_preblind_addendum_lock.py      # Pre-evaluation addendum RFC-3161 lock (Serial 0x0ADAB3D7)
│   ├── phase3_stepC1_generate_hallo3_and_ltx2_blinds.py # Post-freeze LTX-2-120 & Hallo3-100 synthesis
│   ├── phase3_stepC2_singlepass_blind_eval.py      # Single-pass evaluation across all six held-out benchmarks
│   └── paper_figures/                              # Self-contained vector figure reproduction scripts (Figs. 1-6)
├── tests/
│   └── test_prefix_consistency.py                  # End-to-end prefix-truncation & suffix-swap causality test
├── results/unified_mctf_p1/                        # Locked JSON evaluation reports & FreeTSA RFC-3161 (.tsr) tokens
└── verify_reproducibility.py                       # Fast standalone SHA-256, RFC-3161, theory & causality verifier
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

Runs in `< 5 seconds` without external video datasets or foundation-backbone downloads:

```bash
python3 verify_reproducibility.py
```

### 3. End-to-End Causal Pipeline & Evaluation

Frozen foundation backbones (`facebook/dinov2-base`, `microsoft/wavlm-base-plus`, `laion/larger_clap_general`) and `YuNet` (`face_detection_yunet_2023mar.onnx`) require zero synthetic fine-tuning:

```bash
# 1. Extract strictly causal 3-backbone features on unlabeled authentic clips
python3 -u scripts/phase1c_extract_causal_real.py

# 2. Fit Temporal Innovation Flow (F_innov) & Cross-Modal Schur Flow (F_cross) + 2-D calibration
python3 -u scripts/phase1c_train_and_verify_gate1.py
python3 -u scripts/phase1_5b_schur_kinematics_and_tailcal.py
python3 -u scripts/phase1_5_final_lock_and_verify.py

# 3. Run end-to-end prefix-consistency unit test, CFG sweeps, t=0 streaming & held-out evaluation
python3 -u tests/test_prefix_consistency.py
python3 -u scripts/phase2_t21_cfg_multiseed_eval.py
python3 -u scripts/phase2_t22_prefix_max_streaming.py
python3 -u scripts/phase3_stepC2_singlepass_blind_eval.py

# 4. Regenerate Figures 1-6 directly from locked JSON evaluation reports
python3 -u scripts/paper_figures/build_fig1_motivation.py
python3 -u scripts/paper_figures/build_fig1_overview.py
python3 -u scripts/paper_figures/generate_figures.py
```

---

## Citation

If you find `M-CTF` useful in your research, please consider citing our [arXiv preprint](https://arxiv.org/abs/2612.09929):

```bibtex
@article{chen2026mctf,
  title         = {Beyond One-Sided Likelihoods: Multimodal Conditional Typicality Flows for Causal One-Class Audio-Visual Forensics},
  author        = {Chen, Chao and Tong, Yiqi and Zhuang, Fuzhen},
  journal       = {arXiv preprint arXiv:2612.09929},
  year          = {2026},
  eprint        = {2612.09929},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.09929}
}
```

---

## License

Released under the [MIT License](LICENSE).

<div align="center">

# Beyond One-Sided Likelihoods: Multimodal Conditional Typicality Flows<br>for Causal One-Class Audio-Visual Forensics

**Chao Chen**, **Yiqi Tong**, **Fuzhen Zhuang**  
*Beihang University, Beijing, China*  
`cchao@buaa.edu.cn` · `zhuangfuzhen@buaa.edu.cn`

[![arXiv](https://img.shields.io/badge/arXiv-2612.09929-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.09929)
[![PDF](https://img.shields.io/badge/Paper-PDF-D97706?logo=adobeacrobatreader&logoColor=white)](https://arxiv.org/pdf/2612.09929)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Training Protocol](https://img.shields.io/badge/Training-100%25%20Authentic%20(0%20Fakes)-0D9488)](#overview)
[![Streaming Latency](https://img.shields.io/badge/Streaming-t%3D0%20Causal%20(RTF%20%3D%200.46x)-1D4ED8)](#anytime-streaming--operational-scope)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

[**Paper (arXiv)**](https://arxiv.org/abs/2612.09929) · [**News**](#news--release-status) · [**Overview**](#overview) · [**Quick Start**](#quick-start) · [**Main Results**](#main-results) · [**Full Pipeline**](#dataset-preparation--full-pipeline) · [**Citation**](#citation)

</div>

---

> [!NOTE]
> **TL;DR:** **M-CTF** is a **100% authentic-only** (`0` synthetic training, validation, or calibration clips) and **strictly causal** (`t = 0`, `RTF = 0.46x`, over twice real-time speed) audio-visual forensics framework. By pairing a causal *temporal innovation flow* with a two-sided *cross-modal Schur residual flow* under motion-free 2D framing calibration and excess order-statistic stopping, M-CTF resolves **bi-directional typicality inversion** (weak-CFG variance contraction & joint-AV over-coupling), reaching **75.43% Avg. AUROC** across 7 multimodal benchmarks while bounding held-out authentic FPR to **<= 3.33%**.

<p align="center">
  <img src="assets/fig1_motivation.png" width="58%" alt="Conditional Density Landscape vs. Prefix Typicality (M-CTF)">
</p>
<p align="center">
  <em><strong>Figure 1.</strong> Conditional density landscape vs. prefix typicality. Across temporal variance (CFG) and audio-visual coupling, <strong>(a)</strong> weak guidance and joint audio-visual attention contract synthetic streams onto the high-density core accepted by one-sided likelihoods; <strong>(b)</strong> M-CTF rejects the over-typical core and exposes prefix innovation drift outside the authentic typicality shell.</em>
</p>

---

## News & Release Status

- **[2026-12-11]** Synchronized finalized publication figures (`Figs. 1–6`, including clean 4-curve `Figure 3`) and added sub-component ablations & 5-hyperparameter calibration sensitivity sweeps (`scripts/phase3_stepD_sensitivity_and_ablations.py`, `results/unified_mctf_p1/e3_e4_sensitivity_and_ablations_report.json`).
- **[2026-12-08]** Added 3D conditional density motivation figure (`Figure 1`), synchronized 2-decimal precision figures (`Figs. 1–6`), and updated arXiv citation metadata (`arXiv:2612.09929`).
- **[2026-12-06]** Preprint released on arXiv: [arXiv:2612.09929](https://arxiv.org/abs/2612.09929).
- **[2026-11-30]** Cryptographically locked evaluation artifacts and source lineage via FreeTSA RFC-3161 timestamps (`0x0AD3CCC7`, `0x0ADAB3D7`).

**Release Checklist:**
- [x] Core causal front-end (`causal_av_jepa/`), unit causality tests (`tests/`), and full multi-phase experiment scripts (`scripts/`)
- [x] Standalone `< 5 s` cryptographic lineage, theoretical identity & causality verifier (`verify_reproducibility.py`)
- [x] Locked JSON evaluation reports, RFC-3161 `.tsr` timestamp tokens (`results/unified_mctf_p1/`), and vector paper figure generators (`scripts/paper_figures/`)
- [ ] Pretrained flow checkpoints and single-video CLI inference demo

---

## Overview

Existing one-class audio-visual detectors rely on one-sided density or synchronization scores that **invert across the generative guidance spectrum**:

1. **Weak-CFG Variance Contraction:** Under weak classifier-free guidance (`CFG`), seed-level conditional dispersion contracts deep inside the authentic high-density core ($`\sigma_w^2 < 1`$, $`\Delta\mathcal{E}(w) < 0`$), inverting one-sided likelihoods below chance (`Proposition 3.1`).
2. **Joint Audio-Visual Over-Coupling:** Dual-stream transformers (`LTX-2`) couple visual and acoustic latents via shared cross-attention without natural room reverberation, causing alignment detectors to score synthetic clips as cleaner than real speech.
3. **Causal Streaming & Framing Shift:** Whole-clip face tracks prevent live $`t = 0`$ inference, repeated single-window tests inflate family-wise false alarms, and 1D face-scale pooling conflates studio portraits with handheld wild scenes.

**Multimodal Conditional Typicality Flows (`M-CTF`)** test prefix conditional typicality at every `0.80 s` causal step using **three frozen foundation encoders** (`DINOv2-B/14`, buffered `WavLM-Base+`, and sliding-window `CLAP`), trained exclusively on $`N_{\mathrm{fit}} = 22{,}480`$ authentic clips:

<p align="center">
  <img src="assets/fig1_overview.png" width="99%" alt="M-CTF Prefix Conditional Typicality Architecture">
</p>
<p align="center">
  <em><strong>Figure 2.</strong> Prefix conditional typicality testing with M-CTF. Strictly causal operators maintain running prefix state forward in time, feeding complementary temporal innovation and prefix-Schur flows calibrated via a motion-free 2D framing kernel and anytime excess order-statistic stopping (RTF = 0.46x).</em>
</p>

- **Temporal Innovation Flow ($`\mathcal{F}_{\mathrm{innov}}`$):** Autoregressive Cholesky rational-quadratic spline (`Cholesky-RQS`) flows over coarse ($`d_{\mathrm{coarse}} = 12`$) and fine ($`d_{\mathrm{fine}} = 36`$) authentic PCA subspaces condition on causal prefix state $`H_{<m}`$ to isolate transition drift, 3-step variance ratios $`\mathrm{VR}_3`$, and predictive likelihood gain under variance contraction (`Proposition 3.1`).
- **Cross-Modal Schur Residual Flow ($`\mathcal{F}_{\mathrm{cross}}`$):** Twenty prefix-Schur subspace flows and orthogonal Mahalanobis complements pair folded two-sided tails $`\psi(|u| - c_0)`$ (penalizing both decoupling and over-coupling) with dead-zone shells $`\phi_\kappa(u) = \psi(u) + \psi(-u - \kappa)`$ ($`\kappa = 1.5`$), suppressing quiet-speech pause variance by $`> 9\times`$ on $`[-\kappa, 0]`$.
- **Motion-Free 2D Framing Localization:** Adaptive $`k`$-NN Gaussian kernel calibration over $`c_{\mathrm{loc}} = (\log\mathrm{FAR},\, \lambda_{\mathrm{ctx}} u_{\mathrm{ctx}})`$ separates handheld wild scenes from studio portraits using static `DINOv2` layout tokens with `0.00%` camera-pan threshold drift (`Proposition 3.3`).
- **Anytime Streaming via Trajectory-Excess Stopping:** Calibrating trajectory excess $`E(X) = \max_{1 \le m \le M}(S_m(X_{1:m}) - \tau_{\mathrm{base}}(g_m))`$ via order statistic $`\hat{\delta}_M`$ guarantees finite-sample family-wise Type-I control from $`t = 0`$ (`Theorem 3.2`) at `367.16 ms` per `0.80 s` chunk (`RTF = 0.46x`), recovering one-sided likelihoods ($`\psi(u)`$ on all channels, with $`\phi_\kappa \to \psi`$ as $`\kappa \to \infty`$), static alignment ($`H_{<m} \equiv \varnothing`$), 1D scale-localized CP ($`\lambda_{\mathrm{ctx}} = 0`$), and unadjusted sequential rules ($`\tau_{\mathrm{base}} \equiv 0`$) as special cases.

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/cchao-jlu/M-CTF.git
cd M-CTF
pip install -r requirements.txt
```

### 2. Zero-Data Verification & Causality Audit (`< 5 seconds`)

Runs immediately after cloning with **no external video datasets or backbone downloads** required:

```bash
# Verify 22 SHA-256 digests, both FreeTSA RFC-3161 tokens, dead-zone cosh identity,
# Theorem 3.2 finite-sample anytime FWER, and six-suite locked FPR bounds
python3 verify_reproducibility.py

# Run end-to-end prefix-truncation & suffix-swap causality unit test (0.00 s lookahead)
python3 tests/test_prefix_consistency.py
```

<details>
<summary>Expected output of <code>python3 verify_reproducibility.py</code></summary>

```text
========================================================================
M-CTF Reproducibility, Cryptographic Lineage & Causality Verification
========================================================================
[PASS] Gate-2 Pre-Lock (0x0AD3CCC7): 13 tracked repository files match locked SHA-256 digests.
[PASS] Phase-3 Addendum (0x0ADAB3D7): 9 tracked repository files match locked SHA-256 digests.
[PASS] Cryptographic chain intact (22 total digest checks passed).
[PASS] RFC-3161 token unified_mctf_v2_gate2_prelock_manifest.tsr: Serial number: 0x0AD3CCC7
[PASS] RFC-3161 token unified_mctf_v2_phase3_preblind_addendum.tsr: Serial number: 0x0ADAB3D7
[PASS] Dead-zone shell phi_kappa(u): cosh identity max_err=8.88e-16, damping=129.64x (>9x).
[PASS] Theorem 3.2: Monte-Carlo anytime FWER=4.38% (nominal alpha=5.00%).
[PASS] Proposition 3.3 & Six-Suite FPR Audit: pan_shift=0.0%, max_6suite_FPR=3.33% (<=5.00%).
========================================================================
ALL M-CTF VERIFICATION CHECKS PASSED.
```

</details>

### 3. Regenerate Paper Figures (Figs. 1–6)

All six publication figures can be regenerated directly from the locked JSON reports in `results/unified_mctf_p1/`:

```bash
python3 -u scripts/paper_figures/build_fig1_motivation.py   # Figure 1 (3D density landscape)
python3 -u scripts/paper_figures/build_fig1_overview.py     # Figure 2 (M-CTF architecture)
python3 -u scripts/paper_figures/generate_figures.py        # Figures 3-6 (data & diagnostics)
```

---

## Main Results

### Cross-Benchmark Detection & False-Alarm Control

All flow weights, authentic PCA subspaces, 2D reference pools, and sequential cutoffs are frozen once on authentic splits prior to single-pass held-out evaluation (`FreeTSA` RFC-3161 serials `0x0AD3CCC7` and `0x0ADAB3D7`). Across seven public and held-out multimodal benchmarks (`5,196` clips; `THB`: TalkingHeadBench `THB-600`) at nominal level $`\alpha = 5\%`$:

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

Over the four generative held-out benchmarks (`LTX-2-120`, `THB-600`, `NativeAV-300`, `OpenT2AV-600`), `M-CTF` reaches **75.86%** mean AUROC and more than doubles deployed $`\alpha = 5\%`$ recall (`22.25%` vs. `9.08%` for `D3 (DINOv2-L)`) among detectors maintaining held-out `FPR <= 5%`, transferring zero-shot to `Hallo` (`92.89%`), `LivePortrait` (`91.88%`), `AniPortrait` (`91.36%`), Google `Veo 3` (`85.90%`), `Wan 2.6` (`85.57%`), and `Sora 2` (`77.84%`).

### Guidance-Spectrum Mechanism

Multi-seed controlled sweeps across portrait diffusion (`Ditto`, $`8 \text{ speakers} \times 6 \text{ scales} \times 4 \text{ seeds}`$) and 5B-DiT open-scene `Wan 2.2` ($`6 \text{ scene clusters} \times 5 \text{ scales} \times 4 \text{ seeds}`$) directly verify the variance-drift decomposition (`Proposition 3.1`):

<p align="center">
  <img src="assets/fig2_cfg_mechanism.png" width="99%" alt="Multi-Seed Guidance-Spectrum Verification">
</p>
<p align="center">
  <em><strong>Figure 3.</strong> Multi-seed verification of Proposition 3.1. Under weak guidance, residual energy contracts below authentic unity, inverting one-sided NLL near 0% AUROC while temporal innovation (F_innov) and M-CTF restore sensitivity across guidance scales on both Ditto and 5B-DiT Wan 2.2 (1-Sided NLL recovers only under w=12.0 over-saturation at 100% worst-source FPR).</em>
</p>

<details>
<summary><strong>Full multi-seed guidance sweep table (Ditto &amp; 5B-DiT Wan 2.2)</strong></summary>

<br>

| Model | Guidance $`w`$ | Energy Gap $`\Delta\mathcal{E}(w)`$ | `1-Sided` AUC | `Schur` ($`\mathcal{F}_{\mathrm{cross}}`$) AUC | `Innov.` ($`\mathcal{F}_{\mathrm{innov}}`$) AUC | **`M-CTF` AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ditto` | `0.5` | `-0.126` | 5.08 | 60.16 | 94.92 | **96.88** |
| `Ditto` | `1.0` | `-0.114` | 8.98 | 58.20 | 89.45 | **93.36** |
| `Ditto` | `2.0` | `-0.086` | 10.94 | 49.22 | **83.98** | 82.03 |
| `Ditto` | `4.0` | `-0.069` | 11.72 | 47.66 | **79.30** | 75.39 |
| `Ditto` | `7.0` | `-0.030` | 18.75 | 48.44 | **85.94** | 78.52 |
| `Ditto` | `12.0` | `-0.004` | 37.11 | 57.81 | **92.19** | 87.50 |
| `Wan 2.2` (5B DiT) | `1.0` | `+0.007` | 58.33 | 51.39 | **86.81** | 77.08 |
| `Wan 2.2` (5B DiT) | `2.0` | `-0.040` | 54.86 | 51.39 | **88.89** | 79.17 |
| `Wan 2.2` (5B DiT) | `4.0` | `-0.010` | 58.33 | 47.22 | **90.97** | 84.72 |
| `Wan 2.2` (5B DiT) | `7.5` | `+0.014` | 62.50 | 40.28 | **86.81** | 76.39 |
| `Wan 2.2` (5B DiT) | `12.0` | `+0.068` | 87.50 | 44.44 | **92.36** | 74.31 |

</details>

### Anytime Streaming & Operational Scope

<p align="center">
  <img src="assets/fig3_streaming_and_scaling.png" width="99%" alt="Anytime t=0 Streaming and Authentic Data Scaling">
</p>
<p align="center">
  <em><strong>Figure 4.</strong> Anytime t=0 streaming and authentic data scaling. Excess order-statistic stopping keeps family-wise anytime FPR within 5.00% across all sources at a 1.60 s median alarm delay (367.16 ms per 0.80 s chunk, RTF = 0.46x), while scaling authentic data from 5k to 22.5k clips consistently improves AUROC.</em>
</p>

- **Real-Time Sequential Control (`Theorem 3.2`):** Trajectory-excess order-statistic stopping maintains `Anytime FPR <= 5.00%` across all five authentic stream sources (`3.75%` worst dev source; `5.00%` on post-freeze `LTX-2-120`) while detecting `EchoMimic` (`92.09%` running-max AUROC, `45.00%` within-4s TPR) and weak-guidance `Ditto` (`20.83%` TPR) at a `1.60 s` median delay.
- **Operational Scope (`<= 3.33%` Held-Out FPR):** Across all six held-out benchmarks (`1,160` authentic clips), `M-CTF` maintains per-benchmark `FPR <= 3.33%` (`1.64%` pooled FPR) and abstains cleanly without false-alarm inflation on late-annealed `Hallo3-100` ($`w(t) \to 1`$) and localized spatial face swaps (`DFDC-600`).

<details>
<summary><strong>Operational Scope &amp; Six-Suite Type-I Audit (Figure 5)</strong></summary>

<br>
<p align="center">
  <img src="assets/fig4_boundary_audit.png" width="56%" alt="Operational Scope and Held-Out Authentic FPR Analysis">
</p>
<p align="center">
  <em><strong>Figure 5.</strong> Operational scope on constant-guidance Hallo/Hallo2 vs. late-annealed Hallo3 and spatial face-swap DFDC-600 (top), and held-out authentic FPR across all six blind suites (bottom).</em>
</p>

</details>

<details>
<summary><strong>Appendix Diagnostics: Coarse/Fine Subspaces, 2D Framing Groups &amp; Beta Concentration (Figure 6)</strong></summary>

<br>
<p align="center">
  <img src="assets/fig5_appendix_diagnostics.png" width="99%" alt="Subspace, Framing-Group, and Sequential Calibration Diagnostics">
</p>
<p align="center">
  <em><strong>Figure 6.</strong> (a) Fine-band (36D) variance contraction vs. coarse-band (12D) head-pose energy on Ditto; (b) 2D static framing localization keeps conditional FPR &lt;= 3.50% across all five framing groups (vs. 11.82%-16.75% under 1D pooling); (c) empirical anytime FPR matches the exact Beta(29, 568) and Beta(4, 77) calibration-conditional laws.</em>
</p>

</details>

<details>
<summary><strong>Sub-Component Ablations &amp; Calibration Hyperparameter Sensitivity (Appendix Table 10)</strong></summary>

<br>

Reusing the frozen flows and recalibrating strictly on authentic splits (`results/unified_mctf_p1/e3_e4_sensitivity_and_ablations_report.json`):
- **Geometric gate ($`g_{\mathrm{face}}`$):** Removing the face branch ($`g \equiv 0`$) gives the highest 4-suite held-out AUROC (`79.90%`) but collapses portrait sensitivity (`Ditto` `54.91%`, `THB-600` recall `0.00%`); unguarded mixing ($`g \equiv 0.5`$ or raw face presence) violates Type-I control (`13.00%` / `8.50%` max source FPR), while hard thresholding raises wild-scene face FPR to `5.91%`.
- **Subgroup aggregation & dead-zone tail:** Arithmetic mean dilutes single-subgroup drift (`Wan 2.2` `62.08%`), hard max amplifies noisy channels (`Ditto` `79.51%`), and outer $`\psi`$ clipping is empirically neutral relative to linear fusion. One-sided kinematic tails ($`\kappa \to \infty`$) drop `Ditto`/`Wan 2.2` by `5.26`/`4.02 pp`, whereas removing the dead zone ($`\kappa = 0`$) lowers held-out AUROC by `1.00 pp`.
- **Wide-plateau calibration stability:** Across $`\kappa \in [0.5, 2]`$, $`k \in [10, 60]`$, bandwidth floor $`h_{\min} \in [0.15, 0.5]`$, $`\lambda_{\mathrm{ctx}} \in [0.25, 2]`$, and scene-PCA dimension $`d_{\mathrm{ctx}} \in [16, 128]`$, development AUROC varies by at most `0.58 pp` per hyperparameter while all source, framing-group, and held-out FPRs stay within `5%`.

</details>

---

## Dataset Preparation & Full Pipeline

> [!IMPORTANT]
> To preserve exact SHA-256 parity with our RFC-3161 pre-lock manifests (`verify_reproducibility.py`), the archival experiment scripts in `scripts/phase*.py` are retained verbatim with their original cluster workspace root (`ROOT = Path("/root/autodl-tmp/causal_av_jepa")`). When re-running full feature extraction and training on your own machine, point `ROOT` (or symlink your dataset workspace) to your local copy containing the public corpora below.

- **Authentic Training Pool ($`N_{\mathrm{fit}} = 22{,}480`$):** `VGGSound`, `HarmonySet`, `TalkVid`, `CelebV-HQ`, and authentic `LAV-DF` (`0` synthetic clips).
- **Evaluation Benchmarks:** Tier-1 public suites (`FakeAVCeleb`, `MAVOS-DD`, `MVAD`) and Tier-2 held-out benchmarks (`LTX-2-120`, `Hallo3-100`, `THB-600`, `NativeAV-300`, `OpenT2AV-600`, `DFDC-600`).
- **Frozen Backbones:** `facebook/dinov2-base`, `microsoft/wavlm-base-plus`, `laion/larger_clap_general`, and `YuNet` (`face_detection_yunet_2023mar.onnx`).

```bash
# 1. Extract strictly causal 3-backbone features on unlabeled authentic clips
python3 -u scripts/phase1c_extract_causal_real.py

# 2. Fit Temporal Innovation Flow (F_innov), Cross-Modal Schur Flow (F_cross) & 2D calibration
python3 -u scripts/phase1c_train_and_verify_gate1.py
python3 -u scripts/phase1_5b_schur_kinematics_and_tailcal.py
python3 -u scripts/phase1_5_final_lock_and_verify.py

# 3. Run CFG sweeps, anytime t=0 streaming, held-out eval & calibration sensitivity sweeps
python3 -u scripts/phase2_t21_cfg_multiseed_eval.py
python3 -u scripts/phase2_t22_prefix_max_streaming.py
python3 -u scripts/phase3_stepC2_singlepass_blind_eval.py
python3 -u scripts/phase3_stepD_sensitivity_and_ablations.py
```

<details>
<summary><strong>Repository Structure</strong></summary>

```text
├── assets/                                         # High-resolution paper figures (Figs. 1-6)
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
│   ├── phase1_5_final_lock_and_verify.py           # Motion-free 2D framing-kernel conformal calibration
│   ├── phase2_t21_cfg_multiseed_eval.py            # Proposition 3.1 variance-drift decomposition & CFG sweeps
│   ├── phase2_t22_prefix_max_streaming.py          # Theorem 3.2 t=0 anytime excess order-statistic streaming
│   ├── phase2_t23_calibration_and_highrecall_pan.py # Proposition 3.3 2D calibration & camera-motion robustness
│   ├── phase2_t24_gate2_prelock.py                 # RFC-3161 cryptographic pre-lock (Serial 0x0AD3CCC7)
│   ├── phase2_stepA_postlock_diagnostics_and_5k.py # Exact 12+36 split, cluster bootstrap & 5k scaling control
│   ├── phase3_stepB_preblind_addendum_lock.py      # Pre-evaluation addendum RFC-3161 lock (Serial 0x0ADAB3D7)
│   ├── phase3_stepC1_generate_hallo3_and_ltx2_blinds.py # Post-freeze LTX-2-120 & Hallo3-100 synthesis
│   ├── phase3_stepC2_singlepass_blind_eval.py      # Single-pass evaluation across all six held-out benchmarks
│   ├── phase3_stepD_sensitivity_and_ablations.py   # Sub-component ablations & 5-hyperparameter calibration sweeps
│   └── paper_figures/                              # Self-contained vector figure reproduction scripts (Figs. 1-6)
├── tests/
│   └── test_prefix_consistency.py                  # End-to-end prefix-truncation & suffix-swap causality test
├── results/unified_mctf_p1/                        # Locked JSON evaluation reports & FreeTSA RFC-3161 (.tsr) tokens
└── verify_reproducibility.py                       # Fast standalone SHA-256, RFC-3161, theory & causality verifier
```

</details>

---

## Citation

If you find **M-CTF** useful in your research, please consider citing our [arXiv preprint](https://arxiv.org/abs/2612.09929):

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

## Acknowledgements

We thank the authors of the frozen foundation models (`DINOv2`, `WavLM`, `LAION-CLAP`, `YuNet`) and the public audio-visual benchmarks (`VGGSound`, `TalkVid`, `CelebV-HQ`, `LAV-DF`, `FakeAVCeleb`, `MAVOS-DD`, `MVAD`, `TalkingHeadBench`, `DFDC`) that made this open-world evaluation possible.

## License

Released under the [MIT License](LICENSE).

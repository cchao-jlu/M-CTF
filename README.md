<div align="center">

# Beyond One-Sided Likelihoods: Multimodal Conditional Typicality Flows<br>for Causal One-Class Audio-Visual Forensics

**Chao Chen**, **Yiqi Tong**, **Fuzhen Zhuang**  
*Beihang University, Beijing, China*  
`cchao@buaa.edu.cn` · `zhuangfuzhen@buaa.edu.cn`

[![arXiv](https://img.shields.io/badge/arXiv-2612.09929-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.09929)
[![PDF](https://img.shields.io/badge/Paper-PDF-D97706?logo=adobeacrobatreader&logoColor=white)](https://arxiv.org/pdf/2612.09929)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Fit & Calibration](https://img.shields.io/badge/Fit%20%26%20Calibration-100%25%20Authentic-0D9488)](#overview)
[![Streaming Throughput](https://img.shields.io/badge/Streaming-2.05x--10.25x%20Real--Time-1D4ED8)](#finite-horizon-causal-streaming)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

[**Paper (arXiv)**](https://arxiv.org/abs/2612.09929) · [**Highlights**](#highlights) · [**Overview**](#overview) · [**Quick Start**](#quick-start) · [**Main Results**](#main-results) · [**Pipeline & Structure**](#pipeline--repository-structure) · [**Citation**](#citation)

</div>

---

> [!NOTE]
> **TL;DR:** **M-CTF** is a **causal one-class audio-visual forgery detector** fitted and calibrated exclusively on authentic video splits. When weak classifier-free guidance contracts seed variance or joint audio-video generation exaggerates coarse synchrony, standard one-sided likelihoods and synchrony detectors invert below chance. **M-CTF** couples **three causal autoregressive innovation flows**—scored via **trajectory-permutation-centered signed short-lag statistics**—with **closed-form ridge-whitened cross-modal Schur residuals** (eliminating neural Schur splines and cutting trainable parameters by **42%**), **2D framing localization**, and **parent-disjoint outer split-conformal calibration**. Across four generative benchmarks under a shared outer calibration pool, M-CTF reaches **76.36% mean AUROC** and **38.92% recall at 5% FPR** (**>2.5x** the strongest one-class baseline) while holding worst-suite false alarms across six suites to **2.00%**, transfers out of sample to timestamp-locked unseen **FantasyTalking (14B)** and **JavisDiT**, and screens causal streams at **2.05x** real-time speed (**10.25x** at batch 16).

<p align="center">
  <img src="assets/fig1_motivation.png" width="58%" alt="High likelihood can mask atypical lip motion">
</p>
<p align="center">
  <em><strong>Figure 1.</strong> High likelihood can mask atypical lip motion. <strong>(a)</strong> Typical authentic trajectories concentrate in a shell away from the density peak. <strong>(b)</strong> Under weak guidance (<code>Ditto</code>, <code>w = 0.5</code>), synthetic lip motion exhibits lower flow NLL and lower single-step innovation energy than genuine speech while failing to close naturally at bilabial stops.</em>
</p>

---

## Highlights

- **[2026-12-30] De-Engineered M-CTF (`Pure-30`) & Timestamp-Locked Unseen Evaluation:**
  - Replaced all 20 neural spline Schur heads with **closed-form ridge-whitened cross-modal Schur residuals** (`42%` fewer trainable parameters, `+10.67` points in four-suite `4-E@5` and `+7.08` AUROC points on `540`-source low-guidance `StableAvatar` under identical outer calibration).
  - Derived **trajectory-conditional permutation-centered signed lag statistics** $`D_1, D_2`$ (`Eq. 3`), lifting fixed lip-flow AUROC on low-guidance `StableAvatar` from `48.03%` (two-sided energy) and `49.44%` (two-sided `Ljung-Box`) to **`67.97%`** in $`O(dT)`$ closed form without Monte Carlo shuffling.
  - Added **RFC-3161 timestamp-locked single-pass evaluation** (`0x0B2629D1`, `0x0B335A8D`) on unseen **FantasyTalking (14B)** ($`w = 3, 5`$) and **JavisDiT** (`240p` joint `T2AV` + `AVE`), plus out-of-sample `20`-seed synchronous mouth-innovation permutation tests (`+23.69` AUROC drop under token shuffle vs. `+0.24` under `7`-step block shuffle on the standalone lip flow; `+9.85` vs. `+0.43` in full `M-CTF`).
- **[2026-12-06]** Preprint available on arXiv: [arXiv:2612.09929](https://arxiv.org/abs/2612.09929).

---

## Overview

Modern conditional generators challenge one-class forensics through two distinct mechanisms:

1. **Variance Contraction & Radial Inversion (`Proposition 3.1`):** Under weak guidance, per-coordinate seed variance $`\sigma_w^2`$ contracts faster than squared mean drift $`B_w`$ grows ($`\Delta\mathcal{E}(w) = \sigma_w^2 + B_w - 1 < 0`$), driving both radial innovation energy (`9.38%` AUROC on `Ditto` at $`w = 0.5`$) and flow NLL (`7.03%`) well below chance.
2. **Signed Short-Range Temporal Order (`Proposition 3.2` & `Eq. 3`):** When contraction and drift cancel in single-step energy ($`\Delta\mathcal{E}(w) \approx 0`$), two-sided radial scores and quadratic portmanteau tests (`Ljung-Box`) drop near chance because squaring lag correlations discards directional sign. Centering lag-$`k`$ inner products against each trajectory's exact uniform-permutation expectation $`c_\pi`$ isolates directional error persistence in closed form.
3. **Closed-Form Cross-Modal Predictability & Disjoint Conformal Control (`Proposition 4.1` & `Theorem 4.2`):** Clips with plausible lip timing can still violate cross-modal predictability across facial, scene, and acoustic representations. Scoring ridge-whitened Schur residuals in closed form and calibrating 2D-localized gated Cauchy scores on a parent-disjoint outer reference pool $`\mathcal{D}_{\mathrm{out}}`$ guarantees exact finite-sample marginal validity offline and over finite streaming horizons.

<p align="center">
  <img src="assets/fig1_overview.png" width="99%" alt="M-CTF Causal Scoring and Scene-Localized Calibration">
</p>
<p align="center">
  <em><strong>Figure 2.</strong> <strong>M-CTF</strong> causal scoring and scene-localized calibration at checkpoint <code>m</code>. Frozen encoders extract causal visual, mouth, and audio features with face gate <code>g_m</code> and static 2D framing <code>c_m</code>. Three autoregressive innovation flows track short-range temporal dynamics (<code>u_t</code>, yielding signed lags <code>D_{1,2}</code> and 1-/3-step energies), while closed-form ridge regression extracts cross-modal Schur residuals <code>r_m</code> without neural Schur splines. Parameter-free tail penalties pool into source-weighted open rank <code>p_O</code> and 2D-localized face ranks <code>(p_F, p_T)</code>, combined via gated positive-part Cauchy fusion into <code>S_m</code>.</em>
</p>

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/cchao-jlu/M-CTF.git
cd M-CTF
pip install -r requirements.txt
```

### 2. Standalone Cryptographic, Mathematical & Prefix-Causality Verification

Runs in `< 5 s` on CPU without external video datasets, backbone downloads, or trained checkpoints. Verifies archival and `v5` RFC-3161 pre-lock tokens (`0x0AD3CCC7`, `0x0ADAB3D7`, `0x0B2629D1`, `0x0B335A8D`), blind-scorer SHA-256 parity, exact $`T!`$ permutation identity of `Eq. (3)`, closed-form Schur / 2D localization / gated Cauchy / `Theorem 4.2` streaming FWER, locked evaluation invariants, and `0.00 s` lookahead prefix causality:

```bash
python3 verify_reproducibility.py
```

### 3. Regenerate Vector Paper Figures

All publication vector figures (`results/figures/*.pdf`) and `300 DPI` previews (`assets/*.png`) can be regenerated directly from the repository-local assets and locked JSON reports:

```bash
python3 -u scripts/paper_figures/build_fig1_motivation.py   # Figure 1 (density shell & lip trace)
python3 -u scripts/paper_figures/build_fig1_overview.py     # Figure 2 (minimalist M-CTF architecture)
python3 -u scripts/paper_figures/generate_figures.py        # Figure 3 & Appendix Figures 4-5
```

---

## Main Results

### 1. Shared-Pool Cross-Benchmark Evaluation ($\mathcal{D}_{\mathrm{out}}$, $n = 596$, $\alpha = 0.05$)

Every model is fitted or calibrated exclusively on five-way parent-video-disjoint authentic splits ($\mathcal{D}_{\mathrm{fit}} = 22{,}480$, $\mathcal{D}_{\mathrm{val}} = 1{,}461$, $\mathcal{D}_{\mathrm{std}} = 1{,}472$, $\mathcal{D}_{\mathrm{in}} = 798$, $\mathcal{D}_{\mathrm{out}} = 596$; `ReStraV-OC21D` fitted on all `22,480` $\mathcal{D}_{\mathrm{fit}}$ clips):

| Method (Shared $\mathcal{D}_{\mathrm{out}}$ Calibration) | `THB` | `LTX-2` | `NativeAV` | `OpenT2AV` | **Avg.-4 AUC** ($\uparrow$) | **4-E@5** ($\uparrow$) | **4-TPR** ($\uparrow$) | **Max-6 FPR** ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeMamba*` (Def. `0.5`) | 67.64 | 63.39 | 79.16 | 75.89 | 71.52 | 18.42 | 82.42 | 97.00% |
| `DeMamba*` (Cal. $\mathcal{D}_{\mathrm{out}}$) | 67.64 | 63.39 | 79.16 | 75.89 | 71.52 | 18.42 | 22.50 | 25.67% |
| `Open-AVFF*` (Cal. $\mathcal{D}_{\mathrm{out}}$) | 48.62 | 55.36 | 55.38 | 42.13 | 50.37 | 4.92 | 5.42 | 14.33% |
| `AVAD` (1-Sided Strict) | 42.85 | 33.14 | 23.40 | 31.09 | 32.62 | 2.00 | 6.33 | 24.00% |
| `AVAD` (2-Sided Folded) | 42.76 | 34.61 | 30.38 | 26.20 | 33.49 | 2.00 | 6.33 | 24.00% |
| `D3` (`CLIP-B/16`) | 46.60 | 67.19 | 61.36 | 54.34 | 57.37 | 11.58 | 9.75 | 9.33% |
| `D3` (`DINOv2-L`) | 57.24 | 62.00 | 61.84 | 55.32 | 59.10 | 13.00 | 5.75 | 12.00% |
| `ReStraV-OC21D` | 62.87 | 42.92 | 48.86 | 56.35 | 52.75 | 9.00 | 1.58 | 3.00% |
| `ReStraV-TFCurv` | 76.94 | 61.06 | 66.38 | 54.34 | 64.68 | 15.33 | 5.58 | 23.67% |
| **`M-CTF` (Ours)** | **87.15** | **67.86** | **78.55** | **71.87** | **76.36** | **38.92** | **19.08** | **2.00%** |

### 2. Variance Contraction & Signed Lag Persistence

<p align="center">
  <img src="assets/fig2_cfg_mechanism.png" width="99%" alt="Variance contraction and multi-step temporal identifiability">
</p>
<p align="center">
  <em><strong>Figure 3.</strong> <strong>(a)</strong> On <code>Ditto</code> (<code>d = 48</code> lip flow), seed-variance contraction exceeds mean drift through <code>w = 7</code> (<code>ΔE(w) &lt; 0</code>) and reverses at <code>w = 12</code>. <strong>(b)</strong> One-sided energy and NLL invert under weak guidance; two-sided 1-step energy recovers contraction yet drops to chance at <code>w = 12</code>, whereas multi-step temporal scoring holds across scales. <strong>(c)</strong> On <code>Wan 2.2</code> (<code>ΔE ≈ 0</code> for <code>w &lt;= 7.5</code>), two-sided 1-step energy stays below chance while multi-step temporal scoring exceeds <code>86%</code> AUROC.</em>
</p>

On `540`-source low-guidance `StableAvatar` ($`w = 2`$, `1,080` synthetic clips) with the fixed `d = 48` lip innovation flow:
- Two-sided folded NLL (`46.06%`), two-sided 1-step energy (`48.03%`), and two-sided `Ljung-Box(2)` (`49.44%`) remain near chance.
- Retaining signed short-lag inner products and centering against each trajectory's exact permutation mean (`Eq. 3`) lifts fixed-head AUROC to **`67.97%`** (`+0.65` points over uncentered signed lags), while removing 2D scene context ($`\lambda_{\mathrm{ctx}} = 0`$) inflates wild-scene face false alarms nearly ninefold (`0.99%` to `8.87%`, `Proposition 4.1`).

### 3. Timestamp-Locked Single-Pass Evaluation on Unseen Generators

All weights, reference pools, thresholds ($\hat{\tau}_{0.05} = 4.44662$), source quotas, and scoring scripts were locked via FreeTSA RFC-3161 timestamps (`protocol_L0.tsr` `0x0B2629D1`, `lock_L1.tsr` `0x0B335A8D`) prior to generating and scoring `1,596` clips in a single kernel-isolated pass (`results/mctf_v5/step5d_unblind_report.json`, full bootstrap CIs in `results/mctf_v5/replay_report.md`):

| Method (Shared $\mathcal{D}_{\mathrm{out}}$) | `FantasyTalking` ($w{=}3$) AUC / E@5 | `FantasyTalking` ($w{=}5$) AUC / E@5 | `JavisDiT` (`240p T2AV`) AUC / E@5 |
| :--- | :---: | :---: | :---: |
| `DeMamba*` (Cal.) | 59.29 / 9.00 | 60.37 / 10.00 | 87.56 / 43.00 |
| `Open-AVFF*` (Cal.) | 51.67 / 6.50 | 53.24 / 6.50 | 57.44 / 13.00 |
| `AVAD` (1-Sided) | 43.63 / 1.00 | 42.24 / 0.00 | 53.09 / 8.50 |
| `AVH-Align` (1-Sided, `259` ROI $\mathcal{D}_{\mathrm{out}}$) | 64.78 / 9.00 | 66.89 / 10.00 | *mouth-ROI only* |
| `D3` (`CLIP-B/16`) | 65.56 / 14.00 | **70.92** / **21.00** | 50.90 / 0.50 |
| `D3` (`DINOv2-L`) | 62.96 / **16.00** | 63.45 / 17.00 | 40.39 / 0.00 |
| `ReStraV-OC21D` | 56.45 / 4.50 | 53.95 / 3.50 | 47.22 / 0.00 |
| `ReStraV-TFCurv` | 27.21 / 2.00 | 39.64 / 5.00 | **73.80** / 7.50 |
| `Spatial Specialist` (Ours) | 59.76 / 10.50 | 60.91 / 9.00 | 63.09 / 7.00 |
| `Temporal Specialist` (Ours) | **69.33** / 9.50 | 68.84 / 7.50 | 59.98 / 7.00 |
| **`M-CTF` (Ours)** | 66.34 / **14.00** | 66.23 / **9.50** | 62.78 / **9.00** |

- **Matched-FPR Branch Complementarity:** At `5%` panel FPR (`10` false alarms) on `FantasyTalking` ($`w = 3`$), `M-CTF` retains `17/19` detections of the temporal specialist and adds `11` new hits (`28` vs. `19` detections).
- **Out-of-Sample Temporal Permutation:** Synchronous `20`-seed token shuffling of mouth innovations drops AUROC by **`+23.69` points** (`[+19.50, +27.79]`) on the standalone lip flow, **`+18.38`** (`[+15.03, +21.81]`) on the temporal specialist, and **`+9.85`** (`[+7.23, +12.50]`) in full `M-CTF`, whereas `7`-step block shuffling preserves all three (`+0.24`, `+0.78`, `+0.43`).

### 4. Finite-Horizon Causal Streaming

<p align="center">
  <img src="assets/fig3_streaming_and_scaling.png" width="94%" alt="Finite-horizon causal streaming with Excess Order">
</p>
<p align="center">
  <em><strong>Figure 4.</strong> Finite-horizon causal streaming within <code>4.0 s</code> (<code>M = 5</code> checkpoints at <code>0.8 s</code>, <code>α = 0.05</code>). Calibrating trajectory maximum excess via <strong>Excess Order</strong> (<code>Theorem 4.2</code>) bounds family-wise false alarms to <code>3.80%</code> on <code>500</code> independent authentic streams (<code>S3-500</code>) while preserving early portrait and dubbing recall lost by uncentered <strong>Global Order</strong>.</em>
</p>

- **Zero Future Leakage & Throughput:** End-to-end raw media (`RGB + PCM`) suffix overwriting produces exact `0.00` prefix score drift across causal checkpoints, running at **`2.05x` real time** (`1.95 s` per `4.0 s` stream) for single streams and **`10.25x` real time** (`0.39 s`/clip) at batch `16` on one NVIDIA RTX PRO 6000 GPU.

<details>
<summary><strong>Supplementary Diagnostics: Coarse/Fine Subspaces, 2D Framing Validity &amp; Split-CP Concentration</strong></summary>

<br>
<p align="center">
  <img src="assets/fig5_appendix_diagnostics.png" width="99%" alt="Subspace, Framing-Stratum, and Split-Conformal Diagnostics">
</p>
<p align="center">
  <em><strong>Figure 5.</strong> <strong>(a)</strong> Coarse (<code>12D</code>) vs. fine (<code>36D</code>) subspace energy and variance contraction on the lip innovation flow; <strong>(b)</strong> 2D framing localization keeps conditional FPR within <code>5%</code> across all five framing strata (cutting wild-scene face FPR from <code>8.87%</code> under 1D scale matching to <code>0.99%</code>); <strong>(c)</strong> exact <code>Beta(29, 568)</code> and <code>Beta(25, 475)</code> split-conformal false-alarm concentration.</em>
</p>

</details>

---

## Pipeline & Repository Structure

- **Five-Way Disjoint Authentic Reference Splits ($0$ synthetic clips):** `VGGSound`, `HarmonySet`, `TalkVid`, `CelebV-HQ`, authentic `LAV-DF`, and `Greatest Hits` ($\mathcal{D}_{\mathrm{fit}} = 22{,}480$, $\mathcal{D}_{\mathrm{val}} = 1{,}461$, $\mathcal{D}_{\mathrm{std}} = 1{,}472$, $\mathcal{D}_{\mathrm{in}} = 798$, $\mathcal{D}_{\mathrm{out}} = 596$; `10/10` pairwise parent-ID overlaps `= 0`).
- **Frozen Backbones:** `facebook/dinov2-base`, `microsoft/wavlm-base-plus`, `laion/larger_clap_general`, and `YuNet` (`face_detection_yunet_2023mar.onnx`).

```text
├── assets/                                         # 300-DPI PNG previews of paper figures
├── causal_av_jepa/                                 # Causal front-end, autoregressive flows & v5 primitives
│   ├── m_ctf_v5.py                                 # Eq. (3) signed lags, Eq. (5) closed-form Schur & 2D Cauchy CP
│   ├── unified_mctf_causal.py                      # 0.00 s lookahead 3-stream extractor & Cholesky-RQS flow
│   ├── ego_stabilizer.py                           # Causal Lucas-Kanade RANSAC interior frame stabilization
│   └── rq_spline_ctf.py                            # Monotone rational-quadratic spline primitives
├── scripts/
│   ├── v5/run_blind_scorer_v5.py                   # Locked single-pass M-CTF (Pure-30) & baseline blind scorer
│   ├── paper_figures/                              # Self-contained vector PDF & PNG figure builders
│   └── phase*.py                                   # Archival extraction, flow fitting & RFC-3161 pre-lock scripts
├── results/
│   ├── mctf_v5/                                    # Locked v5 JSON reports, replay_report.md & RFC-3161 (.tsr) tokens
│   ├── unified_mctf_p1/                            # Archival Phase 1-3 reports & RFC-3161 (.tsr) tokens
│   └── figures/                                    # Publication vector PDFs
├── tests/
│   └── test_prefix_consistency.py                  # Prefix-truncation & suffix-swap causality unit test
└── verify_reproducibility.py                       # Standalone SHA-256, RFC-3161, mathematical & causality verifier
```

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

## Acknowledgements

We thank the authors of the frozen foundation models (`DINOv2`, `WavLM`, `LAION-CLAP`, `YuNet`), generative pipelines (`FantasyTalking`, `JavisDiT`, `StableAvatar`, `Ditto`, `Wan 2.2`, `LTX-2`, `Hallo3`), and public audio-visual benchmarks (`VGGSound`, `TalkVid`, `CelebV-HQ`, `LAV-DF`, `TalkingHeadBench`, `MAVOS-DD`, `MVAD`, `DFDC`, `AVE`, `VoxCeleb2`, `OpenHumanVid`, `First Impressions V2`).

## License

Released under the [MIT License](LICENSE).

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate publication-grade vector PDF figures for M-CTF at EXACT 1:1 ICML physical widths.

- Double-column (`figure*`): width = 6.75 inches (exact ICML \\textwidth -> 1.00x scale, zero shrinkage)
- Single-column (`figure`):  width = 3.25 inches (exact ICML \\columnwidth -> 1.00x scale, zero shrinkage)
- Native font sizes: 7.0-8.4 pt (matching ICML 9pt captions and 8pt-9pt tables)
- Pure TrueType (pdf.fonttype = 42) -> 0 Type-3 fonts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRATCH = REPO_ROOT / "results" / "unified_mctf_p1"
FIG_DIR = REPO_ROOT / "results" / "figures"
PREV_DIR = REPO_ROOT / "assets"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.3,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.65,
    "grid.linewidth": 0.45,
    "lines.linewidth": 1.35,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
})

C_OURS = "#1D4ED8"      # Royal Blue (M-CTF)
C_H1 = "#0D9488"        # Teal (Head 1 Causal Flow)
C_H2 = "#D97706"        # Amber (Head 2 Cross-Modal Schur)
C_NLL = "#DC2626"       # Crimson (1-Sided NLL / Naive Repeated)
C_BASE1 = "#64748B"     # Slate (ReStraV)
C_BASE2 = "#7C3AED"     # Violet (Supervised DeMamba)
C_BASE3 = "#EA580C"     # Orange-Red (AVAD)


def save_both(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, dpi=260, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


g1 = json.loads((SCRATCH / "phase1_5_final_gate1_report.json").read_text())
sa = json.loads((SCRATCH / "phase2_stepA_postlock_diagnostics_report.json").read_text())
t22 = json.loads((SCRATCH / "phase2_t22_streaming_report.json").read_text())
p3 = json.loads((SCRATCH / "phase3_singlepass_blind_evaluation_report.json").read_text())


# =============================================================================
# FIGURE 2: Guidance-Spectrum Mechanism (Exact 6.75 in ICML \textwidth)
# =============================================================================
def make_fig2_cfg_mechanism() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.92))
    plt.subplots_adjust(wspace=0.31)

    s1 = sa["stepA1_t21_exact_48_12_36_and_cluster_ci"]
    dit = s1["Ditto"]["per_cfg"]
    wan = s1["Wan22_MF"]["per_cfg"]

    cfgs_d = ["0.5", "1.0", "2.0", "4.0", "7.0", "12"]
    cfgs_d_keys = ["0.5", "1.0", "2.0", "4.0", "7.0", "12.0"]
    xd = np.arange(len(cfgs_d))

    # --- Panel (a): Ditto d=48 Variance-Drift Decomposition ---
    ax = axes[0]
    e_real = np.array([dit[c]["decomp_all_48"]["E_real_per_dim"] for c in cfgs_d_keys])
    sig2 = np.array([dit[c]["decomp_all_48"]["sigma_cond_sq"] for c in cfgs_d_keys])
    mu2 = np.array([dit[c]["decomp_all_48"]["mu_drift_sq_per_dim"] for c in cfgs_d_keys])
    e_tot = np.array([dit[c]["decomp_all_48"]["E_tot_per_dim"] for c in cfgs_d_keys])

    ax.fill_between(xd, e_tot, e_real, where=(e_tot <= e_real), color="#DBEAFE", alpha=0.65)
    ax.plot(xd, e_real, "--", color="#334155", linewidth=1.0, label=r"Real $E_0$ (1.0)")
    ax.plot(xd, e_tot, "-o", color=C_OURS, markersize=3.5, label=r"Total $E_{\mathrm{tot}}$")
    ax.plot(xd, sig2, "-s", color=C_H1, markersize=3.2, label=r"Var. $\sigma_{\mathrm{cond}}^2$")
    ax.plot(xd, mu2, "-^", color=C_H2, markersize=3.4, label=r"Drift $\|\mu\|^2/d$")

    ax.annotate(
        f"ΔE = {e_tot[0]-e_real[0]:.2f}",
        xy=(0, e_tot[0]), xytext=(0.6, 0.72),
        fontsize=6.8, fontweight="bold", color=C_OURS,
        arrowprops=dict(arrowstyle="->", color=C_OURS, lw=0.75),
    )

    ax.set_xticks(xd)
    ax.set_xticklabels(cfgs_d)
    ax.set_xlabel("Guidance Scale w (Ditto)")
    ax.set_ylabel("Residual Energy (d = 48)")
    ax.set_ylim(0.14, 1.48)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=2, fontsize=6.1, frameon=True, framealpha=0.92,
              edgecolor="#CBD5E1", columnspacing=0.6, handlelength=1.4, handletextpad=0.35, borderpad=0.25)
    ax.set_title("(a) Energy Decomposition", fontweight="bold", pad=4)

    # --- Panel (b): Ditto Multi-Seed Detection AUROC ---
    ax = axes[1]
    nll_d = np.array([dit[c]["cluster_pooled_auroc"]["one_sided_nll"]["auroc"] for c in cfgs_d_keys])
    h2_d = np.array([dit[c]["cluster_pooled_auroc"]["head2_schur_only"]["auroc"] for c in cfgs_d_keys])
    h1_d = np.array([dit[c]["cluster_pooled_auroc"]["head1_causal_only"]["auroc"] for c in cfgs_d_keys])
    fu_d = np.array([dit[c]["cluster_pooled_auroc"]["unified_mctf_v2"]["auroc"] for c in cfgs_d_keys])
    fu_lo = np.array([dit[c]["cluster_pooled_auroc"]["unified_mctf_v2"]["speaker_cluster_ci95"][0] for c in cfgs_d_keys])
    fu_hi = np.array([dit[c]["cluster_pooled_auroc"]["unified_mctf_v2"]["speaker_cluster_ci95"][1] for c in cfgs_d_keys])

    ax.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.8)
    ax.fill_between(xd, fu_lo, fu_hi, color=C_OURS, alpha=0.14)
    ax.plot(xd, fu_d, "-o", color=C_OURS, markersize=3.6, linewidth=1.5, label="M-CTF")
    ax.plot(xd, h1_d, "-s", color=C_H1, markersize=3.2, linewidth=1.2, label="Head 1")
    ax.plot(xd, h2_d, "-^", color=C_H2, markersize=3.4, linewidth=1.2, label="Head 2")
    ax.plot(xd, nll_d, "--v", color=C_NLL, markersize=3.2, linewidth=1.1, label="1-Sided NLL")

    ax.annotate(
        "+36.7 pp",
        xy=(0, fu_d[0]), xytext=(0.95, 67.0),
        fontsize=6.8, fontweight="bold", color=C_OURS,
        arrowprops=dict(arrowstyle="->", color=C_OURS, lw=0.75),
    )

    ax.set_xticks(xd)
    ax.set_xticklabels(cfgs_d)
    ax.set_xlabel("Guidance Scale w (Ditto)")
    ax.set_ylabel("Detection AUROC (%)")
    ax.set_ylim(0, 106)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle=":", alpha=0.45)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.31), ncol=2, fontsize=5.7, frameon=True, framealpha=0.94,
              edgecolor="#CBD5E1", columnspacing=0.5, handlelength=1.25, handletextpad=0.3, borderpad=0.22, labelspacing=0.20)
    ax.set_title("(b) Ditto Guidance Sweep", fontweight="bold", pad=4)

    # --- Panel (c): Wan 2.2 (5B DiT) Multi-Seed CFG Sweep ---
    ax = axes[2]
    cfgs_w = ["1.0", "2.0", "4.0", "7.5", "12"]
    cfgs_w_keys = ["1.0", "2.0", "4.0", "7.5", "12.0"]
    xw = np.arange(len(cfgs_w))
    h2_w = np.array([wan[c]["cluster_pooled_auroc"]["head2_schur_only"]["auroc"] for c in cfgs_w_keys])
    h1_w = np.array([wan[c]["cluster_pooled_auroc"]["head1_causal_only"]["auroc"] for c in cfgs_w_keys])
    fu_w = np.array([wan[c]["cluster_pooled_auroc"]["unified_mctf_v2"]["auroc"] for c in cfgs_w_keys])
    h2_w_lo = np.array([wan[c]["cluster_pooled_auroc"]["head2_schur_only"]["speaker_cluster_ci95"][0] for c in cfgs_w_keys])
    h2_w_hi = np.array([wan[c]["cluster_pooled_auroc"]["head2_schur_only"]["speaker_cluster_ci95"][1] for c in cfgs_w_keys])

    ax.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.8)
    ax.fill_between(xw, h2_w_lo, h2_w_hi, color=C_H2, alpha=0.13)
    ax.plot(xw, h1_w, "-s", color=C_H1, markersize=3.3, linewidth=1.3, label="Head 1 (Causal)")
    ax.plot(xw, fu_w, "-o", color=C_OURS, markersize=3.6, linewidth=1.5, label="M-CTF (Ours)")
    ax.plot(xw, h2_w, "-^", color=C_H2, markersize=3.4, linewidth=1.2, label="Head 2 (Schur)")

    ax.annotate(
        "+37.5 pp",
        xy=(2, fu_w[2]), xytext=(0.55, 61.0),
        fontsize=6.8, fontweight="bold", color=C_OURS,
        arrowprops=dict(arrowstyle="->", color=C_OURS, lw=0.75),
    )

    ax.set_xticks(xw)
    ax.set_xticklabels(cfgs_w)
    ax.set_xlabel("Guidance Scale w (Wan 2.2)")
    ax.set_ylabel("Detection AUROC (%)")
    ax.set_ylim(18, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=6.1, frameon=True, framealpha=0.92,
              edgecolor="#CBD5E1", handlelength=1.5, handletextpad=0.35, borderpad=0.25, labelspacing=0.22)
    ax.set_title("(c) Wan 2.2 (5B DiT) Sweep", fontweight="bold", pad=4)

    save_both(fig, "fig2_cfg_mechanism")


# =============================================================================
# FIGURE 3: t=0 Streaming & Authentic Scaling (Exact 6.75 in ICML \textwidth)
# =============================================================================
def make_fig3_streaming_and_scaling() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.92))
    plt.subplots_adjust(wspace=0.31)

    # --- Panel (a): Prefix-Max Trajectory AUROC (0.8s -> 4.0s) ---
    ax = axes[0]
    curves = t22["prefix_max_trajectory_auroc_curves"]
    t_steps = ["0.8s", "1.6s", "2.4s", "3.2s", "4.0s"]
    xt = np.array([0.8, 1.6, 2.4, 3.2, 4.0])

    c_echo = [curves["MAVOS_EchoMimic"][k] for k in t_steps]
    c_dit = [curves["Ditto_AllCFG"][k] for k in t_steps]
    c_mav = [curves["MAVOS_1000"][k] for k in t_steps]

    ax.plot(xt, c_echo, "-o", color=C_OURS, markersize=3.6, linewidth=1.5, label="EchoMimic (+11.1)")
    ax.plot(xt, c_dit, "-s", color=C_H1, markersize=3.3, linewidth=1.3, label="Ditto (+13.0)")
    ax.plot(xt, c_mav, "-^", color=C_H2, markersize=3.4, linewidth=1.2, label="MAVOS-DD (+3.7)")

    ax.text(0.82, c_echo[0] - 4.5, f"{c_echo[0]:.1f}", ha="center", fontsize=6.6, fontweight="bold", color=C_OURS)
    ax.text(3.92, c_echo[-1] + 2.0, f"{c_echo[-1]:.1f}", ha="center", fontsize=6.6, fontweight="bold", color=C_OURS)

    ax.set_xticks(xt)
    ax.set_xticklabels([f"{v:.1f}" for v in xt])
    ax.set_xlabel("Horizon t in Seconds (t = 0)")
    ax.set_ylabel("Trajectory AUROC (%)")
    ax.set_ylim(61, 99.5)
    ax.set_xlim(0.55, 4.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=6.1, frameon=True, framealpha=0.92,
              edgecolor="#CBD5E1", handlelength=1.4, handletextpad=0.35, borderpad=0.25, labelspacing=0.22)
    ax.set_title("(a) Sequential AUROC", fontweight="bold", pad=4)

    # --- Panel (b): Anytime Real FPR Control Across 5 Cohorts ---
    ax = axes[1]
    rules = sa["stepA2_t22_theorem2_excess_and_lavdf_changepoint"]["streaming_4s_exact_rules"]
    ltx_str = p3["tier1_streaming_evaluation"]["LTX2_JointAV_Blind_120"]

    cohorts = ["UGC", "TV", "VGG", "MAV", "LTX2"]
    keys_c = ["MVAD_Real_UGC_500", "TalkVid_300", "VGGSound_400", "MAVOS_Real_300"]

    r1_vals = [rules["R1_Naive_Repeated"]["anytime_fpr_pct"][k] for k in keys_c] + [np.nan]
    r2_vals = [rules["R2_Theorem2_ConstOrderStat"]["anytime_fpr_pct"][k] for k in keys_c] + [ltx_str["R2_Theorem2_ConstOrderStat"]["anytime_real_fpr_pct"]]
    r3_vals = [rules["R3_Theorem2_ExcessOrderStat"]["anytime_fpr_pct"][k] for k in keys_c] + [ltx_str["R3_Theorem2_ExcessOrderStat"]["anytime_real_fpr_pct"]]

    xc = np.arange(len(cohorts))
    bw = 0.25
    ax.bar(xc[:4] - bw, r1_vals[:4], bw, color=C_NLL, alpha=0.85, label="Naive Repeat")
    ax.bar(xc, r2_vals, bw, color=C_H2, alpha=0.85, label="Global Order")
    b_r3 = ax.bar(xc + bw, r3_vals, bw, color=C_OURS, edgecolor="#0F172A", linewidth=0.45, label="Excess (Ours)")

    ax.axhline(5.0, color="#DC2626", linestyle="--", linewidth=0.9, label="α = 5.0%")
    ax.text(2 - bw, 10.55, "10.3", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_NLL)
    for idx_b, bar in enumerate(b_r3):
        h = bar.get_height()
        yv = 5.35 if idx_b == 2 else h + 0.28
        ax.text(bar.get_x() + bar.get_width() / 2 + (0.04 if idx_b == 2 else 0.0), yv, f"{h:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_OURS)

    ax.set_xticks(xc)
    ax.set_xticklabels(cohorts)
    ax.set_xlabel("Authentic Stream Cohort")
    ax.set_ylabel("Anytime FPR (%) [↓]")
    ax.set_ylim(0, 16.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=2, fontsize=5.9, frameon=True, framealpha=0.92,
              edgecolor="#CBD5E1", columnspacing=0.55, handlelength=1.1, handletextpad=0.3, borderpad=0.22)
    ax.set_title("(b) Family-Wise Stream FPR", fontweight="bold", pad=4)

    # --- Panel (c): Unlabeled Real Scaling (5k -> 22.5k) ---
    ax = axes[2]
    uf_22 = g1["scale_full"]["variants"]["Unified_MCTF_Final"]
    uf_5k = sa["stepA4_clean_5k_equal_budget_v2"]["variants"]["Unified_MCTF_Final"]

    metrics_s = ["Dev\nMean", "Ditto\nSweep", "Ditto\nHoldout", "Wan 2.2\n5B DiT"]
    v_5k = [
        uf_5k["dev"]["Avg9_SPv2"],
        uf_5k["dev"]["Ditto_Mean"],
        uf_5k["sameid300"]["ditto75"],
        uf_5k["wan22"]["Mean"],
    ]
    v_22k = [
        uf_22["dev"]["Avg9_SPv2"],
        uf_22["dev"]["Ditto_Mean"],
        uf_22["sameid300"]["ditto75"],
        uf_22["wan22"]["Mean"],
    ]

    xs = np.arange(len(metrics_s))
    ws = 0.34
    ax.bar(xs - ws / 2, v_5k, ws, color="#93C5FD", edgecolor="#2563EB", linewidth=0.5, label=r"$N_{\mathrm{fit}}=5\mathrm{k}$")
    ax.bar(xs + ws / 2, v_22k, ws, color=C_OURS, edgecolor="#0F172A", linewidth=0.5, label=r"$N_{\mathrm{fit}}=22.5\mathrm{k}$")

    for i in range(len(xs)):
        diff = v_22k[i] - v_5k[i]
        ax.text(xs[i], max(v_22k[i], v_5k[i]) + 2.0, f"+{diff:.1f}", ha="center", fontsize=6.5, fontweight="bold", color="#047857")

    ax.set_xticks(xs)
    ax.set_xticklabels(metrics_s, fontsize=6.8)
    ax.set_xlabel("Evaluation Benchmark")
    ax.set_ylabel("AUROC (%)")
    ax.set_ylim(38, 108)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=2, fontsize=6.1, frameon=True, framealpha=0.92,
              edgecolor="#CBD5E1", columnspacing=0.6, handlelength=1.1, handletextpad=0.3, borderpad=0.22)
    ax.set_title("(c) Authentic Data Scaling", fontweight="bold", pad=4)

    save_both(fig, "fig3_streaming_and_scaling")


# =============================================================================
# FIGURE 4: Scope & Six-Suite FPR Audit (Exact 3.25 in ICML \columnwidth)
# =============================================================================
def make_fig4_boundary_audit() -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.25, 2.86), gridspec_kw={"height_ratios": [1.0, 1.05], "hspace": 0.64})

    hom_sub = p3["suites"]["Homol_Avatar_Blind_600"]["subgroup_breakdown"]
    h3_det = p3["suites"]["Hallo3_SameID_Blind_100"]["detectors"]
    dfdc_det = p3["suites"]["DFDC_Blind_600"]["detectors"]

    stages = ["Hallo\n(UNet)", "Hallo2\n(UNet)", "Hallo3\n(Anneal.)", "DFDC\n(Swap)"]
    ours_b = [hom_sub["Hallo"]["Unified_MCTF_v2"], hom_sub["Hallo2"]["Unified_MCTF_v2"], h3_det["Unified_MCTF_v2"]["auroc"], dfdc_det["Unified_MCTF_v2"]["auroc"]]
    res_b = [hom_sub["Hallo"]["ReStraV_OC21D"], hom_sub["Hallo2"]["ReStraV_OC21D"], h3_det["Official_ReStraV_OC21D"]["auroc"], dfdc_det["Official_ReStraV_OC21D"]["auroc"]]
    dem_b = [67.44, 67.44, h3_det["Official_DeMamba_Cal95"]["auroc"], dfdc_det["Official_DeMamba_Cal95"]["auroc"]]

    xb = np.arange(len(stages))
    wb = 0.25
    b_o = ax1.bar(xb - wb, ours_b, wb, color=C_OURS, edgecolor="#0F172A", lw=0.45, label="M-CTF")
    ax1.bar(xb, res_b, wb, color=C_BASE1, alpha=0.88, label="ReStraV")
    ax1.bar(xb + wb, dem_b, wb, color=C_BASE2, alpha=0.82, label="DeMamba*")

    ax1.axhline(50.0, color="#475569", linestyle="--", linewidth=0.75)
    ax1.axvspan(1.55, 3.55, color="#F1F5F9", alpha=0.85, zorder=0)
    ax1.text(2.50, 89.0, "0.8s Granularity Scope", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#334155")

    for bar in b_o:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", fontsize=6.4, fontweight="bold", color=C_OURS)

    ax1.set_xticks(xb)
    ax1.set_xticklabels(stages, fontsize=6.9)
    ax1.set_ylabel("AUROC (%)", fontsize=7.6)
    ax1.set_ylim(25, 118)
    ax1.set_xlim(-0.5, 3.52)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper center", fontsize=6.2, frameon=True, framealpha=0.92,
               edgecolor="#CBD5E1", ncol=3, columnspacing=0.7, handlelength=1.1, handletextpad=0.3, borderpad=0.22)
    ax1.set_title("(a) Portrait Schedules and Face Swaps", fontweight="bold", fontsize=8.1, pad=3.5)

    suite_order = [
        ("LTX2_JointAV_Blind_120", "LTX2"),
        ("Hallo3_SameID_Blind_100", "Hallo3"),
        ("Homol_Avatar_Blind_600", "Avatar"),
        ("Unseen_T2AV_2026_Blind_300", "NatAV"),
        ("Open_T2AV_Blind_600", "OpenAV"),
        ("DFDC_Blind_600", "DFDC"),
    ]
    xs6 = np.arange(len(suite_order))
    fpr_ours = [p3["suites"][k]["detectors"]["Unified_MCTF_v2"]["fpr_at_alpha05"] for k, _ in suite_order]
    fpr_spv2 = [p3["suites"][k]["detectors"]["SP_CTF_v2_NonCausal_6Enc"]["fpr_at_alpha05"] for k, _ in suite_order]
    fpr_avad = [p3["suites"][k]["detectors"]["Official_AVAD"]["fpr_at_alpha05"] for k, _ in suite_order]
    fpr_dem = [p3["suites"][k]["detectors"]["Official_DeMamba_Cal95"]["fpr_at_alpha05"] for k, _ in suite_order]

    w6 = 0.20
    ax2.bar(xs6 - 1.5 * w6, fpr_dem, w6, color=C_BASE2, alpha=0.82, label="DeMamba*")
    ax2.bar(xs6 - 0.5 * w6, fpr_avad, w6, color=C_BASE3, alpha=0.85, label="AVAD")
    ax2.bar(xs6 + 0.5 * w6, fpr_spv2, w6, color=C_H2, alpha=0.85, label="6-Enc. Flow")
    b6_o = ax2.bar(xs6 + 1.5 * w6, fpr_ours, w6, color=C_OURS, edgecolor="#0F172A", lw=0.45, label="M-CTF (≤3.3%)")

    ax2.axhline(5.0, color="#DC2626", linestyle="--", linewidth=0.85)
    for bar in b6_o:
        h = bar.get_height()
        yv = 5.8 if h > 0 else 0.8
        ax2.text(bar.get_x() + bar.get_width() / 2 + 0.04, yv, f"{h:.1f}", ha="center", fontsize=6.0, fontweight="bold", color=C_OURS)

    ax2.set_xticks(xs6)
    ax2.set_xticklabels([lbl for _, lbl in suite_order], fontsize=6.9)
    ax2.set_ylabel("Real FPR (%) [↓]", fontsize=7.6)
    ax2.set_ylim(0, 54)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=6.0, frameon=True, framealpha=0.92,
               edgecolor="#CBD5E1", ncol=2, columnspacing=0.6, handlelength=1.1, handletextpad=0.3, borderpad=0.22)
    ax2.set_title("(b) Authentic FPR Across Six Held-Out Suites", fontweight="bold", fontsize=8.1, pad=3.5)

    save_both(fig, "fig4_boundary_audit")


if __name__ == "__main__":
    from scripts.paper_figures import build_fig1_overview as build_v4_cvpr_fig1
    build_v4_cvpr_fig1.main()
    make_fig2_cfg_mechanism()
    make_fig3_streaming_and_scaling()
    make_fig4_boundary_audit()
    print("ALL 4 NATIVE-SCALE ICML FIGURES GENERATED.")

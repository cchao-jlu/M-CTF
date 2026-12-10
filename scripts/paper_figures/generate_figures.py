#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate publication-grade vector PDF & PNG figures (Figures 3-6) for M-CTF
directly from locked JSON evaluation reports in `results/unified_mctf_p1/`.

- Double-column (`figure*`): width = 6.75 inches (exact 1.00x scale)
- Single-column (`figure`):  width = 3.25 inches (exact 1.00x scale)
- Pure TrueType (`pdf.fonttype = 42`, `ps.fonttype = 42`) -> 0 Type-3 fonts.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRATCH = REPO_ROOT / "results" / "unified_mctf_p1"
FIG_DIR = REPO_ROOT / "results" / "figures"
PREV_DIR = REPO_ROOT / "assets"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)


def check_no_type3(pdf_path: Path) -> None:
    pdffonts = shutil.which("pdffonts")
    if pdffonts:
        fonts = subprocess.check_output([pdffonts, str(pdf_path)], text=True)
        assert "Type 3" not in fonts, f"Type-3 font detected in {pdf_path}!\n{fonts}"


def save_both(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    check_no_type3(pdf_path)
    print(f"Saved {pdf_path} and {png_path}")


def style_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#1E293B")
    ax.spines["bottom"].set_color("#1E293B")
    ax.grid(axis=grid_axis, linestyle=":", color="#CBD5E1", alpha=0.75, zorder=0)
    ax.set_axisbelow(True)


def style_pill_legend(leg: mpl.legend.Legend) -> None:
    leg.get_frame().set_linewidth(0.65)
    leg.get_frame().set_boxstyle("round,pad=0.22,rounding_size=0.35")


# -----------------------------------------------------------------------------
# FIGURE 3 (fig2_cfg_mechanism.pdf): Multi-Seed Verification of Proposition 3.1
# -----------------------------------------------------------------------------
def build_fig2(sa: dict) -> None:
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 8.2, "axes.titlesize": 8.5,
        "xtick.labelsize": 7.3, "ytick.labelsize": 7.3,
        "legend.fontsize": 6.45,
        "axes.linewidth": 0.75, "grid.linewidth": 0.45,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.major.size": 2.7, "ytick.major.size": 2.7,
    })

    fig = plt.figure(figsize=(6.75, 2.08))
    gs = gridspec.GridSpec(
        1, 4, figure=fig,
        width_ratios=[1.06, 0.13, 1.00, 1.00],
        wspace=0.12, left=0.068, right=0.992, bottom=0.20, top=0.745,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[2])
    ax_c = fig.add_subplot(gs[3], sharey=ax_b)

    s1 = sa["stepA1_t21_exact_48_12_36_and_cluster_ci"]
    dit_sa = s1["Ditto"]["per_cfg"]
    wan_sa = s1["Wan22_MF"]["per_cfg"]

    w_d_keys = ["0.5", "1.0", "2.0", "4.0", "7.0", "12.0"]
    w_d_vals = np.array([float(k) for k in w_d_keys])
    w_w_keys = ["1.0", "2.0", "4.0", "7.5", "12.0"]
    w_w_vals = np.array([float(k) for k in w_w_keys])

    # Panel (a): Energy Decomposition
    style_ax(ax_a, "both")
    e_real = np.array([dit_sa[c]["decomp_all_48"]["E_real_per_dim"] for c in w_d_keys])
    sig2 = np.array([dit_sa[c]["decomp_all_48"]["sigma_cond_sq"] for c in w_d_keys])
    mu2 = np.array([dit_sa[c]["decomp_all_48"]["mu_drift_sq_per_dim"] for c in w_d_keys])
    e_tot = np.array([dit_sa[c]["decomp_all_48"]["E_tot_per_dim"] for c in w_d_keys])

    ax_a.fill_between(w_d_vals, e_tot, e_real, where=(e_tot <= e_real),
                      color="#DBEAFE", alpha=0.65, edgecolor="none", zorder=1)

    h_auth, = ax_a.plot(w_d_vals, e_real, "--", color="#334155", linewidth=1.1,
                        label="Authentic", zorder=2)
    h_tot, = ax_a.plot(w_d_vals, e_tot, "-o", color="#0F172A", markersize=3.7,
                       markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.55,
                       label=r"Total $\mathcal{E}_w/d$", zorder=5)
    h_var, = ax_a.plot(w_d_vals, sig2, "-s", color="#15803D", markersize=3.4,
                       markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.35,
                       label=r"Var. $\sigma_w^2$", zorder=4)
    h_drf, = ax_a.plot(w_d_vals, mu2, "-^", color="#C2410C", markersize=3.7,
                       markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.35,
                       label=r"Drift $\|\mu_w\|^2/d$", zorder=3)

    ax_a.plot([1.36], [0.952], marker="o", markersize=1.8, color="#1E40AF", zorder=6)
    ax_a.annotate(
        r"$\Delta\mathcal{E}(w) < 0$",
        xy=(1.36, 0.952),
        xytext=(1.56, 0.735),
        fontsize=6.2,
        color="#1E40AF",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="-", color="#1E40AF", lw=0.72, shrinkA=1.5, shrinkB=0.5),
        zorder=7,
    )

    ax_a.set_xscale("log", base=2)
    ax_a.minorticks_off()
    ax_a.set_xticks(w_d_vals)
    ax_a.set_xticklabels(w_d_keys)
    ax_a.set_xlim(0.41, 14.5)
    ax_a.set_ylim(0.14, 1.13)
    ax_a.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel(r"Guidance Scale $w$ ($\log_2\!$ scale)")
    ax_a.set_ylabel(r"Normalized Energy ($\mathcal{E}_w/d$)")
    ax_a.set_title("(a) Energy Decomposition", fontweight="bold", pad=5.0)

    # Panels (b) & (c): Clean mean trajectories (cluster-bootstrap 95% CIs in Table 11)
    dodge_map = {
        "unified_mctf_v2": +1.4,
        "head1_causal_only": -2.3,
        "head2_schur_only": -0.8,
        "one_sided_nll": +1.4,
    }
    specs = [
        ("unified_mctf_v2", "M-CTF (Ours)", "#1D4ED8", "-", "o", 3.9, 1.70, False, 7),
        ("head1_causal_only", r"Innov. ($\mathcal{F}_{\mathrm{innov}}$)", "#7C3AED", "-.", "D", 3.05, 1.22, True, 8),
        ("head2_schur_only", "Static Schur", "#B45309", "-", "^", 3.65, 1.32, False, 5),
        ("one_sided_nll", "1-Sided NLL", "#DC2626", "--", "v", 3.55, 1.25, False, 4),
    ]

    for ax_i, (w_vals, w_keys, cfg_sa, xlab, title_s) in enumerate([
        (w_d_vals, w_d_keys, dit_sa, r"Guidance Scale $w$ ($\log_2\!$ scale)", "(b) Ditto Guidance Sweep"),
        (w_w_vals, w_w_keys, wan_sa, r"Guidance Scale $w$ ($\log_2\!$ scale)", "(c) Wan 2.2 (5B DiT) Sweep"),
    ]):
        ax = ax_b if ax_i == 0 else ax_c
        style_ax(ax, "both")
        ax.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.88, zorder=1)

        if ax_i == 0:
            ax.text(0.46, 44.5, "Chance (50%)", fontsize=5.9, color="#64748B",
                    ha="left", va="top", style="italic",
                    bbox=dict(boxstyle="square,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
                    zorder=2)
        else:
            w_div = float(np.sqrt(7.5 * 12.0))
            ax.axvline(w_div, color="#94A3B8", linestyle="--", linewidth=0.80, zorder=2)
            ax.text(
                12.15, 14.5,
                "Over-sat.\n" + r"($\Delta\mathcal{E}>0$)",
                fontsize=5.8, color="#64748B", ha="center", va="center",
                linespacing=1.15, zorder=3,
            )

        for sa_k, lbl, col, ls, mk, ms, lw, hollow, zo in specs:
            v = np.array([float(cfg_sa[k]["cluster_pooled_auroc"][sa_k]["auroc"]) for k in w_keys])
            dx_pt = dodge_map[sa_k]
            tr = ax.transData + ScaledTranslation(dx_pt / 72.0, 0.0, fig.dpi_scale_trans)
            mfc = "#FFFFFF" if hollow else col
            mec = col if hollow else "#FFFFFF"
            mew = 0.95 if hollow else 0.55
            ax.plot(w_vals, v, linestyle=ls, color=col, marker=mk, markersize=ms,
                    markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew,
                    linewidth=lw, transform=tr, zorder=zo)

        ax.set_xscale("log", base=2)
        ax.minorticks_off()
        ax.set_xticks(w_vals)
        ax.set_xticklabels(w_keys)
        right_pad = 1.34 if ax_i == 1 else 1.22
        ax.set_xlim(w_vals[0] * 0.82, w_vals[-1] * right_pad)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel(xlab)
        ax.set_title(title_s, fontweight="bold", pad=5.0)

    ax_b.set_ylabel(r"Detection AUROC (%) ($\uparrow$)")
    plt.setp(ax_c.get_yticklabels(), visible=False)

    leg_y = 0.852
    leg_kw = dict(
        loc="lower center", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        framealpha=1.0, fontsize=6.42, borderpad=0.30, handlelength=1.55, handletextpad=0.35,
    )
    leg_a = fig.legend(
        [h_auth, h_tot, h_var, h_drf],
        ["Authentic", r"Total $\mathcal{E}_w/d$", r"Var. $\sigma_w^2$", r"Drift $\|\mu_w\|^2/d$"],
        bbox_to_anchor=(0.236, leg_y), ncol=4, columnspacing=0.72, **leg_kw,
    )
    style_pill_legend(leg_a)

    det_handles = [
        Line2D([0], [0], color=col, linestyle=ls, linewidth=lw,
               marker=mk, markersize=ms - 0.2,
               markerfacecolor=("#FFFFFF" if hollow else col),
               markeredgecolor=(col if hollow else "#FFFFFF"),
               markeredgewidth=(0.95 if hollow else 0.55))
        for _, _, col, ls, mk, ms, lw, hollow, _ in specs
    ]
    det_labels = [lbl for _, lbl, *_ in specs]
    leg_bc = fig.legend(det_handles, det_labels, bbox_to_anchor=(0.735, leg_y),
                        ncol=len(specs), columnspacing=0.72, **leg_kw)
    style_pill_legend(leg_bc)

    save_both(fig, "fig2_cfg_mechanism", dpi=320)


# -----------------------------------------------------------------------------
# FIGURE 4 (fig3_streaming_and_scaling.pdf) & FIGURE 5 (fig4_boundary_audit.pdf)
# -----------------------------------------------------------------------------
def build_fig3_and_fig4(g1: dict, sa: dict, t22: dict, p3: dict) -> None:
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 8.1, "axes.titlesize": 8.4,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
        "legend.fontsize": 6.35,
        "axes.linewidth": 0.75, "grid.linewidth": 0.45,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    })

    C_OURS = "#1D4ED8"
    C_OURS_5K = "#93C5FD"
    C_NLL = "#DC2626"
    C_SLATE = "#64748B"
    C_DEM = "#7C3AED"
    C_AVAD = "#EA580C"
    C_AVH = "#A16207"

    # --- FIGURE 4 (fig3_streaming_and_scaling.pdf) ---
    fig = plt.figure(figsize=(6.75, 2.08))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.0, 1.04, 1.0],
        wspace=0.30, left=0.066, right=0.992, bottom=0.20, top=0.745,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    style_ax(ax_a, "both")
    curves = t22["prefix_max_trajectory_auroc_curves"]
    t_steps = ["0.8s", "1.6s", "2.4s", "3.2s", "4.0s"]
    xt = np.array([0.8, 1.6, 2.4, 3.2, 4.0])

    c_echo = [curves["MAVOS_EchoMimic"][k] for k in t_steps]
    c_dit = [curves["Ditto_AllCFG"][k] for k in t_steps]
    c_mav = [curves["MAVOS_1000"][k] for k in t_steps]

    ax_a.axvline(1.6, color="#94A3B8", linestyle="--", linewidth=0.75, zorder=1)
    ax_a.text(1.66, 65.0, "Median stop (1.60 s)", fontsize=5.75, color="#475569",
              style="italic", ha="left", va="bottom", zorder=2)

    tr_dit = ax_a.transData + ScaledTranslation(+1.8 / 72.0, 0.0, fig.dpi_scale_trans)
    tr_mav = ax_a.transData + ScaledTranslation(-1.8 / 72.0, 0.0, fig.dpi_scale_trans)

    ha1, = ax_a.plot(xt, c_echo, "-o", color="#1E3A8A", markersize=3.9,
                     markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.55, label="EchoMimic", zorder=5)
    ha2, = ax_a.plot(xt, c_dit, "-s", color="#7E22CE", markersize=3.5,
                     markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.40,
                     transform=tr_dit, label="Ditto", zorder=4)
    ha3, = ax_a.plot(xt, c_mav, "-^", color="#334155", markersize=3.7,
                     markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.35,
                     transform=tr_mav, label="MAVOS-DD", zorder=3)

    ax_a.set_xticks(xt)
    ax_a.set_xticklabels([f"{v:.1f}" for v in xt])
    ax_a.set_xlabel(r"Streaming Horizon $t$ (s)")
    ax_a.set_ylabel(r"Running-Max AUROC (%) ($\uparrow$)")
    ax_a.set_ylim(63, 95.5)
    ax_a.set_yticks([65, 75, 85, 95])
    ax_a.set_xlim(0.55, 4.28)
    ax_a.set_title("(a) Sequential AUROC", fontweight="bold", pad=5.0)

    style_ax(ax_b, "y")
    rules = sa["stepA2_t22_theorem2_excess_and_lavdf_changepoint"]["streaming_4s_exact_rules"]
    ltx_str = p3["tier1_streaming_evaluation"]["LTX2_JointAV_Blind_120"]

    cohorts = ["UGC", "TV", "VGG", "MAV", "LTX-2"]
    keys_c = ["MVAD_Real_UGC_500", "TalkVid_300", "VGGSound_400", "MAVOS_Real_300"]

    r1_dev = [rules["R1_Naive_Repeated"]["anytime_fpr_pct"][k] for k in keys_c]
    r2_dev = [rules["R2_Theorem2_ConstOrderStat"]["anytime_fpr_pct"][k] for k in keys_c]
    r3_dev = [rules["R3_Theorem2_ExcessOrderStat"]["anytime_fpr_pct"][k] for k in keys_c]
    r2_ltx = ltx_str["R2_Theorem2_ConstOrderStat"]["anytime_real_fpr_pct"]
    r3_ltx = ltx_str["R3_Theorem2_ExcessOrderStat"]["anytime_real_fpr_pct"]

    ax_b.axhspan(0, 5.0, color="#DCFCE7", alpha=0.45, zorder=0)

    x_dev = np.arange(4)
    bw = 0.25
    b1 = ax_b.bar(x_dev - bw, r1_dev, bw, color=C_NLL, alpha=0.86, edgecolor="#1E293B", linewidth=0.42, label="Naive Rep.", zorder=3)
    b2 = ax_b.bar(x_dev, r2_dev, bw, color=C_SLATE, alpha=0.88, edgecolor="#1E293B", linewidth=0.42, label="Global Order", zorder=3)
    b3 = ax_b.bar(x_dev + bw, r3_dev, bw, color=C_OURS, edgecolor="#0F172A", linewidth=0.48, label="Excess (Ours)", zorder=4)

    ax_b.axvline(3.52, color="#94A3B8", linestyle=":", linewidth=0.85, zorder=1)
    ax_b.text(4.02, 11.15, "Held-Out", fontsize=5.8, color="#475569", style="italic",
              ha="center", va="top", zorder=2)
    ax_b.text(4.0 - bw, 0.25, "–", fontsize=7.0, color="#64748B", ha="center", va="bottom", zorder=4)
    ax_b.bar([4.0], [r2_ltx], bw, color=C_SLATE, alpha=0.88, edgecolor="#1E293B", linewidth=0.42, zorder=3)
    ax_b.bar([4.0 + bw], [r3_ltx], bw, color=C_OURS, edgecolor="#0F172A", linewidth=0.48, zorder=4)

    ax_b.axhline(5.0, color=C_NLL, linestyle="--", linewidth=0.90, zorder=5)
    ax_b.text(1.0, 5.35, r"$\alpha = 5\%$", fontsize=5.9, color=C_NLL, fontweight="bold", ha="center", va="bottom", zorder=6)

    ax_b.set_xticks(np.arange(len(cohorts)))
    ax_b.set_xticklabels(cohorts)
    ax_b.set_xlim(-0.52, 4.54)
    ax_b.set_xlabel("Authentic Stream Source")
    ax_b.set_ylabel(r"Anytime FPR (%) ($\downarrow$)")
    ax_b.set_ylim(0, 11.8)
    ax_b.set_yticks([0, 2.5, 5.0, 7.5, 10.0])
    ax_b.set_title("(b) Family-Wise Stream FPR", fontweight="bold", pad=5.0)

    style_ax(ax_c, "y")
    uf_22 = g1["scale_full"]["variants"]["Unified_MCTF_Final"]
    uf_5k = sa["stepA4_clean_5k_equal_budget_v2"]["variants"]["Unified_MCTF_Final"]

    metrics_s = ["Dev", "MAVOS-DD", "Ditto", "Wan 2.2"]
    v_5k = [uf_5k["dev"]["Avg9_SPv2"], uf_5k["dev"]["MAVOS_All"], uf_5k["dev"]["Ditto_Mean"], uf_5k["wan22"]["Mean"]]
    v_22k = [uf_22["dev"]["Avg9_SPv2"], uf_22["dev"]["MAVOS_All"], uf_22["dev"]["Ditto_Mean"], uf_22["wan22"]["Mean"]]

    ax_c.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.88, zorder=1)
    xs = np.arange(len(metrics_s))
    ws = 0.33
    c1 = ax_c.bar(xs - ws / 2, v_5k, ws, color=C_OURS_5K, edgecolor="#1E3A8A", linewidth=0.45, label=r"$N_{\mathrm{fit}} = 5\mathrm{k}$", zorder=3)
    c2 = ax_c.bar(xs + ws / 2, v_22k, ws, color=C_OURS, edgecolor="#0F172A", linewidth=0.48, label=r"$N_{\mathrm{fit}} = 22.5\mathrm{k}$ (Ours)", zorder=4)

    for idx, (y5, y22) in enumerate(zip(v_5k, v_22k)):
        gain = y22 - y5
        ax_c.text(xs[idx] + ws / 2, y22 + 1.1, f"+{gain:.2f}", fontsize=5.35, fontweight="bold",
                  color="#1E40AF", ha="center", va="bottom", zorder=5)

    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(metrics_s, fontsize=6.7)
    ax_c.set_xlim(-0.52, 3.52)
    ax_c.set_xlabel("Evaluation Benchmark")
    ax_c.set_ylabel(r"Detection AUROC (%) ($\uparrow$)")
    ax_c.set_ylim(40, 93.0)
    ax_c.set_yticks([40, 50, 60, 70, 80, 90])
    ax_c.set_title("(c) Authentic Data Scaling", fontweight="bold", pad=5.0)

    leg_y = 0.852
    leg_kw = dict(
        loc="lower center", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        framealpha=1.0, fontsize=6.25, borderpad=0.28, handletextpad=0.32,
    )
    for ax_cur, handles, labels, ncol, cspace, hlen in [
        (ax_a, [ha1, ha2, ha3], ["EchoMimic", "Ditto", "MAVOS-DD"], 3, 0.58, 1.35),
        (ax_b, [b1, b2, b3], ["Naive Rep.", "Global Order", "Excess (Ours)"], 3, 0.48, 1.02),
        (ax_c, [c1, c2], [r"$N_{\mathrm{fit}} = 5\mathrm{k}$", r"$N_{\mathrm{fit}} = 22.5\mathrm{k}$ (Ours)"], 2, 0.62, 1.08),
    ]:
        pos = ax_cur.get_position()
        cx = 0.5 * (pos.x0 + pos.x1)
        leg = fig.legend(handles, labels, bbox_to_anchor=(cx, leg_y), ncol=ncol,
                         columnspacing=cspace, handlelength=hlen, **leg_kw)
        style_pill_legend(leg)

    save_both(fig, "fig3_streaming_and_scaling")

    # --- FIGURE 5 (fig4_boundary_audit.pdf) ---
    fig = plt.figure(figsize=(3.25, 3.10))
    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.0, 1.04],
        hspace=1.00, left=0.145, right=0.985, bottom=0.090, top=0.835,
    )
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    hom_sub = p3["suites"]["Homol_Avatar_Blind_600"]["subgroup_breakdown"]
    h3_det = p3["suites"]["Hallo3_SameID_Blind_100"]["detectors"]
    dfdc_det = p3["suites"]["DFDC_Blind_600"]["detectors"]

    stages = ["Hallo\n(UNet)", "Hallo2\n(UNet)", "Hallo3\n(Anneal.)", "DFDC\n(Swap)"]
    ours_b = [hom_sub["Hallo"]["Unified_MCTF_v2"], hom_sub["Hallo2"]["Unified_MCTF_v2"], h3_det["Unified_MCTF_v2"]["auroc"], dfdc_det["Unified_MCTF_v2"]["auroc"]]
    res_b = [hom_sub["Hallo"]["ReStraV_OC21D"], hom_sub["Hallo2"]["ReStraV_OC21D"], h3_det["Official_ReStraV_OC21D"]["auroc"], dfdc_det["Official_ReStraV_OC21D"]["auroc"]]
    dem_b = [67.44, 67.44, h3_det["Official_DeMamba_Cal95"]["auroc"], dfdc_det["Official_DeMamba_Cal95"]["auroc"]]

    style_ax(ax1, "y")
    xb = np.arange(len(stages))
    wb = 0.25
    ax1.axvspan(1.52, 3.50, color="#F1F5F9", alpha=0.92, zorder=0)
    ax1.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.85, zorder=1)

    p3_bar = ax1.bar(xb - wb, dem_b, wb, color=C_DEM, edgecolor="#1E293B", lw=0.42, alpha=0.86, label="DeMamba*", zorder=3)
    p2 = ax1.bar(xb, res_b, wb, color=C_SLATE, edgecolor="#1E293B", lw=0.42, alpha=0.90, label="ReStraV-OC21D", zorder=3)
    p1 = ax1.bar(xb + wb, ours_b, wb, color=C_OURS, edgecolor="#0F172A", lw=0.48, label="M-CTF (Ours)", zorder=4)

    for idx_h in (0, 1):
        ax1.text(xb[idx_h] - wb, dem_b[idx_h] + 1.2, r"$\dagger$", fontsize=6.2,
                 color="#5B21B6", ha="center", va="bottom", zorder=5)

    ax1.text(2.50, 96.5, r"$0.8\,\mathrm{s}$ Granularity Scope", ha="center", va="top",
             fontsize=6.3, style="italic", color="#334155",
             bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.5, alpha=0.88),
             zorder=5)

    ax1.set_xticks(xb)
    ax1.set_xticklabels(stages, fontsize=6.8)
    ax1.set_ylabel(r"AUROC (%) ($\uparrow$)", fontsize=7.6)
    ax1.set_ylim(25, 103)
    ax1.set_yticks([25, 50, 75, 100])
    ax1.set_xlim(-0.52, 3.50)
    ax1.set_title("(a) Portrait Schedules and Face Swaps", fontweight="bold", fontsize=8.2, pad=4.5)

    suite_order = [
        ("LTX2_JointAV_Blind_120", "LTX-2"),
        ("Hallo3_SameID_Blind_100", "Hallo3"),
        ("Homol_Avatar_Blind_600", "THB"),
        ("Unseen_T2AV_2026_Blind_300", "NativeAV"),
        ("Open_T2AV_Blind_600", "OpenT2AV"),
        ("DFDC_Blind_600", "DFDC"),
    ]
    xs6 = np.arange(len(suite_order))
    fpr_ours = [p3["suites"][k]["detectors"]["Unified_MCTF_v2"]["fpr_at_alpha05"] for k, _ in suite_order]
    fpr_avh = [p3["suites"][k]["detectors"]["Mondrian_AVH_Align_25Hz"]["fpr_at_alpha05"] for k, _ in suite_order]
    fpr_avad = [p3["suites"][k]["detectors"]["Official_AVAD"]["fpr_at_alpha05"] for k, _ in suite_order]
    fpr_dem = [p3["suites"][k]["detectors"]["Official_DeMamba_Cal95"]["fpr_at_alpha05"] for k, _ in suite_order]

    style_ax(ax2, "y")
    ax2.axhspan(0, 5.0, color="#DCFCE7", alpha=0.45, zorder=0)

    w6 = 0.212
    q1 = ax2.bar(xs6 - 1.5 * w6, fpr_dem, w6, color=C_DEM, edgecolor="#1E293B", lw=0.40, alpha=0.86, label="DeMamba*", zorder=3)
    q2 = ax2.bar(xs6 - 0.5 * w6, fpr_avad, w6, color=C_AVAD, edgecolor="#1E293B", lw=0.40, alpha=0.86, label="AVAD", zorder=3)
    q3 = ax2.bar(xs6 + 0.5 * w6, fpr_avh, w6, color=C_AVH, edgecolor="#1E293B", lw=0.40, alpha=0.88, label="AVH-Align", zorder=3)
    q4 = ax2.bar(xs6 + 1.5 * w6, fpr_ours, w6, color=C_OURS, edgecolor="#0F172A", lw=0.48, label="M-CTF (Ours)", zorder=4)

    ax2.text(xs6[-1] - 0.5 * w6, 0.85, "0.00", fontsize=3.25, fontweight="bold",
             color="#C2410C", ha="center", va="bottom", zorder=6)
    ax2.text(xs6[-1] + 1.5 * w6 + 0.025, 0.85, "0.00", fontsize=3.35, fontweight="bold",
             color=C_OURS, ha="center", va="bottom", zorder=6)

    ax2.axhline(5.0, color=C_NLL, linestyle="--", linewidth=0.90, zorder=5)
    ax2.text(3.50, 6.6, r"$\alpha = 5\%$", fontsize=5.9, color=C_NLL, fontweight="bold",
             ha="center", va="bottom", zorder=6)

    ax2.set_xticks(xs6)
    ax2.set_xticklabels([lbl for _, lbl in suite_order], fontsize=6.1)
    ax2.set_xlim(-0.55, 5.55)
    ax2.set_ylabel(r"Authentic FPR (%) ($\downarrow$)", fontsize=7.6)
    ax2.set_ylim(0, 42)
    ax2.set_yticks([0, 10, 20, 30, 40])
    ax2.set_title("(b) Authentic FPR on Held-Out Benchmarks", fontweight="bold", fontsize=8.2, pad=4.5)

    pos1 = ax1.get_position()
    pos2 = ax2.get_position()
    cx = 0.5 * (pos1.x0 + pos1.x1)

    leg1 = fig.legend(
        [p3_bar, p2, p1], ["DeMamba*", "ReStraV-OC21D", "M-CTF (Ours)"],
        loc="lower center", bbox_to_anchor=(cx, pos1.y1 + 0.062), ncol=3,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=1.0,
        fontsize=5.95, borderpad=0.25, columnspacing=0.52, handlelength=1.02, handletextpad=0.28,
    )
    style_pill_legend(leg1)

    leg2 = fig.legend(
        [q1, q2, q3, q4], ["DeMamba*", "AVAD", "AVH-Align", "M-CTF (Ours)"],
        loc="lower center", bbox_to_anchor=(cx, pos2.y1 + 0.062), ncol=4,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=1.0,
        fontsize=5.85, borderpad=0.25, columnspacing=0.48, handlelength=0.95, handletextpad=0.25,
    )
    style_pill_legend(leg2)

    save_both(fig, "fig4_boundary_audit")


# -----------------------------------------------------------------------------
# FIGURE 6 (fig5_appendix_diagnostics.pdf): Appendix Diagnostics
# -----------------------------------------------------------------------------
def build_fig5(sa: dict, t23: dict) -> None:
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 8.1, "axes.titlesize": 8.4,
        "xtick.labelsize": 7.1, "ytick.labelsize": 7.2,
        "legend.fontsize": 6.0,
        "axes.linewidth": 0.75, "grid.linewidth": 0.45,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    })

    C_OURS = "#1D4ED8"
    C_COARSE = "#0F766E"
    C_FINE = "#1D4ED8"
    C_MOND = "#7C3AED"
    C_POOL = "#EA580C"
    C_SRC = "#64748B"
    C_RED = "#DC2626"

    fig = plt.figure(figsize=(6.75, 2.08))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.03, 1.08, 0.97],
        wspace=0.29, left=0.064, right=0.992, bottom=0.20, top=0.745,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    # Panel (a)
    style_ax(ax_a, "both")
    dit_sa = sa["stepA1_t21_exact_48_12_36_and_cluster_ci"]["Ditto"]["per_cfg"]
    w_keys = ["0.5", "1.0", "2.0", "4.0", "7.0", "12.0"]
    w_vals = np.array([float(k) for k in w_keys])

    c_er = np.array([dit_sa[k]["decomp_b1_12"]["E_real_per_dim"] for k in w_keys])
    f_er = np.array([dit_sa[k]["decomp_b2_36"]["E_real_per_dim"] for k in w_keys])

    c_tot = np.array([dit_sa[k]["decomp_b1_12"]["E_tot_per_dim"] for k in w_keys]) / c_er
    c_var = np.array([dit_sa[k]["decomp_b1_12"]["sigma_cond_sq"] for k in w_keys]) / c_er
    f_tot = np.array([dit_sa[k]["decomp_b2_36"]["E_tot_per_dim"] for k in w_keys]) / f_er
    f_var = np.array([dit_sa[k]["decomp_b2_36"]["sigma_cond_sq"] for k in w_keys]) / f_er

    ax_a.axhline(1.0, color="#334155", linestyle=":", linewidth=0.95, zorder=1)
    ax_a.fill_between(w_vals, f_var, 1.0, color="#DBEAFE", alpha=0.35, edgecolor="none", zorder=0)

    tr_12 = ax_a.transData + ScaledTranslation(-1.7 / 72.0, 0.0, fig.dpi_scale_trans)
    tr_36 = ax_a.transData + ScaledTranslation(+1.7 / 72.0, 0.0, fig.dpi_scale_trans)

    la1, = ax_a.plot(w_vals, c_tot, "-s", color=C_COARSE, markersize=3.4,
                     markeredgecolor="#FFFFFF", markeredgewidth=0.5, linewidth=1.35, transform=tr_12, zorder=4)
    la2, = ax_a.plot(w_vals, f_tot, "-o", color=C_FINE, markersize=3.6,
                     markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.55, transform=tr_36, zorder=5)
    la3, = ax_a.plot(w_vals, c_var, "--s", color=C_COARSE, markersize=3.1,
                     markerfacecolor="#FFFFFF", markeredgecolor=C_COARSE, markeredgewidth=0.85,
                     linewidth=1.15, alpha=0.90, transform=tr_12, zorder=3)
    la4, = ax_a.plot(w_vals, f_var, "--o", color=C_FINE, markersize=3.2,
                     markerfacecolor="#FFFFFF", markeredgecolor=C_FINE, markeredgewidth=0.90,
                     linewidth=1.25, transform=tr_36, zorder=4)

    ax_a.annotate(r"Drift cancels ($\mathcal{E}_w/d \approx 1$)",
                  xy=(7.0, f_tot[4]), xycoords=tr_36,
                  xytext=(1.85, 1.045), textcoords="data",
                  fontsize=5.5, color="#1E3A8A", style="italic", ha="center", va="bottom",
                  arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=0.6, shrinkA=0, shrinkB=3.0),
                  zorder=6)
    ax_a.annotate(r"Fine $\sigma_w^2 = 0.48$",
                  xy=(4.0, f_var[3]), xycoords=tr_36,
                  xytext=(1.55, 0.415), textcoords="data",
                  fontsize=5.6, color=C_FINE, fontweight="bold", ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_FINE, lw=0.6, shrinkA=0, shrinkB=3.2),
                  zorder=6)

    ax_a.set_xscale("log", base=2)
    ax_a.minorticks_off()
    ax_a.set_xticks(w_vals)
    ax_a.set_xticklabels(w_keys)
    ax_a.set_xlim(0.40, 14.8)
    ax_a.set_ylim(0.36, 1.15)
    ax_a.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel(r"Guidance Scale $w$ ($\log_2\!$ scale)")
    ax_a.set_ylabel("Subspace Energy / Variance")
    ax_a.set_title("(a) Coarse (12D) vs. Fine (36D)", fontweight="bold", pad=5.0)

    # Panel (b)
    style_ax(ax_b, "y")
    g_keys = ["B1_Open_Faceless", "B2_Wild_Scene_Face", "B3_Studio_Portrait_Med",
              "B4_Portrait_TightCrop", "B5_Multilingual_Humo"]
    g_lbls = ["Open", "Wild-Face", "Studio", "Tight", "Multiling."]

    c1 = [t23["partA_4way_calibration_benchmark"]["C1_Stratified_3Stratum"]["conditional_5stratum_fprs"][k] for k in g_keys]
    c2 = [t23["partA_4way_calibration_benchmark"]["C2_SingleSource_RLCP_1D"]["conditional_5stratum_fprs"][k] for k in g_keys]
    c3 = [sa["stepA3_t23_persource_msrlcp_and_cluster_sympan"]["C3b_PerSource_MS_RLCP_1D"]["conditional_5stratum_fprs"][k] for k in g_keys]
    c4 = [t23["partA_4way_calibration_benchmark"]["C4_SourceHetero_Loc2D"]["conditional_5stratum_fprs"][k] for k in g_keys]

    ax_b.axhspan(0, 5.0, color="#DCFCE7", alpha=0.45, zorder=0)
    xg = np.arange(len(g_keys))
    bw = 0.195

    b_m = ax_b.bar(xg - 1.5 * bw, c1, bw, color=C_MOND, alpha=0.86, edgecolor="#1E293B", lw=0.40, zorder=3)
    b_p = ax_b.bar(xg - 0.5 * bw, c2, bw, color=C_POOL, alpha=0.86, edgecolor="#1E293B", lw=0.40, zorder=3)
    b_s = ax_b.bar(xg + 0.5 * bw, c3, bw, color=C_SRC, alpha=0.88, edgecolor="#1E293B", lw=0.40, zorder=3)
    b_o = ax_b.bar(xg + 1.5 * bw, c4, bw, color=C_OURS, edgecolor="#0F172A", lw=0.48, zorder=4)

    ax_b.text(xg[1] - 1.5 * bw - 0.015, c1[1] + 0.45, f"{c1[1]:.2f}", fontsize=4.80, fontweight="bold",
              color="#5B21B6", ha="center", va="bottom", zorder=6)
    ax_b.text(xg[1] - 0.5 * bw + 0.115, c2[1] + 0.45, f"{c2[1]:.2f}", fontsize=4.75, fontweight="bold",
              color="#C2410C", ha="center", va="bottom", zorder=6)
    ax_b.text(xg[1] + 1.5 * bw + 0.03, c4[1] + 0.45, f"{c4[1]:.2f}", fontsize=4.90, fontweight="bold",
              color=C_OURS, ha="center", va="bottom", zorder=6)

    zero_cols = [C_MOND, "#C2410C", "#475569", C_OURS]
    offsets = [-1.5 * bw, -0.5 * bw, +0.5 * bw, +1.5 * bw]
    for g_i in range(len(g_keys)):
        for m_i, arr in enumerate([c1, c2, c3, c4]):
            if arr[g_i] == 0.0:
                ax_b.text(xg[g_i] + offsets[m_i], 0.35, "0", fontsize=4.6, fontweight="bold",
                          color=zero_cols[m_i], ha="center", va="bottom", zorder=6)

    ax_b.axhline(5.0, color=C_RED, linestyle="--", linewidth=0.90, zorder=5)
    ax_b.text(3.02, 5.55, r"$\alpha = 5\%$", fontsize=5.8, color=C_RED, fontweight="bold",
              ha="center", va="bottom", zorder=6)

    ax_b.set_xticks(xg)
    ax_b.set_xticklabels(g_lbls, fontsize=6.35)
    ax_b.set_xlim(-0.54, 4.54)
    ax_b.set_ylim(0, 19.2)
    ax_b.set_yticks([0, 5, 10, 15])
    ax_b.set_xlabel("Authentic Framing Group")
    ax_b.set_ylabel(r"Conditional FPR (%) ($\downarrow$)")
    ax_b.set_title("(b) 5-Group Framing Validity", fontweight="bold", pad=5.0)

    # Panel (c)
    style_ax(ax_c, "both")
    xs_f = np.linspace(0.0, 10.0, 500)
    pdf_596 = beta_dist.pdf(xs_f / 100.0, 29, 568) / 100.0
    pdf_80 = beta_dist.pdf(xs_f / 100.0, 4, 77) / 100.0

    ax_c.fill_between(xs_f, 0, pdf_596, color="#DBEAFE", alpha=0.55, zorder=2)
    lc1, = ax_c.plot(xs_f, pdf_596, "-", color=C_OURS, linewidth=1.6, zorder=4)
    lc2, = ax_c.plot(xs_f, pdf_80, "--", color="#64748B", linewidth=1.20, zorder=3)

    ax_c.axvline(5.0, color=C_RED, linestyle="--", linewidth=0.90, zorder=5)
    ax_c.text(5.22, 0.465, r"$\alpha = 5\%$", fontsize=5.7, color=C_RED, fontweight="bold",
              ha="left", va="center", zorder=6)

    y_4s_max = float(beta_dist.pdf(0.0375, 29, 568) / 100.0)
    ax_c.plot([3.75], [y_4s_max], marker="o", markersize=3.8, color=C_OURS,
              markeredgecolor="#FFFFFF", markeredgewidth=0.55, zorder=6)
    ax_c.annotate("4 s Max\n(3.75%)", xy=(3.75, y_4s_max), xytext=(2.05, 0.31),
                  fontsize=5.2, color=C_OURS, fontweight="bold", ha="center", va="center",
                  linespacing=0.95,
                  arrowprops=dict(arrowstyle="->", color=C_OURS, lw=0.6, shrinkA=0, shrinkB=2.5),
                  zorder=6)

    y_8s_mean = float(beta_dist.pdf(0.0491, 4, 77) / 100.0)
    ax_c.plot([4.91], [y_8s_mean], marker="s", markersize=3.6, color="#334155",
              markeredgecolor="#FFFFFF", markeredgewidth=0.55, zorder=6)
    ax_c.annotate("8 s Mean\n(4.91%)", xy=(4.91, y_8s_mean), xytext=(7.80, 0.24),
                  fontsize=5.2, color="#334155", fontweight="bold", ha="center", va="center",
                  linespacing=0.95,
                  arrowprops=dict(arrowstyle="->", color="#334155", lw=0.6, shrinkA=0, shrinkB=2.5),
                  zorder=6)

    ax_c.set_xlim(0.5, 9.8)
    ax_c.set_ylim(0, 0.52)
    ax_c.set_xticks([1, 3, 5, 7, 9])
    ax_c.set_yticks([0.0, 0.2, 0.4])
    ax_c.set_xlabel("Anytime Stream FPR (%)")
    ax_c.set_ylabel("Calibration Density")
    ax_c.set_title("(c) Sequential FPR Concentration", fontweight="bold", pad=5.0)

    leg_y = 0.852
    leg_kw = dict(
        loc="lower center", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        framealpha=1.0, fontsize=5.75, borderpad=0.26, handletextpad=0.24,
    )
    for ax_cur, handles, labels, ncol, cspace, hlen in [
        (ax_a, [la1, la2, la3, la4],
         [r"12D $\mathcal{E}_w/d$", r"36D $\mathcal{E}_w/d$", r"12D $\sigma_w^2$", r"36D $\sigma_w^2$"],
         4, 0.34, 1.02),
        (ax_b, [b_m, b_p, b_s, b_o],
         ["Mondrian", "Pooled 1D", "Source 1D", "2D (Ours)"],
         4, 0.44, 0.90),
        (ax_c, [lc1, lc2],
         [r"$4\,\mathrm{s}\ \mathrm{Beta}(29,568)$", r"$8\,\mathrm{s}\ \mathrm{Beta}(4,77)$"],
         2, 0.48, 1.15),
    ]:
        pos = ax_cur.get_position()
        cx = 0.5 * (pos.x0 + pos.x1)
        leg = fig.legend(handles, labels, bbox_to_anchor=(cx, leg_y), ncol=ncol,
                         columnspacing=cspace, handlelength=hlen, **leg_kw)
        style_pill_legend(leg)

    save_both(fig, "fig5_appendix_diagnostics", dpi=320)


def main() -> None:
    g1 = json.loads((SCRATCH / "phase1_5_final_gate1_report.json").read_text())
    sa = json.loads((SCRATCH / "phase2_stepA_postlock_diagnostics_report.json").read_text())
    t22 = json.loads((SCRATCH / "phase2_t22_streaming_report.json").read_text())
    t23 = json.loads((SCRATCH / "phase2_t23_calibration_and_sympan_report.json").read_text())
    p3 = json.loads((SCRATCH / "phase3_singlepass_blind_evaluation_report.json").read_text())

    build_fig2(sa)
    build_fig3_and_fig4(g1, sa, t22, p3)
    build_fig5(sa, t23)


if __name__ == "__main__":
    main()

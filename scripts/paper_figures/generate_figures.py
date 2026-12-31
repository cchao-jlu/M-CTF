#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate M-CTF v5 empirical & diagnostic vector figures from locked JSON reports.

Produces vector PDFs in `results/figures/` and 300-DPI PNG previews in `assets/`:
  - `fig2_cfg_mechanism.pdf`         (Figure 3: variance-drift decomposition & CFG sweeps)
  - `fig5_appendix_diagnostics.pdf`  (Figure 4: coarse/fine subspaces, 2D framing, Beta law)
  - `fig3_streaming_and_scaling.pdf` (Figure 5: finite-horizon Excess Order streaming)
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "results" / "figures"
ASSET_PNG_DIR = REPO_ROOT / "assets"
P1_DATA_DIR = REPO_ROOT / "results" / "unified_mctf_p1"
V5_STEP3A_JSON = REPO_ROOT / "results" / "mctf_v5" / "probe_v5_step3a_report.json"

FIG_DIR.mkdir(parents=True, exist_ok=True)
ASSET_PNG_DIR.mkdir(parents=True, exist_ok=True)


def beta_pdf(x: np.ndarray | float, a: float, b: float) -> np.ndarray | float:
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x_arr)
    m = (x_arr > 0.0) & (x_arr < 1.0)
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    out[m] = np.exp(log_norm + (a - 1.0) * np.log(x_arr[m]) + (b - 1.0) * np.log(1.0 - x_arr[m]))
    return float(out) if np.ndim(x) == 0 else out


def save_pdf_and_png(fig: plt.Figure, stem: str) -> None:
    out_pdf = FIG_DIR / f"{stem}.pdf"
    out_png = ASSET_PNG_DIR / f"{stem}.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    pdffonts = shutil.which("pdffonts")
    if pdffonts:
        fonts = subprocess.check_output([pdffonts, str(out_pdf)], text=True)
        assert "Type 3" not in fonts, f"Type-3 font detected in {out_pdf}!\n{fonts}"
    print(f"Saved {out_pdf} and {out_png}")


def style_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#1E293B")
    ax.spines["bottom"].set_color("#1E293B")
    ax.grid(axis=grid_axis, linestyle=":", color="#CBD5E1", alpha=0.75, zorder=0)
    ax.set_axisbelow(True)


def style_pill_legend(leg: mpl.legend.Legend) -> None:
    leg.get_frame().set_linewidth(0.65)
    leg.get_frame().set_boxstyle("round,pad=0.24,rounding_size=0.35")


def build_fig2_cfg_v5() -> None:
    sa = json.loads((P1_DATA_DIR / "phase2_stepA_postlock_diagnostics_report.json").read_text(encoding="utf-8"))
    d0 = json.loads((P1_DATA_DIR / "phase2_d0_independent_sweep_report.json").read_text(encoding="utf-8"))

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

    fig = plt.figure(figsize=(6.75, 2.04))
    gs = gridspec.GridSpec(
        1, 4, figure=fig,
        width_ratios=[1.06, 0.13, 1.00, 1.00],
        wspace=0.12, left=0.068, right=0.992, bottom=0.205, top=0.742,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[2])
    ax_c = fig.add_subplot(gs[3], sharey=ax_b)

    d0_c = d0["rows"]["corrected"]
    wan_sa = sa["stepA1_t21_exact_48_12_36_and_cluster_ci"]["Wan22_MF"]["per_cfg"]

    w_d_keys = ["0.5", "1.0", "2.0", "4.0", "7.0", "12.0"]
    w_d_vals = np.array([float(k) for k in w_d_keys])
    w_w_keys = ["1.0", "2.0", "4.0", "7.5", "12.0"]
    w_w_vals = np.array([float(k) for k in w_w_keys])

    style_ax(ax_a, "both")
    e_real = np.ones_like(w_d_vals)
    sig2 = np.array([d0_c[c]["energy"]["all"]["variance_normalized"] for c in w_d_keys])
    mu2 = np.array([d0_c[c]["energy"]["all"]["drift_normalized"] for c in w_d_keys])
    e_tot = np.array([d0_c[c]["energy"]["all"]["energy_normalized"] for c in w_d_keys])

    ax_a.fill_between(w_d_vals, e_tot, e_real, where=(e_tot <= e_real), interpolate=True,
                      color="#DBEAFE", alpha=0.65, edgecolor="none", zorder=1)
    h_auth, = ax_a.plot(w_d_vals, e_real, "--", color="#334155", linewidth=1.1, label="Authentic", zorder=2)
    h_tot, = ax_a.plot(w_d_vals, e_tot, "-o", color="#0F172A", markersize=3.7,
                       markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.55,
                       label=r"Total $\mathcal{E}_w/\mathcal{E}_{\mathrm{real}}$", zorder=5)
    h_var, = ax_a.plot(w_d_vals, sig2, "-s", color="#15803D", markersize=3.4,
                       markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.35,
                       label=r"Var. $\sigma_w^2$", zorder=4)
    h_drf, = ax_a.plot(w_d_vals, mu2, "-^", color="#C2410C", markersize=3.7,
                       markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.35,
                       label=r"Drift $B_w$", zorder=3)

    ax_a.plot([1.36], [0.942], marker="o", markersize=1.8, color="#1E40AF", zorder=6)
    ax_a.annotate(
        r"$\Delta\mathcal{E}(w) < 0$",
        xy=(1.36, 0.942), xytext=(1.60, 0.765), fontsize=6.2, color="#1E40AF",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="-", color="#1E40AF", lw=0.72, shrinkA=1.5, shrinkB=0.5),
        zorder=7,
    )
    ax_a.set_xscale("log", base=2)
    ax_a.minorticks_off()
    ax_a.set_xticks(w_d_vals)
    ax_a.set_xticklabels(w_d_keys)
    ax_a.set_xlim(0.41, 14.5)
    ax_a.set_ylim(0.00, 1.13)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel(r"Guidance Scale $w$ ($\log_2\!$ scale)")
    ax_a.set_ylabel(r"Normalized Energy ($\mathcal{E}_w/\mathcal{E}_{\mathrm{real}}$)")
    ax_a.set_title("(a) Energy Decomposition", fontweight="bold", pad=5.0)

    specs = [
        ("H1", "head1_causal_only", r"Temporal Flow ($\mathcal{F}_{\mathrm{innov}}$)", "#1D4ED8", "-", "o", 3.9, 1.70, False, 8, +1.2),
        ("absWH", "two_sided_typicality_all", "2-Sided 1-Step Energy", "#7C3AED", "-.", "D", 3.15, 1.30, True, 7, -1.6),
        ("E", "one_sided_energy_all", "1-Sided 1-Step Energy", "#B45309", "-", "^", 3.55, 1.28, False, 5, -0.8),
        ("NLL", "one_sided_nll", "1-Sided Flow NLL", "#DC2626", "--", "v", 3.55, 1.25, False, 4, +1.2),
    ]

    for ax_i, (w_vals, w_keys, title_s) in enumerate([
        (w_d_vals, w_d_keys, "(b) Ditto Guidance Sweep"),
        (w_w_vals, w_w_keys, r"(c) Wan 2.2 ($\Delta\mathcal{E}\approx 0$ for $w\leq 7.5$)"),
    ]):
        ax = ax_b if ax_i == 0 else ax_c
        style_ax(ax, "both")
        ax.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.88, zorder=1)
        if ax_i == 0:
            ax.text(0.46, 44.5, "Chance (50%)", fontsize=5.9, color="#64748B",
                    ha="left", va="top", style="italic",
                    bbox=dict(boxstyle="square,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
                    zorder=2)

        for d0_k, sa_k, lbl, col, ls, mk, ms, lw, hollow, zo, dx_pt in specs:
            if ax_i == 0:
                v = np.array([float(d0_c[k]["metrics"][d0_k]["auc"]) for k in w_keys])
            else:
                v = np.array([float(wan_sa[k]["cluster_pooled_auroc"][sa_k]["auroc"]) for k in w_keys])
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
        right_pad = 1.30 if ax_i == 1 else 1.22
        ax.set_xlim(w_vals[0] * 0.82, w_vals[-1] * right_pad)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel(r"Guidance Scale $w$ ($\log_2\!$ scale)")
        ax.set_title(title_s, fontweight="bold", pad=5.0)

    ax_b.set_ylabel(r"Detection AUROC (%) ($\uparrow$)")
    plt.setp(ax_c.get_yticklabels(), visible=False)

    leg_y = 0.852
    leg_kw = dict(
        loc="lower center", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        framealpha=1.0, fontsize=6.35, borderpad=0.28, handlelength=1.48, handletextpad=0.32,
    )
    leg_a = fig.legend(
        [h_auth, h_tot, h_var, h_drf],
        ["Authentic", r"Total $\mathcal{E}_w/\mathcal{E}_{\mathrm{real}}$", r"Var. $\sigma_w^2$", r"Drift $B_w$"],
        bbox_to_anchor=(0.236, leg_y), ncol=4, columnspacing=0.68, **leg_kw,
    )
    style_pill_legend(leg_a)

    det_handles = [
        Line2D([0], [0], color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=ms - 0.2,
               markerfacecolor=("#FFFFFF" if hollow else col),
               markeredgecolor=(col if hollow else "#FFFFFF"),
               markeredgewidth=(0.95 if hollow else 0.55))
        for _, _, _, col, ls, mk, ms, lw, hollow, _, _ in specs
    ]
    det_labels = [lbl for _, _, lbl, *_ in specs]
    leg_bc = fig.legend(det_handles, det_labels, bbox_to_anchor=(0.735, leg_y),
                        ncol=len(specs), columnspacing=0.62, **leg_kw)
    style_pill_legend(leg_bc)

    save_pdf_and_png(fig, "fig2_cfg_mechanism")


def build_fig3_streaming_v5() -> None:
    j3a = json.loads(V5_STEP3A_JSON.read_text(encoding="utf-8"))
    st_bench = j3a["streaming_theorem42_v5_primary"]["benchmarks_under_dstr596"]

    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 8.4, "axes.titlesize": 8.8,
        "xtick.labelsize": 7.7, "ytick.labelsize": 7.7,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.78, "grid.linewidth": 0.48,
        "xtick.major.width": 0.68, "ytick.major.width": 0.68,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    })

    C_OURS = "#1D4ED8"
    C_NLL = "#DC2626"
    C_SLATE = "#64748B"

    fig = plt.figure(figsize=(6.20, 1.82))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.0, 1.10],
        wspace=0.23, left=0.078, right=0.992, bottom=0.22, top=0.735,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    style_ax(ax_a, "both")
    t_steps = ["0.8s", "1.6s", "2.4s", "3.2s", "4.0s"]
    xt = np.array([0.8, 1.6, 2.4, 3.2, 4.0])

    ex_echo = [st_bench["MAVOS_EchoMimic_TPR"]["Excess_Order"]["cum_by_checkpoint_pct"][k] for k in t_steps]
    gl_echo = [st_bench["MAVOS_EchoMimic_TPR"]["Global_Order"]["cum_by_checkpoint_pct"][k] for k in t_steps]
    ex_mvad = [st_bench["MVAD_Fake1116_TPR"]["Excess_Order"]["cum_by_checkpoint_pct"][k] for k in t_steps]
    ex_mav = [st_bench["MAVOS_Fake700_TPR"]["Excess_Order"]["cum_by_checkpoint_pct"][k] for k in t_steps]
    gl_mav = [st_bench["MAVOS_Fake700_TPR"]["Global_Order"]["cum_by_checkpoint_pct"][k] for k in t_steps]

    ha1, = ax_a.plot(xt, ex_echo, "-o", color="#1D4ED8", markersize=4.1,
                     markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.65, zorder=6)
    ha2, = ax_a.plot(xt, ex_mvad, "-s", color="#0F766E", markersize=3.8,
                     markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.50, zorder=5)
    ha3, = ax_a.plot(xt, ex_mav, "-^", color="#7C3AED", markersize=4.0,
                     markeredgecolor="#FFFFFF", markeredgewidth=0.55, linewidth=1.50, zorder=5)
    ha4, = ax_a.plot(xt, gl_echo, "--o", color="#64748B", markersize=3.2,
                     markerfacecolor="#FFFFFF", markeredgecolor="#64748B", markeredgewidth=0.85,
                     linewidth=1.15, zorder=3)
    ax_a.plot(xt, gl_mav, "--^", color="#94A3B8", markersize=3.2,
              markerfacecolor="#FFFFFF", markeredgecolor="#94A3B8", markeredgewidth=0.80,
              linewidth=1.05, zorder=2)

    ax_a.annotate("Global Order\non portraits", xy=(3.2, gl_mav[3]), xytext=(2.55, 6.2),
                  fontsize=6.6, color="#475569", style="italic", ha="center", va="bottom",
                  arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.65, shrinkA=0, shrinkB=2.5),
                  zorder=6)

    ax_a.set_xticks(xt)
    ax_a.set_xticklabels([f"{v:.1f}" for v in xt])
    ax_a.set_xlabel(r"Streaming Horizon $t$ (s)")
    ax_a.set_ylabel(r"Cumulative TPR (%) ($\uparrow$)")
    ax_a.set_ylim(-0.8, 25.0)
    ax_a.set_yticks([0, 5, 10, 15, 20, 25])
    ax_a.set_xlim(0.55, 4.25)
    ax_a.set_title("(a) Cumulative Recall Across Checkpoints", fontweight="bold", pad=5.0)

    style_ax(ax_b, "y")
    cohorts = ["UGC", "TalkVid", "MAVOS", "VGGSound", "S3-500"]
    r_naive = [
        st_bench["MVAD_Real500_FPR"]["Naive_Repeated"]["rate_4s_pct"],
        st_bench["TalkVid300_FPR"]["Naive_Repeated"]["rate_4s_pct"],
        st_bench["MAVOS_Real300_FPR"]["Naive_Repeated"]["rate_4s_pct"],
        st_bench["VGGSound400_FPR"]["Naive_Repeated"]["rate_4s_pct"],
        14.60,
    ]
    r_glob = [
        st_bench["MVAD_Real500_FPR"]["Global_Order"]["rate_4s_pct"],
        st_bench["TalkVid300_FPR"]["Global_Order"]["rate_4s_pct"],
        st_bench["MAVOS_Real300_FPR"]["Global_Order"]["rate_4s_pct"],
        st_bench["VGGSound400_FPR"]["Global_Order"]["rate_4s_pct"],
        4.00,
    ]
    r_exc = [
        st_bench["MVAD_Real500_FPR"]["Excess_Order"]["rate_4s_pct"],
        st_bench["TalkVid300_FPR"]["Excess_Order"]["rate_4s_pct"],
        st_bench["MAVOS_Real300_FPR"]["Excess_Order"]["rate_4s_pct"],
        st_bench["VGGSound400_FPR"]["Excess_Order"]["rate_4s_pct"],
        3.80,
    ]

    ax_b.axhspan(0, 5.0, color="#DCFCE7", alpha=0.45, zorder=0)
    xb = np.arange(len(cohorts))
    bw = 0.245
    b1 = ax_b.bar(xb - bw, r_naive, bw, color=C_NLL, alpha=0.86, edgecolor="#1E293B", linewidth=0.45, zorder=3)
    b2 = ax_b.bar(xb, r_glob, bw, color=C_SLATE, alpha=0.88, edgecolor="#1E293B", linewidth=0.45, zorder=3)
    b3 = ax_b.bar(xb + bw, r_exc, bw, color=C_OURS, edgecolor="#0F172A", linewidth=0.50, zorder=4)

    ax_b.axvline(3.50, color="#94A3B8", linestyle=":", linewidth=0.95, zorder=1)
    ax_b.text(4.00, 17.1, "Indep. Cal.", fontsize=6.7, color="#334155", style="italic", ha="center", va="top", zorder=5)

    ax_b.axhline(5.0, color=C_NLL, linestyle="--", linewidth=0.95, zorder=5)
    ax_b.text(1.05, 5.45, r"$\alpha = 5\%$", fontsize=7.2, color=C_NLL, fontweight="bold", ha="center", va="bottom", zorder=6)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cohorts, fontsize=7.4)
    ax_b.set_xlim(-0.52, 4.54)
    ax_b.set_xlabel("Authentic Stream Cohort")
    ax_b.set_ylabel(r"Within-4 s FPR (%) ($\downarrow$)")
    ax_b.set_ylim(0, 17.6)
    ax_b.set_yticks([0, 5, 10, 15])
    ax_b.set_title("(b) Family-Wise 4 s False Alarms", fontweight="bold", pad=5.0)

    leg_y = 0.855
    leg_kw = dict(
        loc="lower center", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        framealpha=1.0, fontsize=7.0, borderpad=0.28, handletextpad=0.32,
    )
    for ax_cur, handles, labels, ncol, cspace, hlen in [
        (ax_a, [ha1, ha2, ha3, ha4], ["EchoMimic", "MVAD", "MAVOS-DD", "Global (dashed)"], 4, 0.55, 1.30),
        (ax_b, [b1, b2, b3], ["Naive Offline", "Global Order", "Excess Order (Ours)"], 3, 0.62, 1.12),
    ]:
        pos = ax_cur.get_position()
        cx = 0.5 * (pos.x0 + pos.x1)
        leg = fig.legend(handles, labels, bbox_to_anchor=(cx, leg_y), ncol=ncol,
                         columnspacing=cspace, handlelength=hlen, **leg_kw)
        style_pill_legend(leg)

    save_pdf_and_png(fig, "fig3_streaming_and_scaling")


def build_fig5_appendix_v5() -> None:
    d0 = json.loads((P1_DATA_DIR / "phase2_d0_independent_sweep_report.json").read_text(encoding="utf-8"))
    j3a = json.loads(V5_STEP3A_JSON.read_text(encoding="utf-8"))
    rows_map = {r["name"]: r for r in j3a["main_locked_matrix"]}

    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 8.1, "axes.titlesize": 8.4,
        "xtick.labelsize": 7.1, "ytick.labelsize": 7.2,
        "legend.fontsize": 6.1,
        "axes.linewidth": 0.75, "grid.linewidth": 0.45,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    })

    C_OURS = "#1D4ED8"
    C_COARSE = "#0F766E"
    C_FINE = "#1D4ED8"
    C_1D = "#EA580C"
    C_RED = "#DC2626"

    fig = plt.figure(figsize=(6.75, 2.06))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.03, 1.08, 0.97],
        wspace=0.29, left=0.064, right=0.992, bottom=0.205, top=0.745,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    style_ax(ax_a, "both")
    d0_c = d0["rows"]["corrected"]
    w_keys = ["0.5", "1.0", "2.0", "4.0", "7.0", "12.0"]
    w_vals = np.array([float(k) for k in w_keys])
    c_tot = np.array([d0_c[k]["energy"]["b1"]["energy_normalized"] for k in w_keys])
    c_var = np.array([d0_c[k]["energy"]["b1"]["variance_normalized"] for k in w_keys])
    f_tot = np.array([d0_c[k]["energy"]["b2"]["energy_normalized"] for k in w_keys])
    f_var = np.array([d0_c[k]["energy"]["b2"]["variance_normalized"] for k in w_keys])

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
                     linewidth=1.25, alpha=0.90, transform=tr_36, zorder=4)

    ax_a.annotate(r"Fine $\sigma_w^2 = 0.53$",
                  xy=(4.0, f_var[3]), xycoords=tr_36, xytext=(1.55, 0.435), textcoords="data",
                  fontsize=5.8, color=C_FINE, fontweight="bold", ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_FINE, lw=0.6, shrinkA=0, shrinkB=3.2), zorder=6)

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

    style_ax(ax_b, "y")
    g_keys = ["B1_Open_Faceless", "B2_Wild_Scene_Face", "B3_Studio_Portrait_Med",
              "B4_Portrait_TightCrop", "B5_Multilingual_Humo"]
    g_lbls = ["Open", "Wild-Face", "Studio", "Tight", "Multiling."]
    f_1d = [rows_map["v5_SameIn_1D_ScaleOnly"]["Framing5_All"][k] for k in g_keys]
    f_2d = [rows_map["v5_Primary_Pure30_Branch2D_Cauchy3W"]["Framing5_All"][k] for k in g_keys]

    ax_b.axhspan(0, 5.0, color="#DCFCE7", alpha=0.45, zorder=0)
    xg = np.arange(len(g_keys))
    bw = 0.28
    b_1d = ax_b.bar(xg - 0.5 * bw, f_1d, bw, color=C_1D, alpha=0.88, edgecolor="#1E293B", lw=0.45, zorder=3)
    b_2d = ax_b.bar(xg + 0.5 * bw, f_2d, bw, color=C_OURS, edgecolor="#0F172A", lw=0.48, zorder=4)

    ax_b.text(xg[1] - 0.5 * bw, f_1d[1] + 0.35, f"{f_1d[1]:.2f}%", fontsize=5.6, fontweight="bold",
              color="#C2410C", ha="center", va="bottom", zorder=6)
    ax_b.text(xg[1] + 0.5 * bw + 0.06, f_2d[1] + 0.35, f"{f_2d[1]:.2f}%", fontsize=5.6, fontweight="bold",
              color=C_OURS, ha="center", va="bottom", zorder=6)

    ax_b.axhline(5.0, color=C_RED, linestyle="--", linewidth=0.90, zorder=5)
    ax_b.text(3.3, 5.35, r"$\alpha = 5\%$", fontsize=5.9, color=C_RED, fontweight="bold", ha="center", va="bottom", zorder=6)

    ax_b.set_xticks(xg)
    ax_b.set_xticklabels(g_lbls, fontsize=6.45)
    ax_b.set_xlim(-0.54, 4.54)
    ax_b.set_ylim(0, 11.2)
    ax_b.set_yticks([0, 2.5, 5.0, 7.5, 10.0])
    ax_b.set_xlabel("Authentic Framing Stratum")
    ax_b.set_ylabel(r"Conditional FPR (%) ($\downarrow$)")
    ax_b.set_title("(b) 1D Scale vs. 2D Framing Validity", fontweight="bold", pad=5.0)

    style_ax(ax_c, "both")
    xs_f = np.linspace(0.0, 10.0, 500)
    pdf_596 = beta_pdf(xs_f / 100.0, 29, 568) / 100.0
    pdf_499 = beta_pdf(xs_f / 100.0, 25, 475) / 100.0

    ax_c.fill_between(xs_f, 0, pdf_596, color="#DBEAFE", alpha=0.55, zorder=2)
    lc1, = ax_c.plot(xs_f, pdf_596, "-", color=C_OURS, linewidth=1.6, zorder=4)
    lc2, = ax_c.plot(xs_f, pdf_499, "--", color="#334155", linewidth=1.25, zorder=3)

    ax_c.axvline(5.0, color=C_RED, linestyle="--", linewidth=0.90, zorder=5)
    ax_c.text(5.22, 0.465, r"$\alpha = 5\%$", fontsize=5.8, color=C_RED, fontweight="bold", ha="left", va="center", zorder=6)

    y_s3 = float(beta_pdf(0.0380, 25, 475) / 100.0)
    ax_c.plot([3.80], [y_s3], marker="o", markersize=3.9, color=C_OURS,
              markeredgecolor="#FFFFFF", markeredgewidth=0.55, zorder=6)
    ax_c.annotate("S3-500\n(3.80%)", xy=(3.80, y_s3), xytext=(2.05, 0.31),
                  fontsize=5.5, color=C_OURS, fontweight="bold", ha="center", va="center",
                  linespacing=0.95,
                  arrowprops=dict(arrowstyle="->", color=C_OURS, lw=0.6, shrinkA=0, shrinkB=2.5), zorder=6)

    ax_c.set_xlim(0.5, 9.8)
    ax_c.set_ylim(0, 0.52)
    ax_c.set_xticks([1, 3, 5, 7, 9])
    ax_c.set_yticks([0.0, 0.2, 0.4])
    ax_c.set_xlabel("Finite-Horizon Stream FPR (%)")
    ax_c.set_ylabel("Calibration Density")
    ax_c.set_title("(c) Split-CP FPR Concentration", fontweight="bold", pad=5.0)

    leg_y = 0.852
    leg_kw = dict(
        loc="lower center", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        framealpha=1.0, fontsize=5.85, borderpad=0.26, handletextpad=0.26,
    )
    for ax_cur, handles, labels, ncol, cspace, hlen in [
        (ax_a, [la1, la2, la3, la4],
         [r"12D $\mathcal{E}_w/d$", r"36D $\mathcal{E}_w/d$", r"12D $\sigma_w^2$", r"36D $\sigma_w^2$"],
         4, 0.34, 1.02),
        (ax_b, [b_1d, b_2d],
         [r"1D Scale ($\lambda_{\mathrm{ctx}}{=}0$)", "2D Framing (Ours)"],
         2, 0.70, 1.15),
        (ax_c, [lc1, lc2],
         [r"$\mathcal{D}_{\mathrm{out}}\ \mathrm{Beta}(29,568)$", r"$\mathrm{S3}\ \mathrm{Beta}(25,475)$"],
         2, 0.50, 1.15),
    ]:
        pos = ax_cur.get_position()
        cx = 0.5 * (pos.x0 + pos.x1)
        leg = fig.legend(handles, labels, bbox_to_anchor=(cx, leg_y), ncol=ncol,
                         columnspacing=cspace, handlelength=hlen, **leg_kw)
        style_pill_legend(leg)

    save_pdf_and_png(fig, "fig5_appendix_diagnostics")


if __name__ == "__main__":
    build_fig2_cfg_v5()
    build_fig3_streaming_v5()
    build_fig5_appendix_v5()
    print("ALL M-CTF V5 EMPIRICAL & DIAGNOSTIC FIGURES GENERATED.")

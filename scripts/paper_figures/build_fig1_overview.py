#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build minimalist frameless M-CTF v5 Figure 2 (results/figures/fig1_overview.pdf).

Self-contained vector PDF + 300-DPI PNG preview generator using repository-local
assets in `scripts/fig1_assets/`:
  1. Three causal innovation flows -> whitened u_t -> signed lags D_{1,2} & 1/3-step energy
  2. Closed-form cross-modal Schur residuals -> Principal cosine/gap & Orthogonal Mahalanobis
  3. Parameter-free tail penalties -> Source-weighted p_O & 2D-localized (p_F, p_T) -> Gated Cauchy -> S_m
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.font_manager import fontManager
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MP
import matplotlib.patheffects as pe
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = REPO_ROOT / "scripts" / "fig1_assets"
OUT_PDF = REPO_ROOT / "results" / "figures" / "fig1_overview.pdf"
OUT_PNG = REPO_ROOT / "assets" / "fig1_overview.png"

for fp in sorted(ASSET_DIR.glob("Lato-*.ttf")):
    fontManager.addfont(str(fp))

sans = "Lato" if any(ASSET_DIR.glob("Lato-*.ttf")) else "DejaVu Sans"
sans_semi = "Lato Semibold" if (ASSET_DIR / "Lato-Semibold.ttf").exists() else sans
ser = "STIXGeneral"

mpl.rcParams.update({
    "font.family": sans,
    "font.size": 8,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "lines.solid_capstyle": "round",
    "lines.dash_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "axes.unicode_minus": True,
})

ink = "#101114"
slate = "#404247"
time_color, schur_color = "#334E70", "#9A6045"


def mix(c: str, x: float, b: str = "white") -> np.ndarray:
    return np.array(to_rgb(c)) * x + np.array(to_rgb(b)) * (1.0 - x)


def build_minimal_v5_overview() -> None:
    clip = json.loads((ASSET_DIR / "speaker.json").read_text(encoding="utf-8"))
    W, H = 486, 145
    f = plt.figure(figsize=(W / 72, H / 72))
    a = f.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
    a.set_axis_off()

    def t(x, y, s, sz=7.5, c=ink, b=False, ha="center", family=None, rot=0, z=12, style="normal", halo=0):
        obj = a.text(
            x, y, s, ha=ha, va="center", fontsize=sz, fontfamily=family or sans,
            fontweight="bold" if b else "normal", fontstyle=style, rotation=rot,
            color=c, zorder=z, linespacing=1.04,
        )
        if halo:
            obj.set_path_effects([pe.withStroke(linewidth=halo, foreground="white")])
        return obj

    def line(x, y, x2, y2, c=ink, lw=0.65, ls="-", z=2, alpha=1):
        a.plot([x, x2], [y, y2], c=c, lw=lw, ls=ls, zorder=z, alpha=alpha)

    def seg(xy, c=ink, lw=0.65, ls="-", z=2):
        a.plot(*np.array(xy).T, lw=lw, color=c, ls=ls, zorder=z)

    def rect(x, y, w, h, c, edge="none", lw=0.4, z=1, alpha=1):
        a.add_patch(Rectangle((x, y), w, h, fc=c, ec=edge, lw=lw, zorder=z, alpha=alpha))

    def poly(xy, c, edge="none", lw=0.55, z=1, alpha=1):
        a.add_patch(Polygon(xy, fc=c, ec=edge, lw=lw, joinstyle="round", zorder=z, alpha=alpha))

    def dot(x, y, c, r=1.5, ec="none", lw=0.5, z=7):
        a.add_patch(Circle((x, y), r, fc=c, ec=ec, lw=lw, zorder=z))

    def path(pts, c=ink, lw=0.65, fc="none", z=3, alpha=1, ls="-"):
        pat = MP(pts, [MP.MOVETO] + [MP.CURVE4] * (len(pts) - 1))
        a.add_patch(PathPatch(pat, edgecolor=c, facecolor=fc, lw=lw, capstyle="round", zorder=z, alpha=alpha, ls=ls))

    def arrow(x, y, X, Y, c=slate, lw=0.75, head=3.4, z=5, ls="-"):
        dx, dy = X - x, Y - y
        L = np.hypot(dx, dy)
        u, v = dx / L, dy / L
        tx, ty = X - head * u, Y - head * v
        line(x, y, tx + u * 0.6, ty + v * 0.6, c, lw, ls, z)
        poly([(X, Y), (tx + v * head * 0.5, ty - u * head * 0.5), (tx - v * head * 0.5, ty + u * head * 0.5)], c, z=z + 0.1)

    def cells(x, y, w, h, arr, cmap, lo=0, hi=1, gap=0, z=3):
        arr = np.asarray(arr)
        nr, nc = arr.shape
        gy, gx = np.mgrid[0:nr, 0:nc]
        dx = w / nc
        dy = h / nr
        origin = np.stack((x + gx * dx, y + gy * dy), axis=-1).reshape((-1, 1, 2))
        bounds = origin + np.array([[gap, gap], [dx - gap, gap], [dx - gap, dy - gap], [gap, dy - gap]])
        col = cmap(np.clip((arr - lo) / (hi - lo), 0, 1)).reshape((-1, 4))
        a.add_collection(PolyCollection(
            bounds, facecolors=col, edgecolors="face" if gap <= 0 else "none",
            linewidth=0.14, antialiaseds=False, zorder=z,
        ))

    def colormap(*cols):
        return LinearSegmentedColormap.from_list("series", cols)

    panel = plt.imread(ASSET_DIR / "speaker_waveform_panel.png")
    width = 429.82 / 5.94
    height = width * panel.shape[0] / panel.shape[1]
    target = f.add_axes(((6.09 / 5.94) / W, (H - 123.07 / 5.94 - height) / H, width / W, height / H))
    target.imshow(panel, interpolation="none", aspect="auto")
    target.set_axis_off()

    B, G, K, S = time_color, schur_color, ink, slate
    control = "#636B74"
    mid = 75.6

    def title(x, y, s):
        a.text(x, y, s, fontsize=10.73, color="#0B0C0E", fontfamily=ser, fontweight="bold", va="baseline", ha="center", zorder=12)

    def txt(x, y, word, sz=8.05, c=K, b=False):
        return t(x, y, word, sz, c, b)

    def flow(x, xx, y):
        arrow(x, y, xx, y, S, 0.732, 3.13)

    def ctrl(x, y, end):
        arrow(x, y, x, end, control, 0.605, 2.77, ls=(0, (1.95, 1.55)))

    def minus(x, y, col):
        dot(x, y, "white", 5.9, col, 0.92)
        line(x - 2.6, y, x + 2.6, y, col, 1.0, z=9)

    def branch(x, y, yy, to, r=2.6):
        line(x, y, x, yy + r, S, 0.73)
        path([(x, yy + r), (x, yy + 0.4477 * r), (x + 0.4477 * r, yy), (x + r, yy)], S, 0.73)
        flow(x + r, to, yy)

    def rqs(x, y, w, h, c, axes):
        X = np.array([0, 0.395, 0.723, 1.0])
        Y = np.array([0, 0.28, 0.87, 1.0])
        D = np.array([0.19, 2.11, 0.98, 0.27])
        left = x - w / 2
        bot = y + h / 2
        if axes:
            seg([(left, bot - h - 0.37), (left, bot), (left + w + 0.4, bot)], "#999EA5", 0.5)
        line(left, bot, left + w, bot - h, mix(c, 0.4), 0.58, (0, (1.4, 1.51)))
        for i in range(3):
            dx = X[i + 1] - X[i]
            dy = Y[i + 1] - Y[i]
            s = dy / dx
            z = np.linspace(0, 1, 70)
            m = z * (1 - z)
            v = Y[i] + dy * (s * z * z + D[i] * m) / (s + (D[i] + D[i + 1] - 2 * s) * m)
            seg(np.c_[left + w * (X[i] + z * dx), bot - h * v], c, 1.07)
        for i in (range(4) if axes else (1, 2)):
            dot(left + w * X[i], bot - h * Y[i], c, 1.06 if axes else 0.94, "white", 0.34)

    title(37.0, 9.55, "Causal input")
    title(192.6, 9.55, "Temporal innovation flows")
    title(387.05, 9.55, "Scene calibration")
    title(192.6, 83.02, "Cross-modal Schur residuals")

    arrow(37, 83.28, 37, 90.96, S, 0.76, 3.13)
    a.add_patch(FancyBboxPatch((1.82, 92.05), 70.35, 17.26, boxstyle="round,pad=0,rounding_size=1.8", fc="white", ec="#A5A9AD", linewidth=0.65, zorder=3))
    txt(37.0, 100.77, "Frozen encoders", 8.23)
    for x, k, tag in [(18.34, "g", "Face gate"), (55.93, "c", "Framing")]:
        arrow(x, 109.69, x, 117.65, S, 0.72, 3.09)
        txt(x, 124.23, tag, 7.66)
        txt(x, 135.16, "$" + k + "_m$", 10.44)

    y = 46.35
    hi = 100.77
    lo = 124.38
    seg([(72.25, hi), (81.18, hi), (81.18, y)], S, 0.735)
    dot(81.18, hi, S, 1.0)
    cx, wh, spx = 147.37, 192.28, 232.46
    txt(101.9, 20.85, r"$Y_t$", 10.5)
    txt((cx + spx) / 2, 20.83, r"Context $H_t$", 8.15)
    for xx, sign, yy in [(cx, -1, 38.77), (spx, 1, 34.17)]:
        seg([(xx, 23.6), (xx, 20.83), ((cx + spx) / 2 + sign * 23.76, 20.83)], control, 0.573)
        ctrl(xx, 23.6, yy)
    ctrl(wh, 26.01, 34.71)
    txt(cx + 8.4, 32.55, r"$\mu_\theta$", 9.31, S)
    flow(81.18, 92.63, y)
    for j in range(3):
        x = 94.62 + 2.93 * j
        yy = y - 8.32 - 0.99 * j
        w_p, dy_p, h_p = 7.64, 2.59, 19.0
        poly([(x, yy), (x + w_p, yy - dy_p), (x + w_p, yy + h_p - dy_p), (x, yy + h_p)], mix(B, 0.085), B, 0.504, 3 + j)
        if j == 2:
            for k, v in enumerate([0.49, 0.28, 0.68, 0.42, 0.56]):
                top = yy + k * h_p / 5
                poly([(x + 0.2, top + 0.27), (x + w_p - 0.2, top - dy_p + 0.42), (x + w_p - 0.2, top - dy_p + 3.53), (x + 0.2, top + 3.4)], mix(B, v), z=6)
    flow(110.12, cx - 6.8, y)
    minus(cx, y, B)
    flow(cx + 6.83, wh - 11.84, y)
    for i in range(6):
        for j in range(i + 1):
            strength = 0.96 if i == j else 0.165 + 0.074 * ((i + 2 * j) % 6)
            rect(wh - 9.51 + j * 3.214, y - 9.5 + i * 3.214, 2.94, 2.94, mix(B, strength))
    flow(wh + 11.87, spx - 12.93, y)
    rqs(spx, y, 21.0, 18.9, B, True)
    for x, s_lbl in [(101.9, "Increment"), (cx, "Center"), (wh, "Whiten"), (spx, "Spline")]:
        txt(x, 65.06, s_lbl, 8.01)

    hx, right = 260.66, 303.25
    flow(spx + 13.0, hx - 1.93, y)
    txt(251.61, 38.95, r"$u_t$", 10.0)
    U = np.asarray(clip["U"])
    D = U[24:40, :12].T
    cmap = colormap("#455F80", "#9BAFC5", "#EEEFEF", "#CBBDB5", "#91694E")
    hh = 17.12
    dx = (right - hx) / D.shape[1]
    cells(hx, y - hh / 2, right - hx, hh, D, cmap, -2.45, 2.45, gap=0.061)
    for length, d, lbl_txt in [(2, -1, r"Signed lags $D_{1,2}$"), (3, 1, "1/3-step energy")]:
        left = right - length * dx
        near = y + d * (hh * 0.5 + 1.04)
        far = near + d * 2.47
        label_y = y + d * 19.25
        center = (left + right) * 0.5
        seg([(left + 0.04, near), (left + 0.04, far), (right - 0.04, far), (right - 0.04, near)], B, 0.69)
        seg([(center, far), (center, label_y), (296.5, label_y)], B, 0.53)
        t(295.0, label_y, lbl_txt, 7.0, K, ha="right")

    line(81.18, hi, 81.18, lo, S, 0.735)
    flow(81.18, 86.2, hi)
    txt(103.0, hi - 8.6, r"$a_m$", 9.4)
    txt(103.0, hi + 0.4, "Predictor", 7.85)
    flow(81.18, 87.65, lo)
    txt(103.0, lo - 0.4, "Target", 7.85)
    txt(103.0, lo + 9.2, r"$b_m$", 9.4)

    mat, sub, res = 130.89, 147.37, 163.46
    flow(118.2, mat - 9.56, hi)
    M_mat = np.array([
        [0.24, 0.37, 0.68, 0.39, 0.45, 0.16],
        [0.39, 0.59, 0.25, 0.45, 0.26, 0.76],
        [0.38, 0.35, 0.82, 0.23, 0.53, 0.71],
        [0.19, 0.67, 0.29, 0.75, 0.49, 0.37],
        [0.61, 0.29, 0.42, 0.58, 0.21, 0.53],
        [0.39, 0.44, 0.64, 0.28, 0.82, 0.47],
    ])
    cells(mat - 7.82, hi - 7.82, 15.64, 15.64, M_mat, colormap("#FBF8F5", G), gap=0.114)
    txt(mat, 114.77, "Ridge", 7.76)
    r = 1.97
    line(mat + 9.44, hi, sub - r, hi, S, 0.703)
    path([(sub - r, hi), (sub - 0.4477 * r, hi), (sub, hi + 0.4477 * r), (sub, hi + r)], S, 0.703)
    arrow(sub, hi + r, sub, lo - 6.76, S, 0.703, 3.0)
    txt(sub + 8.24, 110.01, r"$\hat b_m$", 9.46, S)
    flow(116.66, sub - 6.79, lo)
    minus(sub, lo, mix(G, 0.77, "#212226"))
    flow(sub + 6.75, res - 4.92, lo)
    for j, v in enumerate([0.37, 0.54, 0.3, 0.83, 0.46, 0.68]):
        rect(res - 3.28, lo - 7.03 + j * 2.414, 6.56, 2.125, mix(G, v))
    txt(res, 137.23, r"$r_m$", 9.92)
    split_s = 170.37
    line(res + 4.60, lo, split_s, lo, S, 0.73)
    dot(split_s, lo, S, 0.94)

    def projection(x, y, orthogonal):
        slope = np.deg2rad(12)
        u_vec = np.array([np.cos(slope), -np.sin(slope)])
        n_vec = np.array([u_vec[1], -u_vec[0]])
        center = np.array([x, y + (2.58 if orthogonal else 0.0)])
        v_vec = np.array([1.18, -3.78])
        points = [center + 7.58 * i * u_vec + j * v_vec for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        poly(points, mix(G, 0.041), mix(G, 0.648), 0.502, z=4)
        color = "#73432E"
        if orthogonal:
            side = 2.57
            seg([center + side * n_vec, center + side * (u_vec + n_vec), center + side * u_vec, center], mix(color, 0.86), 0.52, z=5)
            origin, end = center, center + 10.87 * n_vec
        else:
            origin, end = center - 5.94 * u_vec, center + 6.35 * u_vec
        arrow(*origin, *end, color, 0.985, 2.95, z=7)

    def cosine_icon(cx_i, cy_i):
        o = np.array([cx_i - 5.8, cy_i + 4.0])
        arrow(o[0], o[1], cx_i + 6.2, cy_i + 2.2, mix(G, 0.85), 0.92, 2.7, z=6)
        arrow(o[0], o[1], cx_i + 3.4, cy_i - 5.0, "#73432E", 0.92, 2.7, z=6)
        ang = np.linspace(-0.15, -0.78, 24)
        arc = np.c_[o[0] + 5.6 * np.cos(ang), o[1] + 5.6 * np.sin(ang)]
        seg(arc, mix(G, 0.7), 0.65, z=5)

    branch(split_s, lo, hi, 178.40)
    flow(split_s, 178.40, lo)
    for j, (yy, word) in enumerate([(hi, "Principal"), (lo, "Orthogonal")]):
        projection(189.36, yy, j)
        txt(220.88, yy, word, 7.8)
        flow(243.13, 250.05, yy)
        if not j:
            cosine_icon(259.19, yy)
        else:
            for k, clr in zip((1, 0.648, 0.31), (0.61, 0.81, 1.0)):
                a.add_patch(Ellipse((259.19, yy), 14.87 * k, 9.18 * k, angle=-30, facecolor=mix(G, (1.04 - k) * 0.159), edgecolor=mix(G, clr), linewidth=0.644, zorder=5 + clr))
    for yy, label in [(hi, "Cosine & gap"), (lo, "Mahalanobis")]:
        t(268.54, yy, label, 7.81, ha="left")

    tail = 329.49
    split = 357.72

    def elbow(x0, x1, y0, y1):
        d = np.sign(y1 - y0)
        r_e = 2.73
        line(x0, y0, x1 - r_e, y0, S, 0.73)
        path([(x1 - r_e, y0), (x1 - 0.4477 * r_e, y0), (x1, y0 + d * 0.4477 * r_e), (x1, y0 + d * r_e)], S, 0.73)
        arrow(x1, y0 + d * r_e, x1, y1, S, 0.73, 3.0)

    elbow(right + 2.32, tail, y, 59.35)
    elbow(311.5, tail - 9.77, hi, 85.10)
    elbow(313.79, tail + 9.77, lo, 85.10)
    txt(tail, 65.18, "Tail penalties", 7.39, K, True)
    txt(tail, 77.06, r"$h_q(v_q)$", 10.15, K)
    line(tail + 19.55, mid, split, mid, S, 0.738)
    dot(split, mid, S, 1.03)

    def field(x, y_f, local):
        blue = "#3A526C"
        height_f = 14.32
        width_f = 1.0 / np.sqrt(2 * 4.35)

        def kernel(u, v):
            return np.exp(-0.5 * (u * u + v * v) / width_f ** 2) if local else 1.0

        def project(u, v):
            base_y = y_f + (3.09 if local else height_f - 0.2)
            return x + 0.886 * (14.50 * u - 10.25 * v), base_y + 0.777 * (4.80 * u + 6.79 * v) - height_f * kernel(u, v)

        n = 8
        grid = np.linspace(-1, 1, n + 1)
        d_g = 2 / n
        for i, u in enumerate(grid[:-1]):
            for j, v in enumerate(grid[:-1]):
                z = 5 + 2 * (i + j)
                coords = [(u, v), (u + d_g, v), (u + d_g, v + d_g), (u, v + d_g), (u, v)]
                pts = [project((1 - q) * a0 + q * c0, (1 - q) * b0 + q * e0) for ((a0, b0), (c0, e0)) in zip(coords, coords[1:]) for q in np.arange(10) / 10]
                shade = 0.056 + 0.41 * kernel(u + d_g / 2, v + d_g / 2) if local else 0.112
                fill = mix(blue, shade)
                poly(pts, fill, fill, 0.19, z)
                seg(pts + [pts[0]], mix(blue, 0.602), 0.305, z=z + 0.5)
        curve = [project(u, -4.8 * u / 6.79) for u in np.linspace(-1, 1, 151)]
        seg(curve, "white", 1.60, z=69)
        seg(curve, "#915C43", 0.89, z=70)
        if local:
            dot(*project(0, 0), "#915C43", 1.33, "white", 0.4, 72)

    rx = 387.58
    gx = 450.55
    rank_labels = [r"$p_O$", r"$p_F,\,p_T$"]
    for j, regime in enumerate(["Open", "Face"]):
        sy = [40.32, 110.88][j]
        d = 2 * j - 1
        r_b = 3.32
        line(split, mid, split, sy - d * r_b, S, 0.72)
        path([(split, sy - d * r_b), (split, sy - d * r_b * 0.4477), (split + r_b * 0.4477, sy), (split + r_b, sy)], S, 0.72)
        flow(split + r_b, rx - 23.7, sy)
        txt(rx, sy - (18.59 if not j else 19.98), regime, 8.78, K, True)
        field(rx, sy, j)
        txt(rx, sy + (16.68 if not j else 17.67), ("Source-weighted" if not j else r"Local weights at $c_m$"), 7.55)
        x = rx + 24.19
        txt(x + (5.8 if not j else 8.8), sy + d * 8.4, rank_labels[j], 9.4)
        e = gx - 14.18
        yy = mid + d * 4.35
        line(x, sy, x + 3.63, sy, S, 0.73)
        path([(x + 3.63, sy), (x + 14.75, sy), (e - 14.78, yy), (e - 4.14, yy)], S, 0.743)
        flow(e - 4.14, e, yy)

    txt(gx, mid - 25.18, r"$g_m$", 10.49)
    ctrl(gx, mid - 19.56, mid - 10.56)
    t(gx, mid - 0.22, "Gated\nCauchy", 8.05, K, family=sans_semi)
    arrow(gx + 14.0, mid, 470.52, mid, S, 0.751, 3.11)
    txt(478.53, mid + 0.34, r"$S_m$", 10.99)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT_PDF, metadata={"CreationDate": None, "Creator": "Matplotlib"})
    f.savefig(OUT_PNG, dpi=300)
    plt.close(f)

    pdffonts = shutil.which("pdffonts")
    if pdffonts:
        fonts = subprocess.check_output([pdffonts, str(OUT_PDF)], text=True)
        assert "Type 3" not in fonts, f"Type-3 font detected!\n{fonts}"
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build_minimal_v5_overview()

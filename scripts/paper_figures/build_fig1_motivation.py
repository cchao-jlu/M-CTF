#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build Figure 1 (Conditional Density Landscape vs. Prefix Typicality) for M-CTF.

Self-contained hybrid 3D polar-mesh Phong-shaded density surface + pure-vector SVG/PDF generator:
- Exact ray-surface visibility culling on 3D elevation rings (zero back-arc bleed)
- Dual color + shape + hatch encoding for grayscale & colorblind readability
- Pure-vector 3D Prefix drift directional trajectory with floor projection
- Exact 1:1 ICML single-column width (312 CSS px = 234 pt = 3.25 in), 0 Type-3 fonts
"""

from __future__ import annotations

import base64
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "results" / "figures"
PREV_DIR = REPO_ROOT / "assets"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

SANS = "'Helvetica Neue', Arial, sans-serif"

C_TEAL = "#14486B"
C_TEAL_MID = "#1B5E8A"
C_TEAL_LT = "#86BEE0"
C_CORAL = "#C8372D"
C_CORAL_DOT = "#D64033"
C_NAVY = "#13294B"
C_INK = "#111827"

SVG_DEFS = """
<defs>
  <marker id="mkNavy" viewBox="0 0 10 10" refX="8.0" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto-start-reverse">
    <path d="M 0.6 1.8 L 8.8 5 L 0.6 8.2 L 2.5 5 Z" fill="#13294B"/>
  </marker>
  <marker id="mkNavyArc" viewBox="0 0 10 10" refX="7.8" refY="5" markerWidth="4.6" markerHeight="4.6" orient="auto">
    <path d="M 0.5 1.5 L 8.8 5 L 0.5 8.5 L 2.5 5 Z" fill="#13294B"/>
  </marker>
  <marker id="mkCoral" viewBox="0 0 10 10" refX="8.0" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto-start-reverse">
    <path d="M 0.6 1.8 L 8.8 5 L 0.6 8.2 L 2.5 5 Z" fill="#C8372D"/>
  </marker>
  <marker id="mkTeal" viewBox="0 0 10 10" refX="8.0" refY="5" markerWidth="4.8" markerHeight="4.8" orient="auto-start-reverse">
    <path d="M 0.6 1.8 L 8.8 5 L 0.6 8.2 L 2.5 5 Z" fill="#1B5E8A"/>
  </marker>
  <pattern id="patRejected" width="4.2" height="4.2" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <rect width="4.2" height="4.2" fill="#FADAD7"/>
    <line x1="0" y1="0" x2="0" y2="4.2" stroke="#C8372D" stroke-width="0.95" stroke-opacity="0.55"/>
  </pattern>
</defs>
"""


def _find_chrome() -> str:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError("Chrome/Chromium executable not found for SVG->PDF export.")


def tx(x: float, y: float, s: str, fs: float = 9.5, col: str = C_INK,
       w: int = 400, anc: str = "middle", it: bool = False, fam: str = SANS) -> str:
    st = ' font-style="italic"' if it else ""
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anc}" font-family="{fam}" '
            f'font-size="{fs:.2f}" font-weight="{w}" fill="{col}"{st}>{s}</text>')


def b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def shade_polar_patch(R: np.ndarray, T: np.ndarray, Z: np.ndarray,
                      base_rgb: np.ndarray, alpha_grid: np.ndarray) -> np.ndarray:
    X = R * np.cos(T)
    Y = R * np.sin(T)
    nx = X * Z * 1.45
    ny = Y * Z * 1.45
    nz = np.ones_like(Z)
    norm = np.sqrt(nx**2 + ny**2 + nz**2)
    nx, ny, nz = nx / norm, ny / norm, nz / norm

    l1 = np.array([-0.52, -0.46, 0.72])
    l1 /= np.linalg.norm(l1)
    l2 = np.array([0.55, 0.35, 0.75])
    l2 /= np.linalg.norm(l2)
    v = np.array([0.62, -0.64, 0.45])
    v /= np.linalg.norm(v)
    h1 = l1 + v
    h1 /= np.linalg.norm(h1)

    diff1 = np.clip(nx * l1[0] + ny * l1[1] + nz * l1[2], 0.0, 1.0)
    diff2 = np.clip(nx * l2[0] + ny * l2[1] + nz * l2[2], 0.0, 1.0)
    spec = np.power(np.clip(nx * h1[0] + ny * h1[1] + nz * h1[2], 0.0, 1.0), 18.0)

    light = 0.52 + 0.44 * diff1 + 0.16 * diff2
    rgba = np.zeros(Z.shape + (4,))
    for c in range(3):
        rgba[:, :, c] = np.clip(base_rgb[c] * light + 0.24 * spec, 0.0, 1.0)
    rgba[:, :, 3] = alpha_grid
    return rgba


def visible_ring_segments(
    r: float,
    z_lift: float,
    elev: float,
    azim: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    box_aspect: tuple[float, float, float],
    r_occlude_max: float = 1.46,
    n_pts: int = 360,
    z_eps: float = 0.008,
) -> list[np.ndarray]:
    """Exact ray-surface visibility culling for horizontal rings on z = exp(-0.5 r^2) + z_lift."""
    el = math.radians(elev)
    az = math.radians(azim)
    vx_b = math.cos(el) * math.cos(az)
    vy_b = math.cos(el) * math.sin(az)
    vz_b = math.sin(el)

    Lx = xlim[1] - xlim[0]
    Ly = ylim[1] - ylim[0]
    Lz = zlim[1] - zlim[0]

    dx = vx_b * Lx / box_aspect[0]
    dy = vy_b * Ly / box_aspect[1]
    dz = vz_b * Lz / box_aspect[2]

    th = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    z0 = math.exp(-0.5 * r**2) + z_lift + z_eps

    t_steps = np.linspace(0.008, 1.25, 240)[:, None]
    x0 = r * np.cos(th)[None, :]
    y0 = r * np.sin(th)[None, :]

    rx = x0 + t_steps * dx
    ry = y0 + t_steps * dy
    rz = z0 + t_steps * dz
    rr = np.sqrt(rx**2 + ry**2)
    z_surf = np.exp(-0.5 * rr**2) + z_lift

    occluded = np.any((rr <= r_occlude_max) & (rz < z_surf - 0.004), axis=0)
    vis = ~occluded

    if np.all(vis):
        return [np.linspace(0.0, 2.0 * np.pi, n_pts + 1)]
    if not np.any(vis):
        return []

    first_false = int(np.argmin(vis))
    vis_r = np.roll(vis, -first_false)
    th_r = np.roll(th, -first_false)
    th_unwrapped = np.unwrap(th_r)

    segs: list[np.ndarray] = []
    in_seg = False
    start = 0
    for i, v in enumerate(vis_r):
        if v and not in_seg:
            start = i
            in_seg = True
        elif not v and in_seg:
            segs.append(th_unwrapped[start:i])
            in_seg = False
    if in_seg:
        segs.append(th_unwrapped[start:])
    return segs


def render_mountain(
    out_path: Path,
    mode: str,
    figsize: tuple[float, float] = (2.05, 2.15),
    elev: float = 26.0,
    azim: float = -46.0,
    z_floor: float = -0.68,
    lim_floor: float = 2.22,
) -> dict[str, object]:
    dpi_hi = 720
    fig = plt.figure(figsize=figsize, dpi=dpi_hi)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d")
    ax.patch.set_alpha(0.0)
    ax.set_axis_off()
    ax.computed_zorder = False

    r_in, r_out, r_max = 0.70, 1.44, 2.02
    z_hi = math.exp(-0.5 * r_in**2)
    z_lo = math.exp(-0.5 * r_out**2)
    z_lift = 0.18

    xlim = (-lim_floor * 0.96, lim_floor * 0.96)
    ylim = (-lim_floor * 0.96, lim_floor * 0.96)
    zlim = (z_floor - 0.04, 1.15 + z_lift)
    box_aspect = (1.0, 1.0, 0.80)

    nt = 180
    th_1d = np.linspace(0, 2 * np.pi, nt)

    # Isometric floor + projected topographic zones
    fx = np.array([[-lim_floor, lim_floor], [-lim_floor, lim_floor]])
    fy = np.array([[-lim_floor, -lim_floor], [lim_floor, lim_floor]])
    ax.plot_surface(fx, fy, np.full_like(fx, z_floor - 0.008),
                    color="#F1F5F9", alpha=0.92, shade=False, linewidth=0, antialiased=False, zorder=1)
    bx = [-lim_floor, lim_floor, lim_floor, -lim_floor, -lim_floor]
    by = [-lim_floor, -lim_floor, lim_floor, lim_floor, -lim_floor]
    ax.plot(bx, by, [z_floor] * 5, color="#94A3B8", lw=0.85, zorder=2)

    if mode == "onesided":
        rr = np.linspace(0, r_out, 24)
        TT, RR = np.meshgrid(th_1d, rr)
        ax.plot_surface(RR * np.cos(TT), RR * np.sin(TT), np.full_like(RR, z_floor + 0.002),
                        color="#B8DDF5", alpha=0.88, shade=False, linewidth=0, antialiased=False, zorder=2)
        ax.plot(r_out * np.cos(th_1d), r_out * np.sin(th_1d), z_floor + 0.006,
                color="#1B5E8A", lw=1.05, ls="--", zorder=3)
    else:
        rr_s = np.linspace(r_in, r_out, 20)
        TT, RR = np.meshgrid(th_1d, rr_s)
        ax.plot_surface(RR * np.cos(TT), RR * np.sin(TT), np.full_like(RR, z_floor + 0.002),
                        color="#A8D5F2", alpha=0.90, shade=False, linewidth=0, antialiased=False, zorder=2)
        rr_c = np.linspace(0, r_in, 14)
        TTc, RRc = np.meshgrid(th_1d, rr_c)
        ax.plot_surface(RRc * np.cos(TTc), RRc * np.sin(TTc), np.full_like(RRc, z_floor + 0.003),
                        color="#F6BDB7", alpha=0.92, shade=False, linewidth=0, antialiased=False, zorder=2)
        ax.plot(r_out * np.cos(th_1d), r_out * np.sin(th_1d), z_floor + 0.006,
                color="#1B5E8A", lw=1.05, ls="--", zorder=3)
        ax.plot(r_in * np.cos(th_1d), r_in * np.sin(th_1d), z_floor + 0.007,
                color="#B91C1C", lw=1.12, ls="--", zorder=3)

    for rc in (1.76, 2.06):
        ax.plot(rc * np.cos(th_1d), rc * np.sin(th_1d), z_floor + 0.004,
                color="#CBD5E1", lw=0.52, zorder=2)

    def add_polar_zone(r0: float, r1: float, nr: int, base_rgb: np.ndarray,
                       a0: float, a1: float, zo: int) -> None:
        r_1d = np.linspace(r0, r1, nr)
        TT, RR = np.meshgrid(th_1d, r_1d)
        ZZ_raw = np.exp(-0.5 * RR**2)
        AA = np.linspace(a0, a1, nr)[:, None] * np.ones((1, nt))
        fc = shade_polar_patch(RR, TT, ZZ_raw, base_rgb, AA)
        fc_quad = 0.25 * (fc[:-1, :-1] + fc[1:, :-1] + fc[:-1, 1:] + fc[1:, 1:])
        ax.plot_surface(
            RR * np.cos(TT), RR * np.sin(TT), ZZ_raw + z_lift,
            facecolors=fc_quad, rstride=1, cstride=1,
            linewidth=0.0, edgecolor="none", antialiased=False, shade=False, zorder=zo,
        )

    add_polar_zone(r_out, r_max, 22, np.array([0.82, 0.89, 0.95]), 0.44, 0.03, zo=5)
    add_polar_zone(r_in, r_out, 32, np.array([0.27, 0.61, 0.83]), 0.94, 0.88, zo=6)
    if mode == "onesided":
        add_polar_zone(0.0, r_in, 24, np.array([0.20, 0.53, 0.78]), 0.97, 0.94, zo=7)
    else:
        add_polar_zone(0.0, r_in, 24, np.array([0.86, 0.30, 0.26]), 0.97, 0.94, zo=7)

    for seg in visible_ring_segments(r_out, z_lift, elev, azim, xlim, ylim, zlim, box_aspect, r_occlude_max=r_out - 0.02):
        ax.plot(r_out * np.cos(seg), r_out * np.sin(seg), z_lo + z_lift + 0.008,
                color="#13294B", lw=1.30, ls="--", zorder=9)

    r_mid = 1.08
    for seg in visible_ring_segments(r_mid, z_lift, elev, azim, xlim, ylim, zlim, box_aspect, r_occlude_max=r_mid - 0.02):
        ax.plot(r_mid * np.cos(seg), r_mid * np.sin(seg), math.exp(-0.5 * r_mid**2) + z_lift + 0.006,
                color="#FFFFFF", alpha=0.58, lw=0.72, zorder=8)

    if mode != "onesided":
        for seg in visible_ring_segments(r_in, z_lift, elev, azim, xlim, ylim, zlim, box_aspect, r_occlude_max=r_in - 0.02):
            ax.plot(r_in * np.cos(seg), r_in * np.sin(seg), z_hi + z_lift + 0.010,
                    color="#7F1D1D", lw=1.35, ls="-", zorder=10)

    def add_sample(px: float, py: float, col: str, sz: float, marker: str = "o",
                   drop: bool = False, drop_col: str | None = None, lw_edge: float = 0.95) -> None:
        pz = math.exp(-0.5 * (px**2 + py**2)) + z_lift + 0.026
        if drop:
            dc = drop_col or col
            ax.plot([px, px], [py, py], [z_floor + 0.012, pz - 0.015],
                    color=dc, lw=0.78, ls=":", alpha=0.80, zorder=4)
            ax.scatter([px], [py], [z_floor + 0.014], s=sz * 0.56, c=col, marker=marker,
                       edgecolors="#FFFFFF", linewidths=0.45, alpha=0.92, zorder=4)
        ax.scatter([px], [py], [pz], s=sz, c=col, marker=marker,
                   edgecolors="#FFFFFF", linewidths=lw_edge, zorder=14)

    for ad in (-104, -50, 4):
        ar = math.radians(ad)
        add_sample(1.08 * math.cos(ar), 1.08 * math.sin(ar), C_TEAL, sz=29, marker="o", drop=False)

    p_cfg = (-0.23, -0.22)
    p_jav = (0.24, 0.16)
    add_sample(*p_cfg, C_CORAL_DOT, sz=32, marker="D", drop=True, lw_edge=0.90)
    add_sample(*p_jav, C_CORAL_DOT, sz=32, marker="D", drop=True, lw_edge=0.90)

    drift_pts_3d: list[tuple[float, float, float]] = []
    if mode == "mctf":
        t_arc = np.linspace(0.0, 1.0, 64)
        ax_x = p_jav[0] + 1.05 * t_arc
        ax_y = p_jav[1] + 1.24 * t_arc - 0.16 * np.sin(np.pi * t_arc)
        ax_z = np.exp(-0.5 * (ax_x**2 + ax_y**2)) + z_lift + 0.026 + 0.36 * np.sin(np.pi * t_arc)
        drift_pts_3d = [(float(ax_x[i]), float(ax_y[i]), float(ax_z[i])) for i in range(len(t_arc))]
        add_sample(float(ax_x[-1]), float(ax_y[-1]), C_CORAL_DOT, sz=30, marker="D",
                   drop=True, drop_col=C_NAVY, lw_edge=0.90)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect(box_aspect)

    fig.canvas.draw()
    fig_w_px, fig_h_px = fig.canvas.get_width_height()

    def proj_uv(x3: float, y3: float, z3: float) -> tuple[float, float]:
        x2, y2, _ = proj3d.proj_transform(x3, y3, z3, ax.get_proj())
        xd, yd = ax.transData.transform((x2, y2))
        return (float(xd / fig_w_px), float(1.0 - yd / fig_h_px))

    ar_slope = math.radians(-128)
    landmarks: dict[str, object] = {
        "summit": proj_uv(0.0, 0.0, 1.02 + z_lift),
        "shell_rim_l": proj_uv(r_out * math.cos(ar_slope), r_out * math.sin(ar_slope), z_lo + z_lift),
        "drift_uv": [proj_uv(*p) for p in drift_pts_3d],
    }

    raw_hi = out_path.with_suffix(".hi.png")
    fig.savefig(raw_hi, dpi=dpi_hi, transparent=True)
    plt.close(fig)

    im = Image.open(raw_hi)
    im.resize((im.width // 2, im.height // 2), Image.Resampling.LANCZOS).save(out_path)
    raw_hi.unlink(missing_ok=True)
    return landmarks


def build_fig1_motivation() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        p_l = tmp / "raw_onesided.png"
        p_r = tmp / "raw_mctf.png"
        lm_l = render_mountain(p_l, "onesided")
        lm_r = render_mountain(p_r, "mctf")

        W, H = 312, 212
        s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">', SVG_DEFS]

        s.append(tx(76, 12.5, "(a) One-Sided Likelihood", 10.5, C_INK, 700))
        s.append(tx(236, 12.5, "(b) Typicality Flow (M-CTF)", 10.5, C_INK, 700))
        s.append('<line x1="156" y1="20" x2="156" y2="184" stroke="#E2E8F0" stroke-width="0.9"/>')

        ix_l, iy, iw, ih = 1.0, 14.0, 149.0, 156.0
        ix_r = 162.0
        s.append(f'<image href="{b64_png(p_l)}" x="{ix_l}" y="{iy}" width="{iw}" height="{ih}"/>')
        s.append(f'<image href="{b64_png(p_r)}" x="{ix_r}" y="{iy}" width="{iw}" height="{ih}"/>')

        def pt(ix: float, lm: dict[str, object], key: str) -> tuple[float, float]:
            u, v = lm[key]  # type: ignore[misc]
            return (ix + u * iw, iy + v * ih)

        sx_l, sy_l = pt(ix_l, lm_l, "summit")
        sr_x, sr_y = pt(ix_l, lm_l, "shell_rim_l")

        s.append(tx(30, 30, "Weak CFG &", 8.8, C_CORAL, 700))
        s.append(tx(30, 40.5, "Joint AV", 8.8, C_CORAL, 700))
        s.append(f'<path d="M 56,36 Q {sx_l-12:.1f},38 {sx_l-7:.1f},{sy_l-4.5:.1f}" '
                 f'fill="none" stroke="{C_CORAL}" stroke-width="1.05" marker-end="url(#mkCoral)"/>')

        s.append(tx(132, 30, "Core", 8.9, C_CORAL, 700))
        s.append(tx(132, 40.5, "accepted", 8.8, C_CORAL, 400, it=True))
        s.append(f'<path d="M 111,38 Q {sx_l+14:.1f},40 {sx_l+7:.1f},{sy_l-3.5:.1f}" '
                 f'fill="none" stroke="{C_CORAL}" stroke-width="1.0" marker-end="url(#mkCoral)"/>')

        s.append(tx(2.5, 72.5, "Authentic", 8.4, C_TEAL_MID, 700, "start"))
        s.append(tx(2.5, 82.5, "shell", 8.4, C_TEAL_MID, 400, "start", it=True))
        s.append(f'<path d="M 24.5,81.0 Q 33.5,81.2 {sr_x-3.2:.1f},{sr_y+1.2:.1f}" '
                 f'fill="none" stroke="{C_TEAL_MID}" stroke-width="1.0" marker-end="url(#mkTeal)"/>')

        s.append(tx(76, 182.5, "Inverts on over-typical peak", 9.1, C_CORAL, 400, it=True))

        sx_r, sy_r = pt(ix_r, lm_r, "summit")
        drift_uv = lm_r["drift_uv"]  # type: ignore[assignment]
        drift_px = [(ix_r + u * iw, iy + v * ih) for (u, v) in drift_uv]  # type: ignore[union-attr]

        arc_pts = drift_px[3:-5]
        d_cmd = f"M {arc_pts[0][0]:.2f},{arc_pts[0][1]:.2f} " + " ".join(
            f"L {px:.2f},{py:.2f}" for (px, py) in arc_pts[1:]
        )
        s.append(f'<path d="{d_cmd}" fill="none" stroke="#FFFFFF" stroke-width="2.9" stroke-linecap="round" opacity="0.72"/>')
        s.append(f'<path d="{d_cmd}" fill="none" stroke="{C_NAVY}" stroke-width="1.65" stroke-linecap="round" marker-end="url(#mkNavyArc)"/>')

        s.append(tx(190, 30, "Core", 8.9, C_CORAL, 700))
        s.append(tx(190, 40.5, "rejected", 8.8, C_CORAL, 400, it=True))
        s.append(f'<path d="M 213,37 Q {sx_r-11:.1f},39 {sx_r-7:.1f},{sy_r-4.5:.1f}" '
                 f'fill="none" stroke="{C_CORAL}" stroke-width="1.05" marker-end="url(#mkCoral)"/>')

        dm_x, dm_y = drift_px[30]
        s.append(tx(292, 46, "Prefix", 8.9, C_NAVY, 700))
        s.append(tx(292, 56.5, "drift", 8.9, C_NAVY, 700, it=True))
        s.append(f'<path d="M 277,55 Q {dm_x+12:.1f},{dm_y-10:.1f} {dm_x+5.0:.1f},{dm_y-3.5:.1f}" '
                 f'fill="none" stroke="{C_NAVY}" stroke-width="1.0" marker-end="url(#mkNavy)"/>')

        s.append(tx(236, 182.5, "Shell + prefix drift reject core", 9.1, C_NAVY, 400, it=True))

        ly = 203.0
        s.append(f'<circle cx="18.5" cy="{ly-3.0:.1f}" r="3.3" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="0.6"/>')
        s.append(tx(25.5, ly, "Authentic", 9.4, C_INK, 400, "start"))

        dx_c, dy_c, dr = 80.5, ly - 3.0, 3.7
        s.append(f'<polygon points="{dx_c:.1f},{dy_c-dr:.1f} {dx_c+dr:.1f},{dy_c:.1f} {dx_c:.1f},{dy_c+dr:.1f} {dx_c-dr:.1f},{dy_c:.1f}" '
                 f'fill="{C_CORAL_DOT}" stroke="#FFFFFF" stroke-width="0.5"/>')
        s.append(tx(88.0, ly, "Synthetic", 9.4, C_INK, 400, "start"))

        s.append(f'<rect x="142.0" y="{ly-7.0:.1f}" width="11.5" height="8.0" rx="1.5" '
                 f'fill="{C_TEAL_LT}" stroke="{C_TEAL_MID}" stroke-width="0.9"/>')
        s.append(tx(157.5, ly, "Typical shell", 9.4, C_INK, 400, "start"))

        s.append(f'<rect x="224.0" y="{ly-7.0:.1f}" width="11.5" height="8.0" rx="1.5" '
                 f'fill="url(#patRejected)" stroke="{C_CORAL}" stroke-width="0.95" stroke-dasharray="2.4,1.3"/>')
        s.append(tx(239.5, ly, "Rejected core", 9.4, C_INK, 400, "start"))

        s.append("</svg>")

        html_path = tmp / "fig1_motivation.html"
        pdf_path = FIG_DIR / "fig1_motivation.pdf"
        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  @page {{ size: {W}px {H}px; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: #ffffff; }}
  svg {{ display: block; width: {W}px; height: {H}px; }}
</style></head>
<body>{"".join(s)}</body></html>"""
        html_path.write_text(html, encoding="utf-8")

        subprocess.run(
            [_find_chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf_path}", f"file://{html_path}"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if shutil.which("pdffonts"):
            fonts = subprocess.check_output(["pdffonts", str(pdf_path)], text=True)
            assert "Type 3" not in fonts, f"Type-3 font detected in {pdf_path}:\n{fonts}"
        if shutil.which("pdftoppm"):
            subprocess.run(
                ["pdftoppm", "-png", "-r", "420", "-singlefile", str(pdf_path), str(PREV_DIR / "fig1_motivation")],
                check=True,
            )
        print(f"Generated {pdf_path} and {PREV_DIR / 'fig1_motivation.png'}")


if __name__ == "__main__":
    build_fig1_motivation()

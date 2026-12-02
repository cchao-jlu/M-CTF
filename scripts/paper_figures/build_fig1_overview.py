#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build CVPR/ICML-Style Vector Figure 1 for M-CTF (`build_v4_cvpr_fig1.py`).

Refined layout & visual design:
1. Centered monochromatic crimson/rose `Real-Only Calibration` card + clean open-graphic
   `Unified Forensics` 3-card column matching the reference visual grammar.
2. Self-explanatory terminology (`Lip Pose, Vel. & Accel.`, `Multi-Step Drift`,
   `Causal Mask`, `Pan-Invariant: v ∉ c_loc`, proper subscripts V_{≤m}, A_{≤m}, Σ_{≤m}).
3. Generous 38px bottom routing channel (`y = 482..520`) with taller `Context (c_loc, g_face)`
   pill (`y = 490..512`) and thin-space subscript kerning — zero overlaps anywhere.
4. Pure TrueType font stack (Arial / Times New Roman) -> 0 Type-3 fonts.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = REPO_ROOT / "scripts" / "fig1_assets"
FIG_DIR = REPO_ROOT / "results" / "figures"
SCRATCH_DIR = REPO_ROOT / "results" / "unified_mctf_p1"
PREV_DIR = REPO_ROOT / "assets"

SANS = "Arial, Helvetica, 'Times New Roman', Menlo"
SERIF = "'Times New Roman', Georgia, Menlo"


def b64_img(name: str) -> str:
    p = ASSET_DIR / name
    with open(p, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


COMMON_DEFS = """
<defs>
  <marker id="arrDark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#334155"/>
  </marker>
  <marker id="arrBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#2563EB"/>
  </marker>
  <marker id="arrRed" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#DC2626"/>
  </marker>
  <marker id="arrCrimson" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#BE123C"/>
  </marker>
  <marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0D9488"/>
  </marker>
  <marker id="arrPurple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#7C3AED"/>
  </marker>
  <marker id="arrAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#D97706"/>
  </marker>
  <marker id="arrGold" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#92400E"/>
  </marker>
  <filter id="softShadow" x="-6%" y="-6%" width="112%" height="114%">
    <feDropShadow dx="0" dy="1.4" stdDeviation="1.8" flood-color="#0F172A" flood-opacity="0.075"/>
  </filter>
</defs>
"""


def svg_check_badge(cx: float, cy: float, fill: str = "#10B981", stroke: str = "#047857") -> str:
    return f"""
    <g transform="translate({cx},{cy})">
      <circle cx="0" cy="0" r="6.6" fill="{fill}" stroke="{stroke}" stroke-width="1.0"/>
      <polyline points="-3.0,0.2 -0.8,2.5 3.2,-2.2" fill="none" stroke="#FFFFFF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
    </g>"""


def svg_flame(cx: float, cy: float, s: float = 1.0) -> str:
    return f"""
    <g transform="translate({cx},{cy}) scale({s})">
      <path d="M0,-9 C3,-5 7,-2 7,3 C7,7.5 3.8,10 0,10 C-3.8,10 -7,7.5 -7,3 C-7,-0.5 -4.8,-3.5 -3,-5.2 C-3.2,-2.5 -1.5,-1.2 -0.8,-2.5 C-0.2,-4.5 -1.2,-7 0,-9 Z"
            fill="#F97316" stroke="#C2410C" stroke-width="0.9"/>
      <path d="M0.3,-2.5 C2.2,-0.5 3.6,1.5 3.6,4.2 C3.6,6.8 1.9,8.5 0,8.5 C-1.9,8.5 -3.5,6.8 -3.5,4.2 C-3.5,2.0 -2.0,0.2 0.3,-2.5 Z"
            fill="#FDE047"/>
    </g>"""


def svg_snowflake(cx: float, cy: float, s: float = 1.0) -> str:
    arms = []
    for ang in (0, 60, 120):
        arms.append(f"""
        <g transform="rotate({ang})">
          <line x1="0" y1="-8.5" x2="0" y2="8.5" stroke="#0284C7" stroke-width="1.6" stroke-linecap="round"/>
          <polyline points="-2.6,-5.2 0,-7.4 2.6,-5.2" fill="none" stroke="#0284C7" stroke-width="1.3" stroke-linecap="round"/>
          <polyline points="-2.6,5.2 0,7.4 2.6,5.2" fill="none" stroke="#0284C7" stroke-width="1.3" stroke-linecap="round"/>
        </g>""")
    return f'<g transform="translate({cx},{cy}) scale({s})">{"".join(arms)}<circle cx="0" cy="0" r="1.8" fill="#BAE6FD" stroke="#0284C7" stroke-width="1.1"/></g>'


def svg_trapezoid(x: float, y: float, w: float, h: float, fill: str, stroke: str,
                  label1: str, label2: str = "", mode: str = "frozen",
                  font_size: float = 12.0) -> str:
    taper = h * 0.185
    pts = f"{x},{y} {x+w},{y+taper} {x+w},{y+h-taper} {x},{y+h}"
    icon = svg_snowflake(x + 14.5, y + 14.5, 0.78) if mode == "frozen" else (svg_flame(x + 14.5, y + 14.5, 0.78) if mode == "learn" else "")
    cy = y + h / 2
    if label2:
        txt = f"""
        <text x="{x+w/2+5}" y="{cy-2.5}" text-anchor="middle" font-family="{SANS}" font-size="{font_size}" font-weight="700" fill="#0F172A">{label1}</text>
        <text x="{x+w/2+5}" y="{cy+13}" text-anchor="middle" font-family="{SANS}" font-size="{font_size-1.5}" font-weight="700" fill="#334155">{label2}</text>
        """
    else:
        txt = f'<text x="{x+w/2+5}" y="{cy+4.5}" text-anchor="middle" font-family="{SANS}" font-size="{font_size}" font-weight="700" fill="#0F172A">{label1}</text>'
    return f'<g filter="url(#softShadow)"><polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.6" stroke-linejoin="round"/>{icon}{txt}</g>'


def svg_3d_cube(x: float, y: float, sz: float, c_front: str, c_top: str, c_side: str,
                stroke: str = "#FFFFFF", label: str = "", label_dy: float = 14.5) -> str:
    dx, dy = sz * 0.38, sz * 0.30
    fx, fy = x, y + dy
    parts = [
        f'<rect x="{fx}" y="{fy}" width="{sz}" height="{sz}" fill="{c_front}" stroke="{stroke}" stroke-width="1.0"/>',
        f'<polygon points="{fx},{fy} {fx+dx},{y} {fx+sz+dx},{y} {fx+sz},{fy}" fill="{c_top}" stroke="{stroke}" stroke-width="1.0"/>',
        f'<polygon points="{fx+sz},{fy} {fx+sz+dx},{y} {fx+sz+dx},{y+sz} {fx+sz},{fy+sz}" fill="{c_side}" stroke="{stroke}" stroke-width="1.0"/>',
    ]
    for i in (1, 2):
        t = i / 3.0
        parts.append(f'<line x1="{fx+sz*t}" y1="{fy}" x2="{fx+sz*t}" y2="{fy+sz}" stroke="{stroke}" stroke-width="0.8" opacity="0.85"/>')
        parts.append(f'<line x1="{fx}" y1="{fy+sz*t}" x2="{fx+sz}" y2="{fy+sz*t}" stroke="{stroke}" stroke-width="0.8" opacity="0.85"/>')
        parts.append(f'<line x1="{fx+sz*t}" y1="{fy}" x2="{fx+sz*t+dx}" y2="{y}" stroke="{stroke}" stroke-width="0.8" opacity="0.85"/>')
        parts.append(f'<line x1="{fx+dx*t}" y1="{fy-dy*t}" x2="{fx+sz+dx*t}" y2="{fy-dy*t}" stroke="{stroke}" stroke-width="0.8" opacity="0.85"/>')
        parts.append(f'<line x1="{fx+sz}" y1="{fy+sz*t}" x2="{fx+sz+dx}" y2="{y+sz*t}" stroke="{stroke}" stroke-width="0.8" opacity="0.85"/>')
        parts.append(f'<line x1="{fx+sz+dx*t}" y1="{fy-dy*t}" x2="{fx+sz+dx*t}" y2="{fy+sz-dy*t}" stroke="{stroke}" stroke-width="0.8" opacity="0.85"/>')
    parts.append(f'<polygon points="{fx},{fy} {fx+dx},{y} {fx+sz+dx},{y} {fx+sz+dx},{y+sz} {fx+sz},{fy+sz} {fx},{fy+sz}" fill="none" stroke="#334155" stroke-width="1.1" stroke-linejoin="round"/>')
    if label:
        parts.append(f'<text x="{fx+sz/2+dx/3}" y="{fy+sz+label_dy}" text-anchor="middle" font-family="{SERIF}" font-size="12.0" font-weight="700" fill="#1E293B">{label}</text>')
    return "<g>" + "".join(parts) + "</g>"


def svg_token_strip(x: float, y: float, n: int, colors: list, box: float = 14.0, gap: float = 3.5, dots: bool = True) -> str:
    w_tot = n * box + (n - 1) * gap + (18 if dots else 0) + 8
    out = [f'<rect x="{x-4}" y="{y-4}" width="{w_tot}" height="{box+8}" rx="4" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="2.5,2"/>']
    cx = x
    for i in range(n):
        col = colors[i % len(colors)]
        if dots and i == n - 1:
            out.append(f'<text x="{cx+7}" y="{y+box-3}" text-anchor="middle" font-family="{SANS}" font-size="11.5" font-weight="700" fill="#64748B">...</text>')
            cx += 18
        out.append(f'<rect x="{cx}" y="{y}" width="{box}" height="{box}" rx="2.5" fill="{col}" stroke="#1E293B" stroke-width="0.9"/>')
        cx += box + gap
    return "<g>" + "".join(out) + "</g>"


def svg_op_circle(cx: float, cy: float, r: float = 11.5, kind: str = "times", stroke: str = "#1E293B", fill: str = "#FFFFFF") -> str:
    if kind == "times":
        d = r * 0.54
        inner = f'<line x1="{cx-d}" y1="{cy-d}" x2="{cx+d}" y2="{cy+d}" stroke="{stroke}" stroke-width="1.65"/><line x1="{cx-d}" y1="{cy+d}" x2="{cx+d}" y2="{cy-d}" stroke="{stroke}" stroke-width="1.65"/>'
    else:
        d = r * 0.62
        inner = f'<line x1="{cx-d}" y1="{cy}" x2="{cx+d}" y2="{cy}" stroke="{stroke}" stroke-width="1.75"/><line x1="{cx}" y1="{cy-d}" x2="{cx}" y2="{cy+d}" stroke="{stroke}" stroke-width="1.75"/>'
    return f'<g><circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>{inner}</g>'


def svg_img_card(x: float, y: float, w: float, h: float, b64: str, caption: str = "", border: str = "#64748B", cid: str = "c1") -> str:
    clip = f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6"/></clipPath>'
    cap = f'<text x="{x+w/2}" y="{y+h+14}" text-anchor="middle" font-family="{SANS}" font-size="11.2" font-weight="700" fill="#1E293B">{caption}</text>' if caption else ""
    return f"""
    <g>
      {clip}
      <image href="{b64}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>
      <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" stroke="{border}" stroke-width="1.5"/>
      {cap}
    </g>"""


def build_mctf_svg(sa: dict, t22: dict, p3: dict) -> tuple[str, int, int]:
    assets = {
        "scene0": b64_img("scene_clean_f0.png"),
        "scene2": b64_img("scene_clean_f2.png"),
        "port1": b64_img("portrait_f1.png"),
        "mouth": b64_img("mouth_roi.png"),
        "mel": b64_img("mel_spec.png"),
    }

    ditto_05 = sa["stepA1_t21_exact_48_12_36_and_cluster_ci"]["Ditto"]["per_cfg"]["0.5"]["cluster_pooled_auroc"]["unified_mctf_v2"]["auroc"]
    ava_auc = p3["suites"]["Homol_Avatar_Blind_600"]["detectors"]["Unified_MCTF_v2"]["auroc"]
    veo_auc = p3["suites"]["Unseen_T2AV_2026_Blind_300"]["subgroup_breakdown"]["Veo3"]["Unified_MCTF_v2"]
    echo_4s = t22["prefix_max_trajectory_auroc_curves"]["MAVOS_EchoMimic"]["4.0s"]

    W, H = 1420, 566
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        COMMON_DEFS,
    ]

    # =========================================================================
    # 1. LEFT INPUT COLUMN (x = 12..218, y = 12..482)
    # =========================================================================
    s.append('<rect x="12" y="12" width="206" height="470" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>')
    s.append(f'<text x="115" y="35" text-anchor="middle" font-family="{SANS}" font-size="13.2" font-weight="700" fill="#0F172A">Causal Stream (RTF = 0.46×)</text>')

    s.append(svg_img_card(22, 47, 84, 65, assets["scene0"], "", "#94A3B8", "v1_f0"))
    s.append(svg_img_card(36, 57, 84, 65, assets["scene2"], "", "#2563EB", "v1_f2"))
    s.append(svg_img_card(132, 52, 74, 65, assets["port1"], "", "#0D9488", "v1_p1"))
    s.append(f'<text x="74" y="139" text-anchor="middle" font-family="{SANS}" font-size="11.0" font-weight="700" fill="#1E293B">Causal RGB</text>')
    s.append(f'<text x="169" y="139" text-anchor="middle" font-family="{SANS}" font-size="11.0" font-weight="700" fill="#0F766E">Portrait RGB</text>')

    s.append(svg_img_card(25, 156, 180, 61, assets["mel"], "0.4s / 0.8s Causal Audio", "#D97706", "v1_mel"))
    s.append(svg_img_card(54, 249, 122, 80, assets["mouth"], "Online Sim(2) Mouth ROI", "#7C3AED", "v1_mth"))
    for lx, ly in [(88, 288), (142, 288), (115, 279), (115, 300)]:
        s.append(f'<circle cx="{lx}" cy="{ly}" r="3.0" fill="#FACC15" stroke="#B91C1C" stroke-width="1.0"/>')

    # Motion-Invariant 2-D Context Box (y = 360..471)
    s.append('<rect x="22" y="360" width="186" height="111" rx="9" fill="#FEFCE8" stroke="#CA8A04" stroke-width="1.4" stroke-dasharray="5,3"/>')
    s.append(f'<text x="115" y="381" text-anchor="middle" font-family="{SANS}" font-size="12.4" font-weight="700" fill="#854D0E">Motion-Invariant Context</text>')
    s.append(f'<text x="115" y="405" text-anchor="middle" font-family="{SERIF}" font-size="13.0" fill="#0F172A"><tspan font-style="italic" font-weight="700">c</tspan><tspan baseline-shift="sub" font-size="8.2">loc</tspan> = (log FAR, <tspan font-style="italic">u</tspan><tspan baseline-shift="sub" font-size="8.2">ctx</tspan><tspan dx="0.8">)</tspan> ∈ ℝ<tspan baseline-shift="super" font-size="8.8">2</tspan></text>')
    s.append(f'<text x="115" y="428" text-anchor="middle" font-family="{SERIF}" font-size="12.8" fill="#0F172A">Face Gate <tspan font-style="italic" font-weight="700">g</tspan><tspan baseline-shift="sub" font-size="8.2">face</tspan>(<tspan font-style="italic">x</tspan>) ∈ [0, 1]</text>')
    s.append('<rect x="32" y="440" width="166" height="22" rx="11" fill="#FEF08A" stroke="#CA8A04" stroke-width="1.0"/>')
    s.append(f'<text x="115" y="454.5" text-anchor="middle" font-family="{SANS}" font-size="10.4" font-weight="700" fill="#92400E">Pan-Invariant: <tspan font-family="{SERIF}" font-style="italic">v</tspan> ∉ <tspan font-family="{SERIF}" font-style="italic">c</tspan><tspan baseline-shift="sub" font-size="7.5">loc</tspan></text>')

    # =========================================================================
    # 2. TRACK 1 (TOP, y = 12..202): Head 1 — Causal Autoregressive Cholesky-RQS
    # =========================================================================
    s.append('<rect x="248" y="12" width="674" height="190" rx="13" fill="#FFF7ED" stroke="#EA580C" stroke-width="1.5" stroke-dasharray="7,4"/>')
    s.append(f'<text x="265" y="33" font-family="{SANS}" font-size="13.0" font-weight="700" fill="#9A3412">Head 1: Causal Autoregressive Cholesky-RQS Innovation Flows (d = 12 + 36)</text>')

    s.append(svg_trapezoid(264, 44, 124, 54, "#DBEAFE", "#2563EB", "DINOv2-B", "12.5 Hz Visual", "frozen", 11.8))
    s.append(svg_trapezoid(264, 123, 124, 54, "#FEF3C7", "#D97706", "WavLM-B+", "0.4s Causal Audio", "frozen", 11.6))
    s.append('<line x1="388" y1="71" x2="410" y2="71" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arrBlue)"/>')
    s.append('<line x1="388" y1="150" x2="410" y2="150" stroke="#D97706" stroke-width="1.8" marker-end="url(#arrAmber)"/>')

    s.append(svg_3d_cube(415, 41, 41, "#60A5FA", "#93C5FD", "#2563EB", "#FFFFFF",
                         '<tspan font-style="italic">V</tspan><tspan baseline-shift="sub" font-size="8.2">≤m</tspan>', 13.5))
    s.append(svg_3d_cube(415, 120, 41, "#FBBF24", "#FDE68A", "#D97706", "#FFFFFF",
                         '<tspan font-style="italic">A</tspan><tspan baseline-shift="sub" font-size="8.2">≤m</tspan>', 13.5))

    s.append(svg_op_circle(508, 111, 12.0, "times", "#B91C1C", "#FEF2F2"))
    s.append(f'<text x="518" y="168" text-anchor="middle" font-family="{SANS}" font-size="9.6" font-weight="700" fill="#991B1B">Causal Mask</text>')
    s.append('<path d="M 473 70 L 508 70 L 508 97" fill="none" stroke="#2563EB" stroke-width="1.7" marker-end="url(#arrBlue)"/>')
    s.append('<path d="M 473 149 L 508 149 L 508 125" fill="none" stroke="#D97706" stroke-width="1.7" marker-end="url(#arrAmber)"/>')
    s.append('<line x1="521" y1="111" x2="546" y2="111" stroke="#DC2626" stroke-width="1.8" marker-end="url(#arrRed)"/>')

    # Learnable Head 1 Flow Card
    s.append('<rect x="550" y="44" width="232" height="140" rx="10" fill="#FFFFFF" stroke="#DC2626" stroke-width="1.6" filter="url(#softShadow)"/>')
    s.append(svg_flame(568, 63, 0.82))
    s.append(f'<text x="675" y="67" text-anchor="middle" font-family="{SANS}" font-size="11.8" font-weight="700" fill="#991B1B">Cholesky-RQS <tspan font-family="{SERIF}" font-style="italic">L</tspan><tspan baseline-shift="sub" font-size="8.0">θ</tspan>(<tspan font-family="{SERIF}" font-style="italic">H</tspan><tspan baseline-shift="sub" font-size="8.0">&lt;m</tspan>, <tspan font-family="{SERIF}" font-style="italic">C</tspan><tspan baseline-shift="sub" font-size="8.0">≤m</tspan><tspan dx="0.8">)</tspan></text>')

    s.append('<ellipse cx="604" cy="119" rx="30" ry="19" transform="rotate(-16 604 119)" fill="#FEE2E2" stroke="#DC2626" stroke-width="1.2" stroke-dasharray="3,2"/>')
    s.append('<ellipse cx="604" cy="119" rx="17" ry="10.5" transform="rotate(20 604 119)" fill="#DBEAFE" fill-opacity="0.80" stroke="#2563EB" stroke-width="1.2"/>')
    s.append('<line x1="580" y1="119" x2="628" y2="119" stroke="#475569" stroke-width="1.0"/>')
    s.append('<line x1="604" y1="97" x2="604" y2="141" stroke="#475569" stroke-width="1.0"/>')
    for gx, gy in [(598, 115), (610, 117), (603, 124), (612, 122)]:
        s.append(f'<circle cx="{gx}" cy="{gy}" r="2.2" fill="#1D4ED8"/>')
    s.append(f'<text x="604" y="166" text-anchor="middle" font-family="{SANS}" font-size="10.0" font-weight="700" fill="#7F1D1D">σ²<tspan baseline-shift="sub" font-size="7.5">cond</tspan> &amp; ||μ<tspan baseline-shift="sub" font-size="7.5">drift</tspan>||²</text>')

    s.append('<polygon points="676,123 764,97 764,147" fill="#FECACA" opacity="0.65"/>')
    s.append('<path d="M 652,131 Q 664,121 676,123" fill="none" stroke="#2563EB" stroke-width="2.1"/>')
    s.append('<path d="M 676,123 Q 718,115 762,121" fill="none" stroke="#DC2626" stroke-width="2.1" stroke-dasharray="4,3"/>')
    for rx, ry in [(704, 120), (733, 120), (762, 121)]:
        s.append(f'<circle cx="{rx}" cy="{ry}" r="3.4" fill="#DC2626"/>')
    s.append(f'<text x="718" y="166" text-anchor="middle" font-family="{SANS}" font-size="10.0" font-weight="700" fill="#7F1D1D">Multi-Step Drift</text>')

    s.append('<line x1="782" y1="111" x2="804" y2="111" stroke="#DC2626" stroke-width="1.8" marker-end="url(#arrRed)"/>')
    s.append(svg_token_strip(810, 104, 3, ["#EF4444", "#F97316", "#F59E0B"], 14.5, 3.8, False))
    s.append(f'<text x="836" y="138" text-anchor="middle" font-family="{SANS}" font-size="9.8" font-weight="700" fill="#334155">Innovation <tspan font-family="{SERIF}" font-style="italic">u</tspan><tspan baseline-shift="super" font-size="7.4">(1)</tspan></text>')
    s.append(svg_op_circle(894, 111, 11.5, "times", "#854D0E", "#FEFCE8"))
    s.append('<line x1="866" y1="111" x2="882" y2="111" stroke="#DC2626" stroke-width="1.6"/>')

    # =========================================================================
    # 3. TRACK 2 (MIDDLE, y = 214..340): Head 2A — Prefix-Schur Cross-Modal Flow
    # =========================================================================
    s.append('<rect x="248" y="214" width="674" height="126" rx="13" fill="#ECFDF5" stroke="#0D9488" stroke-width="1.5" stroke-dasharray="7,4"/>')
    s.append(f'<text x="265" y="236" font-family="{SANS}" font-size="13.0" font-weight="700" fill="#065F46">Head 2A: Prefix-Schur Cross-Modal Covariance &amp; Alignment Flows</text>')

    s.append(svg_trapezoid(264, 248, 124, 74, "#CCFBF1", "#0D9488", "Causal CLAP", "0.8s Causal Win.", "frozen", 11.6))
    s.append('<line x1="388" y1="285" x2="412" y2="285" stroke="#0D9488" stroke-width="1.8" marker-end="url(#arrTeal)"/>')
    s.append(svg_3d_cube(418, 249, 41, "#2DD4BF", "#99F6E4", "#0D9488", "#FFFFFF",
                         'Σ<tspan baseline-shift="sub" font-size="8.2">≤m</tspan>', 13.5))
    s.append('<line x1="477" y1="285" x2="544" y2="285" stroke="#0D9488" stroke-width="1.8" marker-end="url(#arrTeal)"/>')

    s.append('<rect x="550" y="244" width="232" height="84" rx="9" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.5" filter="url(#softShadow)"/>')
    s.append(svg_flame(568, 263, 0.80))
    s.append(f'<text x="676" y="266" text-anchor="middle" font-family="{SANS}" font-size="11.2" font-weight="700" fill="#065F46">Prefix-Schur RQS (Visual ↔ Audio)</text>')
    s.append('<polygon points="574,314 684,280 684,294 574,322" fill="#A7F3D0" opacity="0.78"/>')
    s.append('<line x1="574" y1="318" x2="684" y2="287" stroke="#059669" stroke-width="2.2"/>')
    for gx, gy in [(596, 311), (624, 304), (654, 295)]:
        s.append(f'<circle cx="{gx}" cy="{gy}" r="2.6" fill="#047857"/>')
    s.append('<line x1="658" y1="295" x2="658" y2="316" stroke="#DC2626" stroke-width="1.3" stroke-dasharray="2.5,2"/>')
    s.append('<circle cx="658" cy="317" r="3.8" fill="#DC2626"/>')
    s.append(f'<text x="735" y="295" text-anchor="middle" font-family="{SANS}" font-size="10.2" font-weight="700" fill="#065F46">Cross-Modal</text>')
    s.append(f'<text x="735" y="312" text-anchor="middle" font-family="{SANS}" font-size="10.2" font-weight="700" fill="#334155">Residual Flow</text>')

    s.append('<line x1="782" y1="285" x2="808" y2="285" stroke="#0D9488" stroke-width="1.8" marker-end="url(#arrTeal)"/>')
    s.append(svg_token_strip(815, 278, 2, ["#10B981", "#14B8A6"], 15, 4.5, False))
    s.append(f'<text x="836" y="312" text-anchor="middle" font-family="{SANS}" font-size="9.8" font-weight="700" fill="#334155">Residual <tspan font-family="{SERIF}" font-style="italic">u</tspan><tspan baseline-shift="super" font-size="7.4">(2)</tspan></text>')
    s.append(svg_op_circle(894, 285, 11.5, "times", "#854D0E", "#FEFCE8"))
    s.append('<line x1="858" y1="285" x2="882" y2="285" stroke="#0D9488" stroke-width="1.6"/>')

    # =========================================================================
    # 4. TRACK 3 (BOTTOM, y = 352..482): Head 2B — Facial Kinematics & Shell
    # =========================================================================
    s.append('<rect x="248" y="352" width="674" height="130" rx="13" fill="#F5F3FF" stroke="#7C3AED" stroke-width="1.5" stroke-dasharray="7,4"/>')
    s.append(f'<text x="265" y="374" font-family="{SANS}" font-size="13.0" font-weight="700" fill="#4C1D95">Head 2B: Causal Facial Kinematics &amp; Dead-Zone Typicality Shell</text>')

    s.append(svg_trapezoid(264, 387, 124, 74, "#EDE9FE", "#7C3AED", "Online YuNet", "+ DINOv2 ROI", "frozen", 11.6))
    s.append('<line x1="388" y1="424" x2="410" y2="424" stroke="#7C3AED" stroke-width="1.8" marker-end="url(#arrPurple)"/>')
    s.append(svg_token_strip(416, 401, 3, ["#8B5CF6", "#A78BFA", "#7C3AED"], 13.5, 3.5, True))
    s.append(svg_token_strip(416, 430, 3, ["#10B981", "#F59E0B", "#D97706"], 13.5, 3.5, True))
    s.append(f'<text x="451" y="468" text-anchor="middle" font-family="{SANS}" font-size="10.1" font-weight="700" fill="#4C1D95">Lip Pose, Vel. &amp; Accel.</text>')
    s.append('<line x1="498" y1="424" x2="544" y2="424" stroke="#7C3AED" stroke-width="1.8" marker-end="url(#arrPurple)"/>')

    s.append('<rect x="550" y="382" width="232" height="88" rx="9" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1.5" filter="url(#softShadow)"/>')
    s.append(svg_flame(568, 401, 0.80))
    s.append(f'<text x="675" y="404" text-anchor="middle" font-family="{SANS}" font-size="11.4" font-weight="700" fill="#4C1D95">Monotone RQS + Shell <tspan font-family="{SERIF}" font-style="italic">E</tspan><tspan baseline-shift="sub" font-size="8.0">1</tspan>(<tspan font-family="{SERIF}" font-style="italic">u</tspan>)</text>')

    s.append('<rect x="613" y="418" width="32" height="32" rx="2" fill="#DCFCE7" opacity="0.95"/>')
    s.append('<line x1="566" y1="450" x2="696" y2="450" stroke="#94A3B8" stroke-width="1.1"/>')
    s.append('<line x1="613" y1="418" x2="613" y2="452" stroke="#16A34A" stroke-width="1.0" stroke-dasharray="2.5,2"/>')
    s.append('<line x1="645" y1="418" x2="645" y2="452" stroke="#64748B" stroke-width="1.0" stroke-dasharray="2.5,2"/>')
    s.append('<path d="M 568,420 Q 593,448 613,449 L 645,449 Q 669,447 694,418" fill="none" stroke="#7C3AED" stroke-width="2.4" stroke-linecap="round"/>')
    s.append(f'<text x="582" y="418" text-anchor="middle" font-family="{SANS}" font-size="8.8" font-weight="700" fill="#B91C1C">CFG</text>')
    s.append(f'<text x="680" y="417" text-anchor="middle" font-family="{SANS}" font-size="8.8" font-weight="700" fill="#B91C1C">Jitter</text>')
    s.append(f'<text x="629" y="463" text-anchor="middle" font-family="{SANS}" font-size="9.4" font-weight="700" fill="#15803D">Dead-Zone [−1.5, 0]</text>')

    s.append(f'<text x="739" y="432" text-anchor="middle" font-family="{SERIF}" font-size="11.2" font-weight="700" fill="#4C1D95">cosh Shell</text>')
    s.append(f'<text x="739" y="450" text-anchor="middle" font-family="{SANS}" font-size="9.8" font-weight="700" fill="#334155">Tail Excess</text>')

    s.append('<line x1="782" y1="424" x2="808" y2="424" stroke="#7C3AED" stroke-width="1.8" marker-end="url(#arrPurple)"/>')
    s.append(svg_token_strip(815, 417, 2, ["#8B5CF6", "#EC4899"], 15, 4.5, False))
    s.append(f'<text x="836" y="451" text-anchor="middle" font-family="{SANS}" font-size="9.8" font-weight="700" fill="#334155">Shells <tspan font-family="{SERIF}" font-style="italic">E</tspan><tspan baseline-shift="sub" font-size="7.4">1</tspan>(<tspan font-family="{SERIF}" font-style="italic">u</tspan>)</text>')
    s.append(svg_op_circle(894, 424, 11.5, "times", "#854D0E", "#FEFCE8"))
    s.append('<line x1="858" y1="424" x2="882" y2="424" stroke="#7C3AED" stroke-width="1.6"/>')

    # Clean Non-Crossing Input -> Track Routing
    s.append('<path d="M 218,80 L 236,80 L 236,71 L 262,71" fill="none" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arrBlue)"/>')
    s.append('<path d="M 218,179 L 230,179 L 230,150 L 262,150" fill="none" stroke="#D97706" stroke-width="1.8" marker-end="url(#arrAmber)"/>')
    s.append('<path d="M 218,200 L 236,200 L 236,285 L 262,285" fill="none" stroke="#0D9488" stroke-width="1.8" marker-end="url(#arrTeal)"/>')
    s.append('<path d="M 218,290 L 230,290 L 230,424 L 262,424" fill="none" stroke="#7C3AED" stroke-width="1.8" marker-end="url(#arrPurple)"/>')

    # Generous 38px Bottom Routing Channel (y = 482..520, line at y = 501):
    # Zero overlap with Track 3 (y = 482) and Legend (y = 520)
    s.append('<path d="M 198,451 L 228,451 L 228,501 L 666,501 L 666,472" fill="none" stroke="#92400E" stroke-width="1.6" stroke-dasharray="5,3" marker-end="url(#arrGold)"/>')
    s.append('<path d="M 666,501 L 894,501 L 894,437" fill="none" stroke="#92400E" stroke-width="1.6" stroke-dasharray="5,3" marker-end="url(#arrGold)"/>')
    s.append('<rect x="488" y="490" width="138" height="22" rx="6" fill="#FEFCE8" stroke="#EAB308" stroke-width="1.0"/>')
    s.append(f'<text x="557" y="503.5" text-anchor="middle" font-family="{SERIF}" font-size="11.0" font-weight="700" fill="#92400E">Context (<tspan font-style="italic">c</tspan><tspan baseline-shift="sub" font-size="7.8">loc</tspan>, <tspan font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="7.8">face</tspan><tspan dx="0.9">)</tspan></text>')
    s.append('<line x1="894" y1="412" x2="894" y2="298" stroke="#92400E" stroke-width="1.4" stroke-dasharray="4,3"/>')
    s.append('<line x1="894" y1="273" x2="894" y2="124" stroke="#92400E" stroke-width="1.4" stroke-dasharray="4,3"/>')
    s.append(f'<text x="894" y="92" text-anchor="middle" font-family="{SERIF}" font-size="11.2" font-weight="700" fill="#854D0E"><tspan font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="8.0">face</tspan></text>')

    # =========================================================================
    # 5. MULTI-TONE REAL-ONLY CALIBRATION CARD (x = 968..1148, y = 36..458)
    #    Calm neutral slate outer frame (#CBD5E1) matching input/output columns;
    #    zero shaded regions; balanced multi-tone internal accents.
    # =========================================================================
    s.append(svg_op_circle(944, 285, 13.0, "plus", "#475569", "#F8FAFC"))
    s.append('<path d="M 906,111 L 944,111 L 944,271" fill="none" stroke="#DC2626" stroke-width="1.8" marker-end="url(#arrRed)"/>')
    s.append('<line x1="906" y1="285" x2="931" y2="285" stroke="#0D9488" stroke-width="1.8"/>')
    s.append('<path d="M 906,424 L 944,424 L 944,299" fill="none" stroke="#7C3AED" stroke-width="1.8" marker-end="url(#arrPurple)"/>')

    s.append('<rect x="968" y="36" width="180" height="422" rx="13" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>')
    s.append('<line x1="957" y1="285" x2="968" y2="285" stroke="#475569" stroke-width="1.9"/>')
    s.append(f'<text x="1058" y="61" text-anchor="middle" font-family="{SANS}" font-size="13.0" font-weight="700" fill="#0F172A">Real-Only Conformal</text>')
    s.append(f'<text x="1058" y="79" text-anchor="middle" font-family="{SANS}" font-size="13.0" font-weight="700" fill="#0F172A">Calibration</text>')

    # Two Regime Pills: Open (Amber) vs. Face (Soft Blue)
    s.append('<rect x="980" y="92" width="156" height="22" rx="5.5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.0"/>')
    s.append('<rect x="982.5" y="94.5" width="38" height="17" rx="4" fill="#FEF3C7" stroke="#F59E0B" stroke-width="0.9"/>')
    s.append(f'<text x="1001.5" y="106.8" text-anchor="middle" font-family="{SANS}" font-size="9.6" font-weight="700" fill="#92400E">Open</text>')
    s.append(f'<text x="1130" y="106.8" text-anchor="end" font-family="{SANS}" font-size="9.5" font-weight="700" fill="#334155">Global Pool (1 − <tspan font-family="{SERIF}" font-style="italic">g</tspan>)</text>')

    s.append('<rect x="980" y="119" width="156" height="22" rx="5.5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.0"/>')
    s.append('<rect x="982.5" y="121.5" width="38" height="17" rx="4" fill="#EFF6FF" stroke="#93C5FD" stroke-width="0.9"/>')
    s.append(f'<text x="1001.5" y="133.8" text-anchor="middle" font-family="{SANS}" font-size="9.6" font-weight="700" fill="#1E40AF">Face</text>')
    s.append(f'<text x="1130" y="133.8" text-anchor="end" font-family="{SANS}" font-size="9.5" font-weight="700" fill="#334155">2-D Kernel <tspan font-family="{SERIF}" font-style="italic">K</tspan><tspan baseline-shift="sub" font-size="7.2">h</tspan>(<tspan font-family="{SERIF}" font-style="italic">c</tspan><tspan baseline-shift="sub" font-size="7.2">loc</tspan><tspan dx="0.8">)</tspan></text>')

    # Pure-White Calibration Curve Box (ZERO shaded regions)
    s.append('<rect x="980" y="150" width="156" height="122" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>')
    s.append('<line x1="990" y1="164" x2="1005" y2="164" stroke="#2563EB" stroke-width="2.3" stroke-linecap="round"/>')
    s.append(f'<text x="1009" y="167.2" font-family="{SANS}" font-size="8.5" font-weight="700" fill="#1E40AF">2-D Kernel</text>')
    s.append('<line x1="990" y1="177" x2="1005" y2="177" stroke="#0D9488" stroke-width="1.6" stroke-dasharray="3,2" stroke-linecap="round"/>')
    s.append(f'<text x="1009" y="180.2" font-family="{SANS}" font-size="8.5" font-weight="700" fill="#0F766E">Global Pool</text>')

    s.append('<line x1="990" y1="256" x2="1126" y2="256" stroke="#94A3B8" stroke-width="1.1"/>')
    s.append('<line x1="1020" y1="188" x2="1020" y2="263" stroke="#94A3B8" stroke-width="1.1"/>')
    s.append('<path d="M 993,250 Q 1038,241 1066,215 Q 1092,191 1121,168" fill="none" stroke="#0D9488" stroke-width="1.65" stroke-dasharray="4,2.5" stroke-linecap="round"/>')
    s.append('<path d="M 993,253 Q 1040,248 1066,225 Q 1092,200 1122,163" fill="none" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>')
    s.append('<line x1="1092" y1="160" x2="1092" y2="262" stroke="#DC2626" stroke-width="1.35" stroke-dasharray="3,2"/>')
    s.append('<circle cx="1092" cy="198.0" r="3.3" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.0"/>')
    s.append(f'<text x="1111" y="249" text-anchor="middle" font-family="{SERIF}" font-size="11.0" font-weight="700" fill="#DC2626"><tspan font-style="italic">τ</tspan><tspan baseline-shift="sub" font-size="7.8">0.05</tspan></text>')

    # Anytime Excess Control Box (Clean Slate-Bordered White Card)
    s.append('<rect x="980" y="282" width="156" height="80" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>')
    s.append(f'<text x="1058" y="301" text-anchor="middle" font-family="{SANS}" font-size="10.6" font-weight="700" fill="#4C1D95">Anytime Excess Rule</text>')
    s.append(f'<text x="1058" y="327" text-anchor="middle" font-family="{SERIF}" font-size="12.4" font-weight="700" fill="#0F172A"><tspan font-style="italic">S</tspan><tspan baseline-shift="sub" font-size="7.9">t</tspan> &gt; <tspan fill="#1D4ED8"><tspan font-style="italic">τ</tspan><tspan baseline-shift="sub" font-size="7.9">base</tspan>(<tspan font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="7.9">t</tspan><tspan dx="0.8">)</tspan></tspan> + <tspan fill="#B91C1C"><tspan font-style="italic">δ</tspan><tspan baseline-shift="sub" font-size="7.5" font-style="italic">M</tspan></tspan></text>')
    s.append('<polyline points="1089.8,317.0 1092.7,314.2 1095.6,317.0" fill="none" stroke="#B91C1C" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>')
    s.append(f'<text x="1058" y="349" text-anchor="middle" font-family="{SANS}" font-size="9.4" font-weight="700" fill="#475569">Finite-Sample α = 5% (Thm. 3.2)</text>')

    # Soft Mint Real-Only Provenance Badge
    s.append('<rect x="980" y="372" width="156" height="74" rx="8" fill="#ECFDF5" stroke="#6EE7B7" stroke-width="1.2"/>')
    s.append(svg_check_badge(997, 390, "#10B981", "#047857"))
    s.append(f'<text x="1065" y="394" text-anchor="middle" font-family="{SANS}" font-size="10.8" font-weight="700" fill="#065F46">Zero Synthetic Clips</text>')
    s.append(f'<text x="1058" y="416" text-anchor="middle" font-family="{SANS}" font-size="9.9" font-weight="700" fill="#047857">N<tspan baseline-shift="sub" font-size="7.4">fit</tspan> = 22,480 Auth. Clips</text>')
    s.append(f'<text x="1058" y="435" text-anchor="middle" font-family="{SANS}" font-size="9.8" font-weight="700" fill="#334155">Unweighted Sum (<tspan font-family="{SERIF}" font-style="italic">w</tspan> = 1)</text>')

    # =========================================================================
    # 6. RIGHT OUTPUT COLUMN: UNIFIED FORENSICS (x = 1172..1408, y = 12..482)
    # =========================================================================
    s.append('<rect x="1172" y="12" width="236" height="470" rx="14" fill="#F3F0EC" stroke="#D6D3D1" stroke-width="1.5"/>')
    s.append(f'<text x="1290" y="38" text-anchor="middle" font-family="{SANS}" font-size="14.0" font-weight="700" fill="#1C1917">Unified Forensics</text>')
    s.append('<line x1="1148" y1="252" x2="1170" y2="252" stroke="#334155" stroke-width="2.2" marker-end="url(#arrDark)"/>')

    # Card 1: Guidance-Robust Detection (open 3-bar schematic + clean metrics)
    s.append('<rect x="1184" y="52" width="212" height="130" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.3" filter="url(#softShadow)"/>')
    s.append(f'<text x="1290" y="74" text-anchor="middle" font-family="{SANS}" font-size="12.2" font-weight="700" fill="#0F172A">1. Guidance-Robust Detection</text>')
    s.append('<line x1="1196" y1="164" x2="1264" y2="164" stroke="#CBD5E1" stroke-width="1.2"/>')
    s.append('<rect x="1201" y="132" width="15" height="32" rx="2.5" fill="#94A3B8"/>')
    s.append('<rect x="1222" y="112" width="15" height="52" rx="2.5" fill="#3B82F6"/>')
    s.append('<rect x="1243" y="92" width="15" height="72" rx="2.5" fill="#EF4444"/>')
    for ry, val, lbl, col in [
        (108, f"{ditto_05:.1f}%", "Ditto Low-CFG", "#B91C1C"),
        (133, f"{ava_auc:.1f}%", "Avatar-600", "#1E293B"),
        (158, f"{veo_auc:.1f}%", "Google Veo 3", "#1D4ED8"),
    ]:
        s.append(f'<text x="1274" y="{ry}" font-family="{SANS}" font-size="11.0" font-weight="700" fill="#334155"><tspan fill="{col}">{val}</tspan> {lbl}</text>')

    # Card 2: 2-D Framing Calibration (clean 4-quadrant 2-D context space + FPR control)
    s.append('<rect x="1184" y="196" width="212" height="132" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.3" filter="url(#softShadow)"/>')
    s.append(f'<text x="1290" y="218" text-anchor="middle" font-family="{SANS}" font-size="12.2" font-weight="700" fill="#0F172A">2. 2-D Framing Calibration</text>')
    s.append('<rect x="1198" y="232" width="66" height="80" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>')
    s.append('<line x1="1231" y1="236" x2="1231" y2="308" stroke="#DC2626" stroke-width="1.1" stroke-dasharray="2.5,2"/>')
    s.append('<line x1="1202" y1="272" x2="1260" y2="272" stroke="#DC2626" stroke-width="1.1" stroke-dasharray="2.5,2"/>')
    s.append('<circle cx="1214" cy="252" r="4.5" fill="#2563EB"/>')
    s.append('<circle cx="1248" cy="252" r="4.5" fill="#EF4444"/>')
    s.append('<circle cx="1214" cy="292" r="4.5" fill="#10B981"/>')
    s.append('<circle cx="1248" cy="292" r="4.5" fill="#F59E0B"/>')
    s.append(f'<text x="1274" y="253" font-family="{SERIF}" font-size="11.4" font-weight="700" fill="#0F172A">(log FAR, <tspan font-style="italic">u</tspan><tspan baseline-shift="sub" font-size="7.6">ctx</tspan><tspan dx="0.8">)</tspan></text>')
    s.append(f'<text x="1274" y="279" font-family="{SANS}" font-size="11.0" font-weight="700" fill="#334155"><tspan fill="#047857">2.0–3.3%</tspan> FPR</text>')
    s.append(f'<text x="1274" y="304" font-family="{SANS}" font-size="11.0" font-weight="700" fill="#334155"><tspan fill="#1D4ED8">0.0%</tspan> Pan Shift</text>')

    # Card 3: Anytime Causal Streaming (clean onset curve + alarm zone)
    s.append('<rect x="1184" y="342" width="212" height="128" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.3" filter="url(#softShadow)"/>')
    s.append(f'<text x="1290" y="364" text-anchor="middle" font-family="{SANS}" font-size="12.2" font-weight="700" fill="#0F172A">3. Anytime Causal Streaming</text>')
    s.append('<rect x="1198" y="378" width="66" height="76" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>')
    s.append('<rect x="1227" y="379" width="26" height="74" fill="#FFE4E6" opacity="0.85"/>')
    s.append('<line x1="1202" y1="420" x2="1260" y2="420" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="2.5,2"/>')
    s.append('<path d="M 1203,444 L 1216,435 L 1228,415 L 1243,399 L 1258,391" fill="none" stroke="#BE123C" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>')
    s.append('<circle cx="1228" cy="415" r="3.0" fill="#BE123C"/>')
    s.append(f'<text x="1274" y="399" font-family="{SANS}" font-size="11.0" font-weight="700" fill="#334155"><tspan fill="#047857">{echo_4s:.1f}%</tspan> Stream</text>')
    s.append(f'<text x="1274" y="424" font-family="{SANS}" font-size="11.0" font-weight="700" fill="#334155"><tspan fill="#B91C1C">1.6 s</tspan> Med. Delay</text>')
    s.append(f'<text x="1274" y="449" font-family="{SANS}" font-size="11.0" font-weight="700" fill="#334155"><tspan fill="#1D4ED8">≤5.0%</tspan> Auth. FPR</text>')

    # =========================================================================
    # 7. BOTTOM LEGEND STRIP (x = 12..1408, y = 520..556)
    # =========================================================================
    cube_icon = svg_3d_cube(388, 6, 16, "#FB923C", "#FDBA74", "#EA580C")
    s.append(f"""
    <g transform="translate(12,520)">
      <rect x="0" y="0" width="1396" height="36" rx="9" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1.2"/>
      {svg_flame(24, 18, 0.82)}
      <text x="39" y="22.5" font-family="{SANS}" font-size="11.2" font-weight="700" fill="#1E293B">Real-Only Learnable Flow</text>
      {svg_snowflake(212, 18, 0.82)}
      <text x="227" y="22.5" font-family="{SANS}" font-size="11.2" font-weight="700" fill="#1E293B">Frozen Causal Backbone</text>
      {cube_icon}
      <text x="418" y="22.5" font-family="{SANS}" font-size="11.2" font-weight="700" fill="#1E293B">Prefix Tensor</text>
      <rect x="518" y="11.5" width="12.5" height="12.5" rx="2.5" fill="#EF4444" stroke="#1E293B" stroke-width="0.9"/>
      <rect x="533" y="11.5" width="12.5" height="12.5" rx="2.5" fill="#14B8A6" stroke="#1E293B" stroke-width="0.9"/>
      <rect x="548" y="11.5" width="12.5" height="12.5" rx="2.5" fill="#8B5CF6" stroke="#1E293B" stroke-width="0.9"/>
      <text x="568" y="22.5" font-family="{SANS}" font-size="11.2" font-weight="700" fill="#1E293B">Residual &amp; Shell Tokens</text>
      {svg_op_circle(758, 18, 9.5, "times", "#854D0E", "#FEFCE8")}
      <text x="774" y="22.5" font-family="{SANS}" font-size="11.2" font-weight="700" fill="#1E293B">Causal Mask / Gate</text>
      {svg_op_circle(940, 18, 9.5, "plus", "#475569", "#F8FAFC")}
      <text x="956" y="22.5" font-family="{SANS}" font-size="11.2" font-weight="700" fill="#1E293B">Unweighted Sum</text>
      <line x1="1104" y1="18" x2="1136" y2="18" stroke="#92400E" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrGold)"/>
      <text x="1144" y="22.5" font-family="{SANS}" font-size="11.2" font-weight="700" fill="#1E293B">Motion-Invariant Context (<tspan font-family="{SERIF}" font-style="italic">c</tspan><tspan baseline-shift="sub" font-size="7.5">loc</tspan>, <tspan font-family="{SERIF}" font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="7.5">face</tspan><tspan dx="0.8">)</tspan></text>
    </g>""")
    s.append("</svg>")
    return "\n".join(s), W, H


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREV_DIR.mkdir(parents=True, exist_ok=True)

    sa = json.loads((SCRATCH_DIR / "phase2_stepA_postlock_diagnostics_report.json").read_text())
    t22 = json.loads((SCRATCH_DIR / "phase2_t22_streaming_report.json").read_text())
    p3 = json.loads((SCRATCH_DIR / "phase3_singlepass_blind_evaluation_report.json").read_text())

    svg_str, W, H = build_mctf_svg(sa, t22, p3)
    svg_path = FIG_DIR / "fig1_mctf_v4_cvpr.svg"
    html_path = FIG_DIR / "fig1_mctf_v4_cvpr.html"
    pdf_out = FIG_DIR / "fig1_overview.pdf"
    png_prefix = str(PREV_DIR / "fig1_overview")

    svg_path.write_text(svg_str, encoding="utf-8")
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  @page {{ size: {W}px {H}px; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: #ffffff; }}
  svg {{ display: block; width: {W}px; height: {H}px; }}
</style></head>
<body>{svg_str}</body></html>"""
    html_path.write_text(html, encoding="utf-8")

    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run(
        [
            chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_out}", f"file://{html_path}",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    fonts = subprocess.check_output(["pdffonts", str(pdf_out)], text=True)
    assert "Type 3" not in fonts, f"Type-3 font detected in {pdf_out}!\n{fonts}"

    subprocess.run(["pdftoppm", "-png", "-r", "260", "-singlefile", str(pdf_out), png_prefix], check=True)
    print(f"Successfully built {pdf_out} and {png_prefix}.png (0 Type-3 fonts).")


if __name__ == "__main__":
    main()

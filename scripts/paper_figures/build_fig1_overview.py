#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build Vector Architecture Overview Figure 1 for M-CTF.

Self-contained vector SVG/HTML -> PDF/PNG generator:
- Prefix-Invariant Causal Tokenizer (E_v, E_k, E_a) with running state (Z_{1:m}, Sigma_{<=m})
- Complementary Conditional Typicality Flows (F_innov, F_cross) trained strictly on authentic clips
- Typical-Shell & Conformal Scoring with 2-D framing kernel K_h(c_{loc,m}), soft gate g_m,
  reference cutoff -psi(z_{alpha_0}), and anytime stopping tau_base + delta_hat_M
- Pure TrueType / vector primitives (0 Type-3 fonts)
"""

from __future__ import annotations

import base64
import math
import shutil
import subprocess
from pathlib import Path

from PIL import ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = REPO_ROOT / "scripts" / "fig1_assets"
FIG_DIR = REPO_ROOT / "results" / "figures"
PREV_DIR = REPO_ROOT / "assets"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

SERIF = "'Times New Roman', Times, Georgia, serif"
BLUE, RED, GREEN, NAVY = "#2563EB", "#DC2626", "#16A34A", "#1E3A8A"

_FONT_CANDIDATES = {
    "reg": [
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ],
    "bold": [
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ],
    "ital": [
        "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
    ],
}


def _resolve_font(kind: str) -> str | None:
    for p in _FONT_CANDIDATES[kind]:
        if Path(p).exists():
            return p
    return None


def text_w(txt: str, fs: float, bold: bool = False, italic: bool = False) -> float:
    kind = "bold" if bold else ("ital" if italic else "reg")
    fp = _resolve_font(kind)
    if fp is not None:
        f = ImageFont.truetype(fp, int(round(fs * 10)))
        return f.getlength(txt) / 10.0
    return len(txt) * fs * 0.52


def b64_img(name: str) -> str:
    with open(ASSET_DIR / name, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def load_assets() -> dict[str, str]:
    return {
        "s0": b64_img("scene_clean_f0.png"),
        "s2": b64_img("scene_clean_f2.png"),
        "p1": b64_img("portrait_f1.png"),
        "mouth": b64_img("mouth_roi.png"),
        "mel": b64_img("mel_spec.png"),
    }


DEFS = """
<defs>
  <marker id="mInk" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#1E293B"/>
  </marker>
  <marker id="mBlue" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#1D4ED8"/>
  </marker>
  <marker id="mTeal" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#0F766E"/>
  </marker>
  <marker id="mCrim" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#BE123C"/>
  </marker>
  <marker id="mAmb" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#B45309"/>
  </marker>
  <marker id="mPurp" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#4F46E5"/>
  </marker>
  <filter id="sh" x="-5%" y="-5%" width="110%" height="114%">
    <feDropShadow dx="0" dy="1.5" stdDeviation="2.0" flood-color="#0F172A" flood-opacity="0.06"/>
  </filter>
  <linearGradient id="gHero" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0%" stop-color="#0F172A"/>
    <stop offset="100%" stop-color="#1E3A8A"/>
  </linearGradient>
  <radialGradient id="gMan" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="#3B82F6" stop-opacity="0.38"/>
    <stop offset="56%" stop-color="#93C5FD" stop-opacity="0.22"/>
    <stop offset="86%" stop-color="#DBEAFE" stop-opacity="0.12"/>
    <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0.0"/>
  </radialGradient>
</defs>
"""


def svg_hat(cx: float, top_y: float, col: str = "#0F172A", w: float = 2.7, h: float = 2.1) -> str:
    return (
        f'<polyline points="{cx-w:.1f},{top_y+h:.1f} {cx:.1f},{top_y:.1f} {cx+w:.1f},{top_y+h:.1f}" '
        f'fill="none" stroke="{col}" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def svg_flame(cx: float, cy: float, s: float = 1.0) -> str:
    return (
        f'<g transform="translate({cx:.1f},{cy:.1f}) scale({s:.2f})">'
        f'<path d="M 0,-6.2 C 2.4,-3.2 4.6,-0.8 4.4,2.2 C 4.2,4.8 2.3,6.4 0,6.4 C -2.3,6.4 -4.2,4.8 -4.4,2.2 C -4.6,-0.4 -2.8,-2.4 -1.6,-3.6 C -1.4,-1.8 -0.4,-1.2 0,-2.6 Z" fill="#F97316" stroke="#C2410C" stroke-width="0.7"/>'
        f'<path d="M 0.2,-1.2 C 1.4,0.4 2.1,1.8 1.9,3.3 C 1.7,4.6 0.9,5.3 0,5.3 C -0.9,5.3 -1.8,4.5 -1.8,3.2 C -1.8,1.9 -0.8,0.6 0.2,-1.2 Z" fill="#FDE047"/></g>'
    )


def svg_causal_icon(cx: float, cy: float, col: str = "#1D4ED8") -> str:
    return (
        f'<g stroke="{col}" stroke-width="1.2" fill="none" stroke-linecap="round" stroke-linejoin="round">'
        f'<rect x="{cx-5.5:.1f}" y="{cy-4.5:.1f}" width="11" height="9" rx="2" fill="#FFFFFF"/>'
        f'<polyline points="{cx-3.2:.1f},{cy+1.8:.1f} {cx-0.5:.1f},{cy-1.8:.1f} {cx+3.2:.1f},{cy-1.8:.1f}"/>'
        f'<circle cx="{cx+3.2:.1f}" cy="{cy-1.8:.1f}" r="1.1" fill="{col}"/></g>'
    )


def svg_oplus(cx: float, cy: float, r: float = 7.8, col: str = "#1E293B", bg: str = "#FFFFFF") -> str:
    d = r * 0.56
    return (
        f'<g><circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{bg}" stroke="{col}" stroke-width="1.35"/>'
        f'<line x1="{cx-d:.1f}" y1="{cy:.1f}" x2="{cx+d:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="1.35"/>'
        f'<line x1="{cx:.1f}" y1="{cy-d:.1f}" x2="{cx:.1f}" y2="{cy+d:.1f}" stroke="{col}" stroke-width="1.35"/></g>'
    )


def svg_odot(cx: float, cy: float, r: float = 7.4, col: str = "#1E293B", bg: str = "#FFFFFF") -> str:
    return (
        f'<g><circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{bg}" stroke="{col}" stroke-width="1.35"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.1" fill="{col}"/></g>'
    )


def img_box(x: float, y: float, w: float, h: float, href: str, stroke: str, cid: str, rx: float = 4.5) -> str:
    return (
        f'<g filter="url(#sh)"><clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}"/></clipPath>'
        f'<image href="{href}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>'
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="none" stroke="{stroke}" stroke-width="1.25"/></g>'
    )


def lower_tri(x: float, y: float, n: int, sz: float, col: str = "#60A5FA") -> str:
    out = ["<g>"]
    for r in range(n):
        for c in range(n):
            f = col if c <= r else "#FFFFFF"
            out.append(
                f'<rect x="{x+c*sz:.1f}" y="{y+r*sz:.1f}" width="{sz-0.8:.1f}" height="{sz-0.8:.1f}" '
                f'fill="{f}" stroke="#334155" stroke-width="0.7"/>'
            )
    out.append("</g>")
    return "".join(out)


def spline_box(x: float, y: float, w: float, h: float, col: str = "#1D4ED8", bg: str = "#F8FAFC") -> str:
    return (
        f'<g><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4.5" fill="{bg}" stroke="#94A3B8" stroke-width="0.95"/>'
        f'<line x1="{x+5:.1f}" y1="{y+h-5:.1f}" x2="{x+w-5:.1f}" y2="{y+5:.1f}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="2,2"/>'
        f'<path d="M {x+5:.1f},{y+h-5:.1f} C {x+w*0.28:.1f},{y+h-6:.1f} {x+w*0.44:.1f},{y+h*0.36:.1f} {x+w*0.66:.1f},{y+h*0.28:.1f} S {x+w*0.86:.1f},{y+7:.1f} {x+w-5:.1f},{y+5:.1f}" fill="none" stroke="{col}" stroke-width="2.0" stroke-linecap="round"/>'
        f'<circle cx="{x+w*0.36:.1f}" cy="{y+h*0.64:.1f}" r="2.0" fill="{col}"/>'
        f'<circle cx="{x+w*0.66:.1f}" cy="{y+h*0.28:.1f}" r="2.0" fill="{col}"/></g>'
    )


def TS(x: float, y: float, s: str, fs: float = 12.0, col: str = "#0F172A",
       w: int = 400, anchor: str = "middle", italic: bool = False) -> str:
    it = ' font-style="italic"' if italic else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{SERIF}" '
            f'font-size="{fs}" font-weight="{w}" fill="{col}"{it}>{s}</text>')


def mv(base: str, sub: str = "", fs: float = 12.0, italic_sub: bool = False, italic_base: bool = True) -> str:
    b_it = ' font-style="italic"' if italic_base else ""
    out = f'<tspan font-family="{SERIF}"{b_it}>{base}</tspan>'
    if sub:
        st = ' font-style="italic"' if italic_sub else ""
        out += f'<tspan font-family="{SERIF}"{st} baseline-shift="sub" font-size="{fs*0.68:.1f}">{sub}</tspan>'
    return out


def sup(s: str, fs: float = 7.8, italic: bool = False) -> str:
    it = ' font-style="italic"' if italic else ""
    return f'<tspan font-family="{SERIF}"{it} baseline-shift="super" font-size="{fs:.1f}">{s}</tspan>'


def R(x: float, y: float, w: float, h: float, fill: str = "#FFFFFF", stroke: str = "#334155",
      sw: float = 1.25, rx: float = 10, sh: bool = True, dash: str = "") -> str:
    f = ' filter="url(#sh)"' if sh else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}{f}/>')


def A(x1: float, y1: float, x2: float, y2: float, col: str = "#1E293B",
      sw: float = 1.5, mk: str = "mInk", dash: str = "") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{mk})"' if mk else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{sw}"{d}{m}/>'


def P(d: str, col: str = "#1E293B", sw: float = 1.5, mk: str = "mInk", dash: str = "") -> str:
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{mk})"' if mk else ""
    return f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{ds}{m}/>'


def dot(x: float, y: float, c: str, r: float = 2.6) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{c}" stroke="#FFFFFF" stroke-width="0.7"/>'


def rot_text(cx: float, cy: float, s: str, fs: float, col: str = "#0F172A", w: int = 700) -> str:
    return (f'<text x="{cx:.1f}" y="{cy+fs*0.34:.1f}" text-anchor="middle" font-family="{SERIF}" '
            f'font-size="{fs}" font-weight="{w}" fill="{col}" transform="rotate(-90 {cx:.1f} {cy:.1f})">{s}</text>')


def cyl_clean(cx: float, y: float, w: float, h: float, body_fill: str, cap_fill: str, stroke: str) -> str:
    ry = min(3.8, h * 0.165)
    x = cx - w / 2.0
    ymid = y + ry + (h - 2 * ry) * 0.48
    return (
        f'<g>'
        f'<path d="M {x:.1f},{y+ry:.1f} L {x:.1f},{y+h-ry:.1f} '
        f'A {w/2:.1f},{ry:.1f} 0 0 0 {x+w:.1f},{y+h-ry:.1f} '
        f'L {x+w:.1f},{y+ry:.1f} A {w/2:.1f},{ry:.1f} 0 0 1 {x:.1f},{y+ry:.1f} Z" '
        f'fill="{body_fill}" stroke="{stroke}" stroke-width="1.15" stroke-linejoin="round"/>'
        f'<path d="M {x:.1f},{ymid:.1f} A {w/2:.1f},{ry*0.92:.1f} 0 0 0 {x+w:.1f},{ymid:.1f}" '
        f'fill="none" stroke="{stroke}" stroke-width="0.8" stroke-opacity="0.38"/>'
        f'<ellipse cx="{cx:.1f}" cy="{y+ry:.1f}" rx="{w/2:.1f}" ry="{ry:.1f}" '
        f'fill="{cap_fill}" stroke="{stroke}" stroke-width="1.15"/>'
        f'</g>'
    )


def frame_stack(x: float, y: float, w: float, h: float, href: str, cid: str, n: int = 3) -> str:
    return "".join(img_box(x + k * 4.5, y - k * 4.0, w, h, href, "#334155", f"{cid}{k}", 3.0)
                   for k in range(n - 1, -1, -1))


def waveform(x: float, y: float, w: float, h: float, col: str) -> str:
    o = []
    n = int(w / 3)
    for i in range(n):
        t = i / max(1, n - 1)
        amp = (0.18 + 0.80 * abs(math.sin(6.5 * t * math.pi) * math.sin(2.1 * t * math.pi + 0.5))) * h / 2
        cx, cy = x + i * 3 + 1.5, y + h / 2
        o.append(f'<line x1="{cx:.1f}" y1="{cy-amp:.1f}" x2="{cx:.1f}" y2="{cy+amp:.1f}" '
                 f'stroke="{col}" stroke-width="1.5" stroke-linecap="round"/>')
    return "".join(o)


def trap(x: float, y: float, w: float, h: float, fill: str, stroke: str, l1: str, l2: str) -> str:
    pts = f"{x:.1f},{y:.1f} {x+w:.1f},{y+h*0.17:.1f} {x+w:.1f},{y+h*0.83:.1f} {x:.1f},{y+h:.1f}"
    cx, cy = x + w * 0.47, y + h / 2
    return (f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.2" stroke-linejoin="round" filter="url(#sh)"/>'
            + TS(cx, cy - 1.5, l1, 13.5, w=700)
            + TS(cx, cy + 12.0, l2, 9.5, "#334155"))


def cube3(x: float, y: float, w: float, h: float, d: float, front: str, top: str, side: str) -> str:
    o = [f'<polygon points="{x:.1f},{y:.1f} {x+d:.1f},{y-d:.1f} {x+w+d:.1f},{y-d:.1f} {x+w:.1f},{y:.1f}" fill="{top}" stroke="#1E293B" stroke-width="0.9"/>',
         f'<polygon points="{x+w:.1f},{y:.1f} {x+w+d:.1f},{y-d:.1f} {x+w+d:.1f},{y+h-d:.1f} {x+w:.1f},{y+h:.1f}" fill="{side}" stroke="#1E293B" stroke-width="0.9"/>',
         f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{front}" stroke="#1E293B" stroke-width="0.9"/>']
    for i in (1, 2):
        o.append(f'<line x1="{x+w*i/3:.1f}" y1="{y:.1f}" x2="{x+w*i/3:.1f}" y2="{y+h:.1f}" stroke="#1E293B" stroke-width="0.5" stroke-opacity="0.5"/>')
        o.append(f'<line x1="{x:.1f}" y1="{y+h*i/3:.1f}" x2="{x+w:.1f}" y2="{y+h*i/3:.1f}" stroke="#1E293B" stroke-width="0.5" stroke-opacity="0.5"/>')
    return "".join(o)


def sq_tok(x: float, y: float, s: float, col: str, label: str) -> str:
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{s:.1f}" height="{s:.1f}" rx="3.2" fill="{col}" stroke="#1E293B" stroke-width="0.95" filter="url(#sh)"/>'
            + TS(x + s / 2, y + s / 2 + 4.3, label, 12.8, "#FFFFFF", 700, italic=True))


def ico_blob_clean(cx: float, cy: float, s: float = 0.52) -> str:
    d = (f"M {cx-40*s:.1f},{cy+2*s:.1f} C {cx-46*s:.1f},{cy-26*s:.1f} {cx-14*s:.1f},{cy-40*s:.1f} {cx+10*s:.1f},{cy-30*s:.1f} "
         f"C {cx+34*s:.1f},{cy-22*s:.1f} {cx+46*s:.1f},{cy+4*s:.1f} {cx+30*s:.1f},{cy+24*s:.1f} "
         f"C {cx+14*s:.1f},{cy+42*s:.1f} {cx-24*s:.1f},{cy+38*s:.1f} {cx-36*s:.1f},{cy+20*s:.1f} Z")
    o = [f'<path d="{d}" fill="#EEF2FF" stroke="#6366F1" stroke-width="1.15"/>']
    for dx, dy in ((-20, -6), (-9, -18), (6, -13), (17, -2), (-4, 5), (11, 14), (-16, 15)):
        o.append(dot(cx + dx * s, cy + dy * s, BLUE, 2.2))
    for dx, dy in ((0, 23), (23, -11)):
        o.append(dot(cx + dx * s, cy + dy * s, RED, 2.2))
    return "".join(o)


def big_manifold(cx: float, cy: float, Rr: float) -> str:
    o = [f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{Rr:.1f}" fill="url(#gMan)" stroke="#334155" stroke-width="1.15"/>',
         f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{Rr*0.54:.1f}" fill="none" stroke="#86EFAC" stroke-width="{Rr*0.26:.1f}" stroke-opacity="0.60"/>',
         f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{Rr*0.41:.1f}" fill="none" stroke="{GREEN}" stroke-width="1.1" stroke-dasharray="3,2"/>',
         f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{Rr*0.67:.1f}" fill="none" stroke="{GREEN}" stroke-width="1.1" stroke-dasharray="3,2"/>',
         f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{Rr*0.84:.1f}" fill="none" stroke="#94A3B8" stroke-width="0.85" stroke-dasharray="2,2.5"/>']
    pr = 2.6
    for a in (15, 60, 105, 150, 195, 240, 285, 330):
        t = math.radians(a)
        o.append(dot(cx + Rr * 0.54 * math.cos(t), cy + Rr * 0.54 * math.sin(t), BLUE, pr))
    for rr, a in ((0.11, 35), (0.14, 210), (0.09, 125),
                  (0.84, 38), (0.84, 112), (0.84, 168), (0.84, 232), (0.84, 308)):
        t = math.radians(a)
        o.append(dot(cx + Rr * rr * math.cos(t), cy + Rr * rr * math.sin(t), RED, pr))
    return "".join(o)


def ico_kernel_mini(cx: float, cy: float, r: float) -> str:
    return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="url(#gMan)" stroke="#3B82F6" stroke-width="1.05"/>'
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r*0.58:.1f}" fill="none" stroke="#2563EB" stroke-width="0.95" stroke-dasharray="2.5,1.8"/>'
            + dot(cx + r * 0.14, cy - r * 0.14, "#BE123C", 1.9)
            + dot(cx - r * 0.42, cy + r * 0.30, "#0F766E", 1.6)
            + dot(cx + r * 0.44, cy + r * 0.26, "#D97706", 1.6))


def decision_traj_card(x: float, y: float, w: float, h: float) -> str:
    hdr_y = y + 15.5
    div_y = y + 21.0

    ax_x0, ax_x1 = x + 16.0, x + w - 13.0
    ax_y0, ax_y1 = div_y + 7.0, y + h - 16.5
    yth = ax_y0 + (ax_y1 - ax_y0) * 0.48

    xs = [ax_x0 + (ax_x1 - ax_x0) * (i / 4.0) for i in range(5)]
    yb = [ax_y1 - 6.0, ax_y1 - 8.0, ax_y1 - 9.2, ax_y1 - 10.0, ax_y1 - 10.5]
    yr = [ax_y1 - 6.0, yth + 11.5, yth - 2.0, ax_y0 + 8.5, ax_y0 + 3.5]

    def smooth_path(pts: list[tuple[float, float]]) -> str:
        d = [f"M {pts[0][0]:.1f},{pts[0][1]:.1f}"]
        for i in range(len(pts) - 1):
            p0 = pts[max(0, i - 1)]
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[min(len(pts) - 1, i + 2)]
            c1x = p1[0] + (p2[0] - p0[0]) / 6.0
            c1y = p1[1] + (p2[1] - p0[1]) / 6.0
            c2x = p2[0] - (p3[0] - p1[0]) / 6.0
            c2y = p2[1] - (p3[1] - p1[1]) / 6.0
            d.append(f"C {c1x:.1f},{c1y:.1f} {c2x:.1f},{c2y:.1f} {p2[0]:.1f},{p2[1]:.1f}")
        return " ".join(d)

    red_pts = list(zip(xs, yr))
    blu_pts = list(zip(xs, yb))
    x_stop, y_stop = xs[2], yr[2]

    stop_txt = "stop "
    w_stop = text_w(stop_txt, 9.6, bold=True)
    w_m = text_w("m", 10.2, bold=True, italic=True)
    lbl_x0 = x_stop - (w_stop + w_m) + 4.0
    lbl_y = yth - 8.0

    w_tprefix = (text_w("τ", 9.4, bold=True, italic=True)
                 + text_w("base", 6.6, bold=True)
                 + text_w("+", 9.4, bold=True) + 1.2)
    w_delta = text_w("δ", 9.4, bold=True, italic=True)
    tau_lbl = (
        f'<text x="{ax_x0+1.5:.1f}" y="{yth-6.4:.1f}" text-anchor="start" font-family="{SERIF}" '
        f'font-size="9.4" font-weight="700" fill="#BE123C">'
        f'<tspan font-style="italic">τ</tspan><tspan baseline-shift="sub" font-size="6.6">base</tspan>+&#8202;'
        f'<tspan font-style="italic">δ</tspan><tspan font-style="italic" baseline-shift="sub" font-size="6.6">M</tspan>'
        f'</text>'
        + svg_hat(ax_x0 + 1.5 + w_tprefix + w_delta * 0.56, yth - 16.0, "#BE123C", 2.25, 1.65)
    )

    out = [
        R(x, y, w, h, "#FFFFFF", "#86EFAC", 1.15, 8.0, True),
        TS(x + w / 2.0, hdr_y, "anytime &amp; offline decision", 10.4, "#166534", w=700),
        f'<line x1="{x+8:.1f}" y1="{div_y:.1f}" x2="{x+w-8:.1f}" y2="{div_y:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>',
        f'<rect x="{ax_x0:.1f}" y="{ax_y0-2:.1f}" width="{ax_x1-ax_x0+3:.1f}" height="{yth-(ax_y0-2):.1f}" rx="2.5" fill="#FFF1F2"/>',
        f'<line x1="{x_stop:.1f}" y1="{y_stop:.1f}" x2="{x_stop:.1f}" y2="{ax_y1:.1f}" stroke="#BE123C" stroke-width="1.0" stroke-dasharray="2.2,1.8"/>',
        A(ax_x0, yth, ax_x1 + 3, yth, "#BE123C", 1.15, "", "3.5,2.2"),
        tau_lbl,
        f'<polyline points="{ax_x0:.1f},{ax_y0-2:.1f} {ax_x0:.1f},{ax_y1:.1f} {ax_x1+3:.1f},{ax_y1:.1f}" fill="none" stroke="#94A3B8" stroke-width="1.0"/>',
    ]
    for xi in xs:
        out.append(f'<line x1="{xi:.1f}" y1="{ax_y1:.1f}" x2="{xi:.1f}" y2="{ax_y1+2.5:.1f}" stroke="#94A3B8" stroke-width="0.95"/>')

    out.append(P(smooth_path(blu_pts), BLUE, 1.85, ""))
    out.append(P(smooth_path(red_pts), "#BE123C", 2.05, ""))

    for xb_i, yb_i in blu_pts:
        out.append(dot(xb_i, yb_i, BLUE, 2.0))
    for i, (xr_i, yr_i) in enumerate(red_pts):
        if i not in (2, 4):
            out.append(dot(xr_i, yr_i, "#BE123C", 2.1))

    out.append(f'<circle cx="{x_stop:.1f}" cy="{y_stop:.1f}" r="5.0" fill="#FFFFFF" fill-opacity="0.6" stroke="#BE123C" stroke-width="1.15"/>')
    out.append(dot(x_stop, y_stop, "#BE123C", 2.9))
    out.append(TS(lbl_x0, lbl_y, stop_txt, 9.6, "#9F1239", 700, "start"))
    out.append(TS(lbl_x0 + w_stop, lbl_y, "m", 10.2, "#9F1239", 700, "start", italic=True))
    out.append(svg_hat(lbl_x0 + w_stop + w_m * 0.52, lbl_y - 8.6, "#9F1239", 2.4, 1.8))

    out.append(f'<circle cx="{xs[4]:.1f}" cy="{yr[4]:.1f}" r="4.6" fill="#FFFFFF" fill-opacity="0.6" stroke="{NAVY}" stroke-width="1.1"/>')
    out.append(dot(xs[4], yr[4], NAVY, 2.8))
    out.append(TS(xs[4] - 1.5, yth - 8.2, "offline " + mv("S", "M", 9.8, italic_sub=True), 9.7, NAVY, 700, "end"))

    out.append(TS(xs[0], y + h - 4.0, "0.8 s", 9.4, "#64748B", 400, "middle"))
    out.append(TS(xs[2], y + h - 4.0, "2.4 s", 9.4, "#64748B", 400, "middle"))
    out.append(TS(xs[4] - 1.0, y + h - 4.0, "4.0 s", 9.4, NAVY, 700, "end"))
    return "".join(out)


def calib_three_pills(x0: float, y: float, total_w: float, panel_bot_y: float) -> str:
    gap = 9.0
    pw = (total_w - 2 * gap) / 3.0
    ph = 36.0
    specs = [
        ("#F8FAFC", "#CBD5E1", "#E2E8F0", "#FFFFFF", "#475569", mv("D", "std", 11.2), "standardize", 56.5),
        ("#F0F9FF", "#93C5FD", "#BAE6FD", "#F0F9FF", "#0369A1", mv("D", "conf", 11.2), "2-D kernel", 50.0),
        ("#F0FDF4", "#86EFAC", "#BBF7D0", "#F0FDF4", "#15803D", mv("D", "in", 10.8) + ", " + mv("D", "str", 10.8), "60/40 stop", 51.0),
    ]
    out = []
    p2_right = x0 + pw + gap + pw
    p3_left = x0 + 2 * (pw + gap)
    out.append(A(p2_right + 1.0, y + ph / 2.0, p3_left - 1.5, y + ph / 2.0, "#0F766E", 1.15, "mTeal"))

    for i, (card_bg, card_bd, cyl_body, cyl_cap, stroke, title_svg, role, lbl_w) in enumerate(specs):
        px = x0 + i * (pw + gap)
        mid_x = px + pw / 2.0
        cyl_w = 17.0
        txt_gap = 6.5
        grp_x0 = px + (pw - (cyl_w + txt_gap + lbl_w)) / 2.0
        out.append(A(mid_x, y, mid_x, panel_bot_y + 1.0, stroke, 1.1, "", "2.2,2.0"))
        out.append(R(px, y, pw, ph, card_bg, card_bd, 1.1, 8.5, False))
        out.append(cyl_clean(grp_x0 + cyl_w / 2.0, y + 6.5, cyl_w, 23.0, cyl_body, cyl_cap, stroke))
        tx = grp_x0 + cyl_w + txt_gap
        out.append(TS(tx, y + 14.0, title_svg, 11.2, "#0F172A", w=700, anchor="start"))
        out.append(TS(tx, y + 30.0, role, 10.2, "#475569", anchor="start"))
    return "".join(out)


def build_centered_legend(W: int, cy: float) -> str:
    fs = 11.2
    items = [
        ("flame", 14.0, "trainable (authentic only)", 0.0),
        ("causal", 15.5, "prefix-causal (", text_w("t ≤ t", fs, italic=True) + text_w("m", fs * 0.68, italic=True) + text_w(")", fs)),
        ("bdot", 10.5, "authentic", 0.0),
        ("rdot", 10.5, "synthetic", 0.0),
        ("shell", 20.5, "typical shell ", text_w("ϕ", fs, italic=True) + text_w("κ", fs * 0.68, italic=True)),
        ("gate", 30.0, "soft-gate modulation", 0.0),
    ]
    gap = 22.0
    widths = [ico_w + text_w(txt, fs) + extra_w for _, ico_w, txt, extra_w in items]
    total_w = sum(widths) + gap * (len(items) - 1)
    x = (W - total_w) / 2.0
    ty = cy + 4.0

    pad_x = 18.0
    out = [R(x - pad_x, cy - 12.0, total_w + 2 * pad_x, 24.0, "#F8FAFC", "#CBD5E1", 1.0, 12.0, False)]

    for (kind, ico_w, txt, _), w_i in zip(items, widths):
        if kind == "flame":
            out.append(svg_flame(x + 4.5, cy - 0.5, 0.82))
            out.append(TS(x + ico_w, ty, txt, fs, "#334155", anchor="start"))
        elif kind == "causal":
            out.append(svg_causal_icon(x + 5.5, cy - 0.5))
            label = "prefix-causal (" + mv("t", "", fs) + " ≤ " + mv("t", "m", fs, italic_sub=True) + ")"
            out.append(TS(x + ico_w, ty, label, fs, "#334155", anchor="start"))
        elif kind == "bdot":
            out.append(dot(x + 3.5, cy - 0.5, BLUE, 3.3))
            out.append(TS(x + ico_w, ty, txt, fs, "#334155", anchor="start"))
        elif kind == "rdot":
            out.append(dot(x + 3.5, cy - 0.5, RED, 3.3))
            out.append(TS(x + ico_w, ty, txt, fs, "#334155", anchor="start"))
        elif kind == "shell":
            out.append(R(x, cy - 6.0, 15.0, 11.0, "#DCFCE7", GREEN, 1.0, 2.2, False, "2.8,1.8"))
            out.append(TS(x + ico_w, ty, "typical shell " + mv("ϕ", "κ", fs, italic_sub=True), fs, "#334155", anchor="start"))
        elif kind == "gate":
            out.append(svg_odot(x + 5.2, cy - 0.5, 5.0))
            out.append(svg_oplus(x + 19.0, cy - 0.5, 5.2))
            out.append(TS(x + ico_w, ty, txt, fs, "#334155", anchor="start"))
        x += w_i + gap
    return "".join(out)


def build_fig1() -> None:
    a = load_assets()
    W, H = 1060, 370
    py, ph = 40, 278

    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        DEFS,
        build_centered_legend(W, 19.0),
    ]

    r1, r2, r3 = py + 53, py + 134, py + 213
    s.append(frame_stack(18, r1 - 18, 58, 38, a["s2"], "vh4_s"))
    s.append(TS(51, r1 + 34, "scene frames", 10.8, "#334155"))

    s.append(frame_stack(18, r2 - 18, 58, 38, a["mouth"], "vh4_m"))
    for lx, ly in ((41, r2 + 3), (55, r2 + 3), (48, r2 - 3), (48, r2 + 9)):
        s.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="1.6" fill="#FACC15" stroke="#B91C1C" stroke-width="0.55"/>')
    s.append(TS(51, r2 + 34, "mouth ROI", 10.8, "#334155"))

    s.append(R(18, r3 - 19, 67, 38, "#FFFFFF", "#94A3B8", 1.0, 4, False))
    s.append(waveform(21, r3 - 15, 61, 30, BLUE))
    s.append(TS(51, r3 + 33, "audio stream", 10.8, "#334155"))
    s.append(TS(51, py + 264, "chunk " + mv("x", "m", 11.8, italic_sub=True), 11.8, w=700))

    # Panel 1: Prefix-Invariant Causal Tokenizer
    s.append(R(102, py, 280, ph, "#F8FAFC", "#94A3B8", 1.3, 12, False, "5,4"))
    s.append(TS(242, py + 19, "Prefix-Invariant Causal Tokenizer", 12.5, "#0F172A", w=700))

    rows = (
        (r1, "v", "ego-stab", "#DBEAFE", "#3B82F6", "#93C5FD"),
        (r2, "k", "Sim(2) lips", "#EDE9FE", "#8B5CF6", "#C4B5FD"),
        (r3, "a", "causal buffer", "#FEF3C7", "#F59E0B", "#FDE68A"),
    )
    for cy_r, sub, cap, fill, col, light in rows:
        s.append(A(86, cy_r, 114, cy_r, sw=1.45))
        s.append(trap(116, cy_r - 21, 68, 42, fill, "#334155", mv("E", sub, 13.5, italic_sub=True), cap))
        s.append(A(184, cy_r, 198, cy_r, sw=1.35))
        s.append(cube3(200, cy_r - 11, 28, 25, 8, light, "#FFFFFF", col))
        s.append(A(238, cy_r, 250, cy_r, sw=1.35))
        s.append(sq_tok(252, cy_r - 11, 22, col, sub))

    s.append(R(294, r2 - 38, 28, 76, "#FFFFFF", "#334155", 1.1, 4.5, False, "3,2"))
    for ty_off, col in ((-32, "#3B82F6"), (-9, "#8B5CF6"), (14, "#F59E0B")):
        s.append(f'<rect x="299" y="{r2+ty_off:.1f}" width="18" height="18" rx="2.5" fill="{col}" stroke="#1E293B" stroke-width="0.8"/>')
    s.append(P(f"M 274,{r1:.1f} L 285,{r1:.1f} L 285,{r2-23:.1f} L 298,{r2-23:.1f}", sw=1.25))
    s.append(A(274, r2, 298, r2, sw=1.25))
    s.append(P(f"M 274,{r3:.1f} L 285,{r3:.1f} L 285,{r2+23:.1f} L 298,{r2+23:.1f}", sw=1.25))
    s.append(A(322, r2, 336, r2, sw=1.45))

    s.append(R(338, py + 32, 30, 190, "#E2E8F0", "#334155", 1.2, 6.5))
    rot_lbl = (
        "prefix state  "
        + f'<tspan font-family="{SERIF}" font-style="italic">Z</tspan>'
        + f'<tspan font-family="{SERIF}" baseline-shift="sub" font-size="8.2">1:</tspan>'
        + f'<tspan font-family="{SERIF}" font-style="italic" baseline-shift="sub" font-size="8.2">m</tspan>'
        + ", Σ"
        + f'<tspan font-family="{SERIF}" baseline-shift="sub" font-size="8.2">≤</tspan>'
        + f'<tspan font-family="{SERIF}" font-style="italic" baseline-shift="sub" font-size="8.2">m</tspan>'
    )
    s.append(rot_text(353, py + 127, rot_lbl, 12.0, "#0F172A"))
    s.append(svg_causal_icon(301, py + 251))
    s.append(TS(312, py + 255, mv("O", "", 10.5) + "(" + mv("d", "", 10.5) + sup("2", 7.2) + ") cache", 10.5, "#475569", anchor="start"))

    # Panel 2: Complementary Typicality Flows (F_innov, F_cross)
    s.append(R(414, py, 268, ph, "#F5F3FF", "#8B5CF6", 1.3, 12, False, "5,4"))
    p2_hdr = "Complementary Flows (" + mv("F", "innov", 12.0) + ", " + mv("F", "cross", 12.0) + ")"
    s.append(TS(548, py + 19, p2_hdr, 12.0, "#5B21B6", w=700))

    y_cond = py + 54
    y_flow = py + 143
    s.append(A(368, y_cond, 426, y_cond, "#7C3AED", 1.45, "mPurp"))
    h_sub = (
        f'<tspan font-family="{SERIF}" font-style="italic">H</tspan>'
        f'<tspan font-family="{SERIF}" baseline-shift="sub" font-size="7.8">&lt;</tspan>'
        f'<tspan font-family="{SERIF}" font-style="italic" baseline-shift="sub" font-size="7.8">m</tspan>'
    )
    s.append(TS(398, y_cond - 7, h_sub, 11.5, "#5B21B6", w=700))
    s.append(A(368, y_flow, 424, y_flow, "#1E293B", 1.55, "mInk"))
    s.append(TS(398, y_flow - 7, mv("Y", "m", 11.8, italic_sub=True), 11.8, "#0F172A", w=700))

    s.append(R(428, py + 32, 240, 44, "#FFFFFF", "#7C3AED", 1.2, 7.5))
    s.append(svg_flame(444, py + 54, 0.82))
    s.append(TS(554, py + 50, "causal conditioner (" + mv("F", "innov", 11.2) + ")", 11.6, "#5B21B6", w=700))
    s.append(TS(554, py + 66, "left-pad Conv1D + causal cross-attn", 10.0, "#475569"))

    s.append(ico_blob_clean(451, y_flow, 0.52))
    s.append(TS(451, py + 179, "increments", 9.8, "#475569"))
    s.append(A(476, y_flow, 490, y_flow, sw=1.4))

    s.append(R(492, py + 101, 80, 84, "#FFFFFF", "#1D4ED8", 1.2, 7.5))
    s.append(lower_tri(520, py + 110, 3, 8.0))
    s.append(TS(532, py + 155, "whiten", 11.5, "#1D4ED8", w=700))
    s.append(TS(532, py + 173, mv("L", "θ", 10.6, italic_sub=True) + sup("−1", 7.4) + " | Schur", 10.2, "#0F172A"))

    s.append(A(572, y_flow, 586, y_flow, "#1D4ED8", 1.45, "mBlue"))

    s.append(R(588, py + 101, 80, 84, "#FFFFFF", "#2563EB", 1.2, 7.5))
    s.append(svg_flame(657, py + 112, 0.68))
    s.append(spline_box(602, py + 110, 44, 29, "#2563EB", "#FFFFFF"))
    s.append(TS(628, py + 155, "8-bin RQS", 11.5, "#2563EB", w=700))
    s.append(TS(628, py + 173, "monotone " + mv("g", "θ", 10.8, italic_sub=True), 10.4, "#475569"))

    s.append(A(532, py + 76, 532, py + 99, "#7C3AED", 1.25, "mPurp", "3,2"))
    s.append(A(628, py + 76, 628, py + 99, "#7C3AED", 1.25, "mPurp", "3,2"))
    s.append(TS(524, py + 91, mv("μ", "θ", 9.8, italic_sub=True) + "," + mv("L", "θ", 9.8, italic_sub=True), 9.8, "#5B21B6", anchor="end"))
    s.append(TS(635, py + 91, "knots", 9.6, "#5B21B6", anchor="start", italic=True))

    s.append(R(428, py + 204, 240, 58, "#FFFFFF", "#CBD5E1", 1.1, 7.5, False))
    s.append(cyl_clean(454, py + 216, 23, 33, "#FDE68A", "#FFFBEB", "#B45309"))
    s.append(TS(562, py + 228, "maximum likelihood on " + mv("D", "fit", 12.0), 11.5, "#0F172A", w=700))
    s.append(TS(562, py + 247, "authentic video only (zero synthetic)", 10.2, "#475569", italic=True))

    # Panel 3: Typical-Shell & Conformal Scoring
    s.append(R(714, py, 330, ph, "#F0FDF4", "#16A34A", 1.3, 12, False, "5,4"))
    s.append(TS(879, py + 19, "Typical-Shell &amp; Conformal Scoring", 12.5, "#166534", w=700))

    s.append(A(668, y_flow, 724, y_flow, "#1E293B", 1.55, "mInk"))
    s.append(TS(687.5, y_flow - 6.5, "u", 11.6, "#0F172A", w=700, anchor="start", italic=True))
    s.append(TS(694.0, y_flow - 3.3, "m", 7.8, "#0F172A", w=700, anchor="start", italic=True))
    s.append(TS(694.0, y_flow - 11.8, "(1,2)", 7.0, "#0F172A", w=700, anchor="start"))

    s.append(big_manifold(778, y_flow, 52))
    s.append(R(724, py + 204, 114, 58, "#FFFFFF", "#86EFAC", 1.05, 7.5, False))
    for k, (col, txt) in enumerate(((BLUE, "authentic: in shell"),
                                    (RED, "over-typical core"),
                                    (RED, "atypical tail"))):
        yy = py + 219.5 + k * 16.0
        s.append(dot(733, yy - 3.5, col, 2.7))
        s.append(TS(741, yy, txt, 9.8, "#334155", anchor="start"))

    s.append(R(848, py + 32, 186, 108, "#FFFFFF", "#86EFAC", 1.15, 8.0, True))
    s.append(ico_kernel_mini(868, py + 45.5, 9.5))
    s.append(TS(884, py + 43.8, "2-D kernel &amp; gate", 11.0, "#0F766E", w=700, anchor="start"))
    c_loc_svg = (
        mv("K", "h", 10.4, italic_sub=True) + "("
        + f'<tspan font-family="{SERIF}" font-style="italic">c</tspan>'
        + f'<tspan font-family="{SERIF}" baseline-shift="sub" font-size="7.2">loc,</tspan>'
        + f'<tspan font-family="{SERIF}" font-style="italic" baseline-shift="sub" font-size="7.2">m</tspan>'
        + ") → " + mv("p", "face", 10.4) + "; " + mv("g", "m", 10.4, italic_sub=True)
    )
    s.append(TS(884, py + 57.2, c_loc_svg, 10.4, "#475569", anchor="start"))
    s.append(f'<line x1="856" y1="{py+61.5:.1f}" x2="1026" y2="{py+61.5:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')

    y_open = py + 81.5
    y_face = py + 114.5
    y_sum = (y_open + y_face) / 2.0
    s.append(P(f"M 830,{y_flow:.1f} L 839,{y_flow:.1f} L 839,{y_open:.1f} L 854,{y_open:.1f}", "#1D4ED8", 1.35, "mBlue"))
    s.append(P(f"M 839,{y_flow:.1f} L 839,{y_face:.1f} L 854,{y_face:.1f}", "#B45309", 1.35, "mAmb"))

    s.append(R(856, y_open - 10.0, 49, 20, "#EFF6FF", "#1D4ED8", 1.15, 5.0, False))
    s.append(TS(880.5, y_open + 3.6, "ψ(" + mv("z", "open", 9.8) + ")", 9.8, "#1E3A8A", w=700))
    s.append(R(856, y_face - 10.0, 49, 20, "#FEF3C7", "#B45309", 1.15, 5.0, False))
    s.append(TS(880.5, y_face + 3.6, "ψ(" + mv("z", "face", 9.8) + ")", 9.8, "#92400E", w=700))

    s.append(A(905, y_open, 922, y_open, "#1D4ED8", 1.3, ""))
    s.append(A(905, y_face, 922, y_face, "#B45309", 1.3, ""))
    s.append(svg_odot(929, y_open, 5.8, "#1D4ED8"))
    s.append(svg_odot(929, y_face, 5.8, "#B45309"))
    s.append(TS(929, y_open - 10.0, "1−" + mv("g", "m", 9.2, italic_sub=True), 9.2, "#1E40AF", w=700))
    s.append(TS(929, y_face + 14.8, mv("g", "m", 9.4, italic_sub=True), 9.4, "#92400E", w=700))

    s.append(P(f"M 935,{y_open:.1f} L 957,{y_open:.1f} L 957,{y_sum-7:.1f}", "#1E293B", 1.3, ""))
    s.append(P(f"M 935,{y_face:.1f} L 957,{y_face:.1f} L 957,{y_sum+7:.1f}", "#1E293B", 1.3, ""))
    s.append(svg_oplus(957, y_sum, 6.8, "#1E293B"))

    s.append(P(f"M 981,{py+127.5:.1f} L 957,{py+127.5:.1f} L 957,{y_sum+8.0:.1f}", "#475569", 1.05, ""))
    z_a0 = (
        f'<text x="982.5" y="{py+130.8:.1f}" text-anchor="start" font-family="{SERIF}" '
        f'font-size="9.5" font-weight="700" fill="#334155">−ψ('
        f'<tspan font-style="italic">z</tspan>'
        f'<tspan font-style="italic" dy="2.5" font-size="7.0">α</tspan>'
        f'<tspan dy="1.4" font-size="5.5">0</tspan>'
        f'<tspan dy="-3.9" font-size="9.5">)</tspan></text>'
    )
    s.append(z_a0)

    s.append(A(964, y_sum, 978, y_sum, "#1E293B", 1.35, "mInk"))
    s.append(R(980, y_sum - 11.0, 46, 22, "url(#gHero)", "#0F172A", 0.8, 11.0, True))
    s.append(TS(1003, y_sum + 4.0, mv("S", "m", 11.8, italic_sub=True), 11.8, "#FFFFFF", w=700))

    s.append(A(941, py + 140, 941, py + 149, "#1E293B", 1.4, "mInk"))
    s.append(decision_traj_card(848, py + 150, 186, 112))

    # Bottom Dock
    by = py + ph + 8
    s.append(R(102, by, 280, 36, "#F8FAFC", "#CBD5E1", 1.05, 8.5, False))
    s.append(TS(242, by + 22, "0.8 s causal steps · zero look-ahead · RTF = 0.46×", 10.6, "#334155", italic=True))

    s.append(R(414, by, 268, 36, "#FFFBEB", "#FCD34D", 1.05, 8.5, False))
    s.append(TS(548, by + 22, "strict one-class: zero synthetic clips used", 10.6, "#92400E", w=700))

    s.append(calib_three_pills(714, by, 330, py + ph))
    s.append("</svg>")
    svg_str = "\n".join(s)

    html_path = FIG_DIR / "fig1_overview.html"
    pdf_path = FIG_DIR / "fig1_overview.pdf"
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>M-CTF Architecture</title>
<style>
  @page {{ size: {W}px {H}px; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: #ffffff; }}
  svg {{ display: block; width: {W}px; height: {H}px; }}
</style></head>
<body>{svg_str}</body></html>"""
    html_path.write_text(html, encoding="utf-8")

    chrome = (
        shutil.which("google-chrome")
        or shutil.which("chromium")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    if Path(chrome).exists():
        subprocess.run(
            [chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf_path}", f"file://{html_path}"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        pdffonts = shutil.which("pdffonts")
        if pdffonts:
            fonts = subprocess.check_output([pdffonts, str(pdf_path)], text=True)
            assert "Type 3" not in fonts, f"Type-3 font detected in {pdf_path}!\n{fonts}"
        pdftoppm = shutil.which("pdftoppm")
        if pdftoppm:
            subprocess.run([pdftoppm, "-png", "-r", "300", "-singlefile", str(pdf_path), str(PREV_DIR / "fig1_overview")], check=True)
        print(f"Saved {pdf_path}")
    else:
        print(f"Wrote {html_path} (install Chrome/Chromium to export vector PDF)")


if __name__ == "__main__":
    build_fig1()

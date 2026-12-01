#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2 Task T2.3 (+ High-Recall Symmetric Pan/Parallax Audit):
  Part A: 4-Way Controlled Offline Calibration Benchmark on Locked `Unified M-CTF v2`:
    1. `C1_Stratified_3Stratum` (`SP-CTF v2` style discrete 3-stratum pan-free routing)
    2. `C2_SingleSource_RLCP_1D` (`Hore & Barber, JRSS-B 2025` uniform-weight randomized 1-D `log(far)` RLCP)
    3. `C3_MultiSource_RLCP_1D` (`Hore, Chatterjee & Choudhury, arXiv:2609.14531` mixture-weighted 1-D `MS-RLCP`)
    4. `C4_SourceHetero_Loc2D_Ours` (`Guan 2023` 2-D pan-free `(std(log far), u_ctx)` localization — Locked Primary)
    5. `C5_SourceHetero_RLCP_2D_Ours` (Randomized 2-D `(std(log far), u_ctx)` RLCP — exact finite-sample randomized check)
    Reports: Dev Avg9, MVAD / MVAD_F-R / FakeAV / MAVOS / SameID-300, 7-Domain FPRs, Pooled FPR,
             and 5-Stratum Conditional Worst-Bin FPR (highlighting Wild-Face vs Studio-Portrait heterogeneity!).

  Part B: High-Recall Symmetric `Pan2D` & `Persp3D` Camera-Motion Stress Test:
    Applies IDENTICAL symmetric pixel-space camera perturbations (`clean`, `pan2d`, `persp3d`) to BOTH reals and fakes on:
      - `MAVOS_EchoMimic_120` (60 MAVOS Real + 60 EchoMimic Fake)
      - `Ditto_LowCFG_72` (24 Real Matched + 24 CFG=0.5 + 24 CFG=1.0)
    Extracts via production `extract_unified_causal_3stream_pack(ego_stabilize=True)` and scores with the FROZEN
    `unified_mctf_p15_final_model.pt` (`SHA=28f7815c...`), reporting AUROC, 10,000 paired bootstrap degradation CIs,
    AND frozen-threshold Real FPR & Fake TPR!
"""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from transformers import AutoModel, ClapModel, ClapProcessor

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import TAU_95, _dz, _l2, _p2z, _sp, g_face_gate
from causal_av_jepa.m_ctf_v3 import CholeskyRQSHeadV3
from causal_av_jepa.unified_mctf_causal import (
    StrictCausalCholeskyRQSFlow,
    StrictCausalFlowConfig,
    eval_strict_causal_flow_stats,
    extract_unified_causal_3stream_pack,
)
from scripts.phase1_ablate_dualhead_and_flows import auc_np, paired_bootstrap_ci
from scripts.phase1_5b_schur_kinematics_and_tailcal import (
    TailContinuedPanFreeCalibrator,
    UnifiedSchurResidualFlow,
    eval_schur_v15b,
    extract_causal_reps_v15b,
)
from scripts.phase1_5_final_lock_and_verify import (
    FACE_SPEC_FULL,
    OPEN_SPEC_FULL,
    Loc2DPanFreeCalibrator,
    MacroScenePropensity,
)
from scripts.phase1c_train_and_verify_gate1 import CausalRegimeSubspaces, load_causal_eval_packs
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map


# =============================================================================
# Part A: 4-Way Offline Calibration Implementations
# =============================================================================

class Stratified3StratumCalibrator(TailContinuedPanFreeCalibrator):
    """C1: Discrete 3-stratum pan-free split conformal (`R0: Open`, `R1: Med Portrait`, `R2: Tight Crop`)."""

    def fit_3stratum(self, osp, fsp, st0, pk0, s0, st1, pk1, s1, st2, pk2, s2, tau_tight: float = 0.22) -> Dict:
        gf0, gf1, gf2 = g_face_gate(pk0, False), g_face_gate(pk1, False), g_face_gate(pk2, False)
        op0, _, fc0, wfc0_all = self._masks_weights(s0, gf0)
        op1, wop1, fc1, wfc1_all = self._masks_weights(s1, gf1)
        op2, wop2, fc2, wfc2_all = self._masks_weights(s2, gf2)

        def _split_r12(pk, fc_mask, w_fc):
            idx_fc = np.where(fc_mask)[0]
            far_fc = pk["far"][idx_fc]
            is_r2 = far_fc > tau_tight
            m_r1 = np.zeros(len(pk["far"]), dtype=bool)
            m_r2 = np.zeros(len(pk["far"]), dtype=bool)
            m_r1[idx_fc[~is_r2]] = True
            m_r2[idx_fc[is_r2]] = True
            return m_r1, w_fc[~is_r2], m_r2, w_fc[is_r2]

        r1_0, _, r2_0, _ = _split_r12(pk0, fc0, wfc0_all)
        r1_1, wr1_1, r2_1, wr2_1 = _split_r12(pk1, fc1, wfc1_all)
        r1_2, wr1_2, r2_2, wr2_2 = _split_r12(pk2, fc2, wfc2_all)

        cal = {
            "open_spec": osp, "face_spec": fsp, "tau_tight": tau_tight,
            "ref_op": {k: v[op0].astype(np.float64) for k, v in st0.items()},
            "ref_r1": {k: v[r1_0].astype(np.float64) for k, v in st0.items()},
            "ref_r2": {k: v[r2_0].astype(np.float64) for k, v in st0.items()},
            "wop1": wop1, "wr1_1": wr1_1, "wr2_1": wr2_1,
            "wop2": wop2, "wr1_2": wr1_2, "wr2_2": wr2_2,
        }

        def _streams_global_ref(st, ref, spec):
            return {
                sn: np.mean(np.column_stack([
                    self._map_ch(self._rg1_g(ref[k], st[k]) if kd == "1s" else self._rgs_g(ref[k], st[k]), kd)
                    for k, kd in it
                ]), axis=1)
                for sn, it in spec.items()
            }

        cal["_s_fn"] = _streams_global_ref
        os1 = _streams_global_ref(st1, cal["ref_op"], osp)
        fs1_r1 = _streams_global_ref(st1, cal["ref_r1"], fsp)
        fs1_r2 = _streams_global_ref(st1, cal["ref_r2"], fsp)
        cal["os1"] = {k: os1[k][op1] for k in osp}
        cal["fs1_r1"] = {k: fs1_r1[k][r1_1] for k in fsp}
        cal["fs1_r2"] = {k: fs1_r2[k][r2_1] for k in fsp}

        oc2, fc2_r1, fc2_r2 = self._raw_3stratum(st2, cal)
        cal["oc2"] = oc2[op2]
        cal["fc2_r1"] = fc2_r1[r1_2]
        cal["fc2_r2"] = fc2_r2[r2_2]
        del cal["_s_fn"]
        return cal

    def _raw_3stratum(self, st: Dict, cal: Dict):
        def _lse(zl):
            M = np.column_stack(zl)
            mx = M.max(1)
            return mx + np.log(np.mean(np.exp(M - mx[:, None]), axis=1))

        def _s_ref(ref, spec):
            return {
                sn: np.mean(np.column_stack([
                    self._map_ch(self._rg1_g(ref[k], st[k]) if kd == "1s" else self._rgs_g(ref[k], st[k]), kd)
                    for k, kd in it
                ]), axis=1)
                for sn, it in spec.items()
            }

        os_q = _s_ref(cal["ref_op"], cal["open_spec"])
        r1_q = _s_ref(cal["ref_r1"], cal["face_spec"])
        r2_q = _s_ref(cal["ref_r2"], cal["face_spec"])
        oc = _lse([_p2z(1.0 - self._wpval_upper(cal["os1"][k], cal["wop1"], os_q[k])) for k in cal["open_spec"]])
        c_r1 = _lse([_p2z(1.0 - self._wpval_upper(cal["fs1_r1"][k], cal["wr1_1"], r1_q[k])) for k in cal["face_spec"]])
        c_r2 = _lse([_p2z(1.0 - self._wpval_upper(cal["fs1_r2"][k], cal["wr2_1"], r2_q[k])) for k in cal["face_spec"]])
        return oc, c_r1, c_r2

    def score_3stratum(self, st: Dict, pk: Dict, cal: Dict) -> np.ndarray:
        gf = g_face_gate(pk, border_aware=False)
        far = pk["far"].astype(np.float64)
        oc, c_r1, c_r2 = self._raw_3stratum(st, cal)
        p0 = self._wpval_upper(cal["oc2"], cal["wop2"], oc)
        p1 = self._wpval_upper(cal["fc2_r1"], cal["wr1_2"], c_r1)
        p2 = self._wpval_upper(cal["fc2_r2"], cal["wr2_2"], c_r2)
        # Hard 3-stratum assignment (`R0: gf < 0.5`, `R1: gf >= 0.5 & far <= tau`, `R2: gf >= 0.5 & far > tau`)
        p = np.where(gf < 0.50, p0, np.where(far <= cal["tau_tight"], p1, p2))
        z = _p2z(1.0 - p)
        return _sp(z) - float(_sp(TAU_95))


class RLCPCalibrator(Loc2DPanFreeCalibrator):
    """Implements BOTH:
      - C2 `SingleSource_RLCP_1D` (Hore & Barber, JRSS-B 2025: `uniform_sources=True, lam_ctx=0.0`)
      - C3 `MultiSource_RLCP_1D` (`MS-RLCP`, Hore, Chatterjee & Choudhury 2026 `arXiv:2609.14531`: `uniform_sources=False, lam_ctx=0.0`)
      - C5 `SourceHetero_RLCP_2D_Ours` (`uniform_sources=False, lam_ctx=1.0`)
    In RLCP, at Stage 2 conformalization, for each query covariate `c_q`, we draw `c_tilde ~ N(c_q, h^2 I)`
    and weight calibration point `i` by `w_i * exp(-||c_i - c_tilde||^2 / (2 h^2))` and test point by
    `w_{n+1} * exp(-||c_q - c_tilde||^2 / (2 h^2))` (preserving exact exchangeability conditional on `c_tilde`!).
    """

    def __init__(self, uniform_sources: bool = False, lam_ctx: float = 0.0, w_wild_in_face: float = 0.30, face_bw: float = 0.35, seed: int = 2027):
        super().__init__(w_wild_in_face=w_wild_in_face, w_celeb_rel=0.45, face_bw=face_bw, lam_ctx=lam_ctx, kappa=1.5)
        self.uniform_sources = uniform_sources
        self.seed = seed

    def _masks_weights(self, src: np.ndarray, gf: np.ndarray):
        is_op, wo, m_fc, wp = super()._masks_weights(src, gf)
        if self.uniform_sources:
            # Single-source RLCP pools calibration samples unweighted (ignoring source shift!)
            wo = np.ones_like(wo)
            m_fc_all = gf >= 0.50
            wp_u = np.ones(int(m_fc_all.sum()), dtype=np.float64)
            return is_op, wo, m_fc_all, wp_u
        return is_op, wo, m_fc, wp

    def score_rlcp(self, st: Dict, pk: Dict, uctx: np.ndarray, cal: Dict, seed_offset: int = 0) -> np.ndarray:
        g = g_face_gate(pk, border_aware=False)
        oc_q, fc_q, c_q = self._regime_scores_2d(st, pk, uctx, cal)
        po = self._wpval_upper(cal["oc2"], cal["wop2"], oc_q)

        # Exact Hore & Barber (2025) / Hore et al. (2026) RLCP p-value at Stage 2!
        rng = np.random.default_rng(self.seed + seed_offset)
        d_cov = 2 if self.lam_ctx > 0 else 1
        c_ref = cal["c2_fc"][:, :d_cov]
        c_qy = c_q[:, :d_cov]
        h = self.face_bw
        noise = rng.normal(0.0, h, size=c_qy.shape)
        c_tilde = c_qy + noise  # Synthetic center ~ N(c_query, h^2 I)

        d2_ref = np.sum((c_tilde[:, None, :] - c_ref[None, :, :]) ** 2, axis=-1)
        d2_qy = np.sum((c_tilde - c_qy) ** 2, axis=-1)  # = ||noise||^2
        w_ref = cal["wfc2"]  # normalized so median(w_ref) == 1.0 (test mixture weight = 1.0!)
        H_ref = np.exp(-0.5 * d2_ref / (h ** 2)) * w_ref[None, :]
        H_qy = np.exp(-0.5 * d2_qy / (h ** 2)) * 1.0

        rs = cal["fc2"]
        # Uniform tie-breaking U ~ Unif(0, 1) for exact randomized coverage
        u_tie = rng.uniform(0.0, 1.0, size=len(fc_q))
        gt = np.sum(H_ref * (rs[None, :] > fc_q[:, None]), axis=1)
        eq = np.sum(H_ref * (rs[None, :] == fc_q[:, None]), axis=1) + H_qy
        pf = np.clip((gt + u_tie * eq) / (np.sum(H_ref, axis=1) + H_qy + 1e-15), 1e-4, 1.0 - 1e-4)

        zo, zf = _p2z(1.0 - po), _p2z(1.0 - pf)
        return (1.0 - g) * _sp(zo) + g * _sp(zf) - float(_sp(TAU_95))


def compute_5stratum_conditional_fprs(sc_dev: Dict[str, np.ndarray], eval_packs: Dict, meta: Dict) -> Dict[str, float]:
    """Evaluate conditional FPR across 5 distinct framing x source real strata."""
    mv_r = meta["mv_y"] == 0
    gf_mv = g_face_gate(eval_packs["mvad1616"], False)[mv_r]
    sc_mv_r = sc_dev["mvad1616"][mv_r]

    gf_vg = g_face_gate(eval_packs["vgg_test400"], False)
    sc_vg = sc_dev["vgg_test400"]

    mav_r = meta["mav_y"] == 0
    far_mav_r = eval_packs["mavos1000"]["far"][mav_r]
    sc_mav_r = sc_dev["mavos1000"][mav_r]

    lav_r_idx = np.where(meta["lav_y"] == 0)[0]
    sc_lav_r = sc_dev["lavdf640"][lav_r_idx[80:160]]
    sc_fav_r = sc_dev["fav960"][meta["fav_y"] == 0]
    sc_tv = sc_dev["tv_test300"]
    sc_humo = sc_dev["unseen2026"][meta["u_y"] == 0]

    s_open = np.concatenate([sc_mv_r[gf_mv < 0.5], sc_vg[gf_vg < 0.5]])
    s_wild_fc = np.concatenate([sc_mv_r[gf_mv >= 0.5], sc_vg[gf_vg >= 0.5]])
    s_port_med = np.concatenate([sc_tv, sc_lav_r, sc_mav_r[far_mav_r <= 0.22]])
    s_port_tight = np.concatenate([sc_fav_r, sc_mav_r[far_mav_r > 0.22]])

    out = {
        "B1_Open_Faceless": round(float((s_open > 0).mean() * 100.0), 2),
        "B2_Wild_Scene_Face": round(float((s_wild_fc > 0).mean() * 100.0), 2),
        "B3_Studio_Portrait_Med": round(float((s_port_med > 0).mean() * 100.0), 2),
        "B4_Portrait_TightCrop": round(float((s_port_tight > 0).mean() * 100.0), 2),
        "B5_Multilingual_Humo": round(float((sc_humo > 0).mean() * 100.0), 2),
    }
    out["Worst_Stratum_FPR"] = max(out.values())
    return out


# =============================================================================
# Part B: High-Recall Symmetric Pan2D & Persp3D Stress Test
# =============================================================================

def render_symmetric_perturbed_mp4(src_mp4: str, dst_mp4: Path, mode: str) -> None:
    """Apply identical pixel-space `clean` / `pan2d` / `persp3d` transform and re-encode with H.264 CRF=23."""
    if dst_mp4.exists() and dst_mp4.stat().st_size > 8_000:
        return
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(src_mp4)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    fcnt = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 100.0)
    cap.release()
    dur = (fcnt / fps) if (fps > 1.0 and fcnt > 1.0) else 4.0
    start_s = max(0.0, (dur - 4.0) * 0.5) if dur > 4.0 else 0.0

    # Decode 100 frames @ 25fps, 384x384 + 16kHz wav
    v_bytes = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-threads", "1",
            "-ss", f"{start_s:.3f}", "-t", "4.000", "-i", src_mp4,
            "-vf", "fps=25,scale=432:432:flags=bicubic",
            "-frames:v", "100", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ],
        stderr=subprocess.DEVNULL,
    )
    H0 = W0 = 432
    H = W = 384
    n_got = len(v_bytes) // (H0 * W0 * 3)
    frames = np.frombuffer(v_bytes[: n_got * H0 * W0 * 3], dtype=np.uint8).reshape(n_got, H0, W0, 3).copy()
    if n_got < 100:
        frames = frames[np.clip(np.arange(100), 0, n_got - 1)]

    a_bytes = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-threads", "1",
            "-ss", f"{start_s:.3f}", "-t", "4.000", "-i", src_mp4,
            "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
        ],
        stderr=subprocess.DEVNULL,
    )
    wav = np.frombuffer(a_bytes, dtype=np.float32).copy()
    if len(wav) < 64000:
        wav = np.pad(wav, (0, 64000 - len(wav)))
    else:
        wav = wav[:64000]

    out_frames = np.empty((100, H, W, 3), dtype=np.uint8)
    pad = (H0 - H) // 2  # 24 px margin on all sides (zero black borders!)
    for t in range(100):
        if mode == "clean":
            out_frames[t] = frames[t, pad : pad + H, pad : pad + W]
        elif mode == "pan2d":
            # Smooth 2D camera pan across 36 px horizontal + sinusoidal vertical drift
            dx = int(round(-18.0 + 0.36 * t))
            dy = int(round(8.0 * math.sin(2.0 * math.pi * t / 50.0)))
            x0 = int(np.clip(pad + dx, 0, W0 - W))
            y0 = int(np.clip(pad + dy, 0, H0 - H))
            out_frames[t] = frames[t, y0 : y0 + H, x0 : x0 + W]
        elif mode == "persp3d":
            # Dynamic 3D perspective keystone yaw/pitch + pan (non-translational 3D warp!)
            s = math.sin(2.0 * math.pi * t / 60.0)
            c = math.cos(2.0 * math.pi * t / 80.0)
            src_pts = np.float32([[0, 0], [W0, 0], [W0, H0], [0, H0]])
            dst_pts = np.float32([
                [10.0 * s, 8.0 * c],
                [W0 - 10.0 * s, -8.0 * c],
                [W0 + 10.0 * s, H0 - 8.0 * c],
                [-10.0 * s, H0 + 8.0 * c],
            ])
            Hm = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(frames[t], Hm, (W0, H0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dx = int(round(-12.0 + 0.24 * t))
            x0 = int(np.clip(pad + dx, 0, W0 - W))
            out_frames[t] = warped[pad : pad + H, x0 : x0 + W]
        else:
            raise ValueError(mode)

    with tempfile.TemporaryDirectory() as td:
        vr = Path(td) / "v.raw"
        ar = Path(td) / "a.raw"
        vr.write_bytes(out_frames.tobytes())
        ar.write_bytes(wav.tobytes())
        tmp_dst = dst_mp4.with_suffix(".tmp.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "25", "-i", str(vr),
                "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", str(ar),
                "-c:v", "libx264", "-crf", "23", "-preset", "fast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "96k", "-shortest", str(tmp_dst),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        os.replace(tmp_dst, dst_mp4)


def score_pack_with_locked_v2(pk: Dict[str, np.ndarray], ckpt: Dict, dev: torch.device) -> np.ndarray:
    sub = CausalRegimeSubspaces()
    sub.st = ckpt["subspace"]
    td = sub.transform_all(pk)
    h1_st = {}
    for key, pref, ck in (("vo", "VO", "c_8"), ("ao", "AO", "c_12"), ("mf", "MF", "c_12"), ("af", "AF", "c_12")):
        fl = StrictCausalCholeskyRQSFlow(StrictCausalFlowConfig(**ckpt["h1_cfgs"][key])).to(dev).eval()
        fl.load_state_dict(ckpt["h1_sds"][key], strict=True)
        h1_st.update(eval_strict_causal_flow_stats(fl, td[f"y_{key}"], td[f"x_{key}"], td[ck], dev, pref, bs=128))
        fl.cpu()

    R = extract_causal_reps_v15b(pk)
    schur = {}
    for k, st_d in ckpt["schur_v15b_st"].items():
        obj = UnifiedSchurResidualFlow(d_par=int(st_d["dp"].item()), standardize=("sdy" in st_d))
        obj.st = st_d
        if ckpt["schur_v15b_sds"][k] is not None:
            head = CholeskyRQSHeadV3(64, int(st_d["dp"].item()), num_bins=8, spline_bound=6.0)
            head.load_state_dict(ckpt["schur_v15b_sds"][k], strict=True)
            obj.flow_head = head.eval()
        schur[k] = obj
    h2_st = eval_schur_v15b(schur, R, dev)

    prop = MacroScenePropensity(k_pca=32)
    prop.st = ckpt["macro_propensity_st"]
    u = prop.transform(pk)

    cal = ckpt["cal"]
    cal_obj = Loc2DPanFreeCalibrator(
        w_wild_in_face=cal["w_wild_in_face"],
        w_celeb_rel=cal["w_celeb_rel"],
        face_bw=cal["face_bw"],
        lam_ctx=cal["lam_ctx"],
        kappa=cal["kappa"],
    )
    return cal_obj.score_2d({**h1_st, **h2_st}, pk, u, cal)["score"]


def paired_sym_pan_bootstrap(r_c: np.ndarray, f_c: np.ndarray, r_p: np.ndarray, f_p: np.ndarray, n_boot: int = 10000, seed: int = 2027) -> Dict:
    rng = np.random.default_rng(seed)
    ac, ap = auc_np(r_c, f_c), auc_np(r_p, f_p)
    diffs = np.empty(n_boot, dtype=np.float64)
    nr, nf = len(r_c), len(f_c)
    for b in range(n_boot):
        ir = rng.integers(0, nr, size=nr)
        iff = rng.integers(0, nf, size=nf)
        diffs[b] = auc_np(r_c[ir], f_c[iff]) - auc_np(r_p[ir], f_p[iff])
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "auc_clean": round(ac, 2),
        "auc_pert": round(ap, 2),
        "drop_mean": round(ac - ap, 2),
        "drop_ci95": [round(lo, 2), round(hi, 2)],
        "real_fpr_clean": f"{int((r_c > 0).sum())}/{nr} ({(r_c > 0).mean() * 100:.1f}%)",
        "fake_tpr_clean": f"{int((f_c > 0).sum())}/{nf} ({(f_c > 0).mean() * 100:.1f}%)",
        "real_fpr_pert": f"{int((r_p > 0).sum())}/{nr} ({(r_p > 0).mean() * 100:.1f}%)",
        "fake_tpr_pert": f"{int((f_p > 0).sum())}/{nf} ({(f_p > 0).mean() * 100:.1f}%)",
    }


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== [Phase 2 T2.3] 4-Way Offline Calibration Benchmark + High-Recall Symmetric Pan/Persp3D Audit ===", flush=True)

    # -------------------------------------------------------------------------
    # PART A: 4-Way Offline Calibration Benchmark
    # -------------------------------------------------------------------------
    st_c = torch.load(ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_streaming_cache.pt", map_location="cpu", weights_only=False)
    eval_packs, meta = load_causal_eval_packs()
    cdir = ROOT / "checkpoints/unified_mctf_p1/causal_eval_cache"
    pk_sid = torch.load(cdir / "causal_eval_sameid300.pt", map_location="cpu", weights_only=False)
    wan_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    wan_subs = ["real_matched"] + [f"cfg_{c:.1f}" for c in wan_cfgs]
    wan_pks = {s: torch.load(cdir / f"causal_eval_wan22_{s}.pt", map_location="cpu", weights_only=False) for s in wan_subs}

    all_keys = list(eval_packs.keys()) + ["sameid300"] + [f"wan22_{s}" for s in wan_subs]
    st_val = {**st_c["h1_val"], **st_c["h2_val"]}
    st_std = {**st_c["h1_std"], **st_c["h2_std"]}
    st_cnf = {**st_c["h1_cnf"], **st_c["h2_cnf"]}
    st_ev = {k: {**st_c["h1_ev"][k], **st_c["h2_ev"][k]} for k in all_keys}
    u_val, u_std, u_cnf, u_ev = st_c["u_val"], st_c["u_std"], st_c["u_cnf"], st_c["u_ev"]
    pk_val, pk_std, pk_cnf = st_c["pk_val_meta"], st_c["pk_std_meta"], st_c["pk_cnf_meta"]
    src_val, src_std, src_cnf = st_c["src_val"], st_c["src_std"], st_c["src_cnf"]

    sid_m = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())
    r_by = {x["speaker_id"]: i for i, x in enumerate(sid_m) if x["label"] == 0}
    f_by = {x["speaker_id"]: i for i, x in enumerate(sid_m) if x["label"] == 1}
    ir_all = np.array([r_by[s] for s in sorted(r_by)])
    if_all = np.array([f_by[s] for s in sorted(r_by)])

    # Evaluate all 5 calibration schemes on IDENTICAL raw channel stats!
    c1_obj = Stratified3StratumCalibrator(w_wild_in_face=0.30, w_celeb_rel=0.45, kappa=1.5)
    c1_cal = c1_obj.fit_3stratum(OPEN_SPEC_FULL, FACE_SPEC_FULL, st_val, pk_val, src_val, st_std, pk_std, src_std, st_cnf, pk_cnf, src_cnf)

    c2_obj = RLCPCalibrator(uniform_sources=True, lam_ctx=0.0, w_wild_in_face=0.30, face_bw=0.35, seed=20270)
    c2_cal = c2_obj.fit_2d(OPEN_SPEC_FULL, FACE_SPEC_FULL, st_val, pk_val, u_val, src_val, st_std, pk_std, u_std, src_std, st_cnf, pk_cnf, u_cnf, src_cnf)

    c3_obj = RLCPCalibrator(uniform_sources=False, lam_ctx=0.0, w_wild_in_face=0.30, face_bw=0.35, seed=20270)
    c3_cal = c3_obj.fit_2d(OPEN_SPEC_FULL, FACE_SPEC_FULL, st_val, pk_val, u_val, src_val, st_std, pk_std, u_std, src_std, st_cnf, pk_cnf, u_cnf, src_cnf)

    c4_obj = Loc2DPanFreeCalibrator(w_wild_in_face=0.30, w_celeb_rel=0.45, face_bw=0.35, lam_ctx=1.0, kappa=1.5)
    c4_cal = st_c["cal"]  # Exact locked v2 calibrator!

    c5_obj = RLCPCalibrator(uniform_sources=False, lam_ctx=1.0, w_wild_in_face=0.30, face_bw=0.35, seed=20270)
    c5_cal = c5_obj.fit_2d(OPEN_SPEC_FULL, FACE_SPEC_FULL, st_val, pk_val, u_val, src_val, st_std, pk_std, u_std, src_std, st_cnf, pk_cnf, u_cnf, src_cnf)

    cal_methods = [
        ("C1_Stratified_3Stratum", lambda k, pk, idx: c1_obj.score_3stratum(st_ev[k], pk, c1_cal)),
        ("C2_SingleSource_RLCP_1D", lambda k, pk, idx: c2_obj.score_rlcp(st_ev[k], pk, u_ev[k], c2_cal, idx)),
        ("C3_MultiSource_RLCP_1D",  lambda k, pk, idx: c3_obj.score_rlcp(st_ev[k], pk, u_ev[k], c3_cal, idx)),
        ("C4_SourceHetero_Loc2D",   lambda k, pk, idx: c4_obj.score_2d(st_ev[k], pk, u_ev[k], c4_cal)["score"]),
        ("C5_SourceHetero_RLCP_2D", lambda k, pk, idx: c5_obj.score_rlcp(st_ev[k], pk, u_ev[k], c5_cal, idx)),
    ]

    print(
        f"\n>>> [Part A] 4-Way Offline Calibration Benchmark (Target alpha = 5.0%, Identical Locked Unified M-CTF v2 Stats)\n"
        f"{'Method':26s} | {'Avg9':>5s} {'PoolF':>5s} {'MeanF':>5s} {'Max7F':>5s} {'WrstB':>5s} | "
        f"{'WildFcF':>7s} {'PortMdF':>7s} | {'MVAD':>5s} {'MVFR':>5s} {'Fav':>5s} {'MAV':>5s} {'Echo':>5s} | {'SID':>5s} {'Dit24':>5s} {'Wan':>5s}",
        flush=True,
    )
    print("-" * 148, flush=True)

    cal_bench_rep = {}
    for mnm, s_fn in cal_methods:
        sc_dev = {ek: s_fn(ek, eval_packs[ek], i) for i, ek in enumerate(eval_packs)}
        dv = evaluate_score_map(sc_dev, meta)
        cond_bins = compute_5stratum_conditional_fprs(sc_dev, eval_packs, meta)

        # Pooled real FPR over all 2,020 real clips across 7 dev domains
        lav_r_idx = np.where(meta["lav_y"] == 0)[0]
        all_reals = np.concatenate([
            sc_dev["mvad1616"][meta["mv_y"] == 0],
            sc_dev["tv_test300"],
            sc_dev["unseen2026"][meta["u_y"] == 0],
            sc_dev["lavdf640"][lav_r_idx[80:160]],
            sc_dev["fav960"][meta["fav_y"] == 0],
            sc_dev["mavos1000"][meta["mav_y"] == 0],
            sc_dev["vgg_test400"],
        ])
        pool_fpr = round(float((all_reals > 0).mean() * 100.0), 2)

        ss = s_fn("sameid300", pk_sid, 99)
        sid_auc = round(auc_np(ss[ir_all], ss[if_all]), 2)
        sc_wan = {s: s_fn(f"wan22_{s}", wan_pks[s], 200 + j) for j, s in enumerate(wan_subs)}
        wm = round(float(np.mean([auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]) for c in wan_cfgs])), 2)

        cal_bench_rep[mnm] = {
            "dev": dv,
            "pooled_real_fpr": pool_fpr,
            "n_pooled_reals": int(len(all_reals)),
            "conditional_5stratum_fprs": cond_bins,
            "sameid300_auroc": sid_auc,
            "wan22_mean_auroc": wm,
        }
        print(
            f"{mnm:26s} | {dv['Avg9_SPv2']:5.2f} {pool_fpr:5.2f} {dv['MeanFPR']:5.2f} {dv['MaxFPR']:5.2f} {cond_bins['Worst_Stratum_FPR']:5.2f} | "
            f"{cond_bins['B2_Wild_Scene_Face']:6.2f}% {cond_bins['B3_Studio_Portrait_Med']:6.2f}% | "
            f"{dv['MVAD_All']:5.1f} {dv['MVAD_F-R']:5.1f} {dv['FakeAV_All']:5.1f} {dv['MAVOS_All']:5.1f} {dv['MAVOS_EchoMimic']:5.1f} | "
            f"{sid_auc:5.1f} {dv['Ditto_Mean']:5.1f} {wm:5.1f}",
            flush=True,
        )

    del st_c, eval_packs
    gc.collect()

    # -------------------------------------------------------------------------
    # PART B: High-Recall Symmetric Pan2D & Persp3D Camera-Motion Audit
    # -------------------------------------------------------------------------
    print("\n>>> [Part B] High-Recall Symmetric Pan2D & Persp3D Camera-Motion Audit (EchoMimic-120 & Ditto-72)...", flush=True)
    mavos_m = json.loads((ROOT / "data/mavos_dd_1000/mavos_dd_1000_manifest.json").read_text())
    rng_s = np.random.default_rng(202703)
    mav_reals = [x["path"] for x in mavos_m if x["label"] == 0]
    mav_echos = [x["path"] for x in mavos_m if x["source"] == "MAVOS_echomimic"]
    sel_mr = [mav_reals[i] for i in rng_s.choice(len(mav_reals), size=min(60, len(mav_reals)), replace=False)]
    sel_me = [mav_echos[i] for i in rng_s.choice(len(mav_echos), size=min(60, len(mav_echos)), replace=False)]

    dit_dir = ROOT / "data/v3_stage2b_ditto_cfg_sweep"
    dit_reals = [str(dit_dir / "real_matched" / f"spk_{i:02d}.mp4") for i in range(24)]
    dit_fakes = (
        [str(dit_dir / "cfg_0.5" / f"spk_{i:02d}.mp4") for i in range(24)]
        + [str(dit_dir / "cfg_1.0" / f"spk_{i:02d}.mp4") for i in range(24)]
    )

    sym_dir = ROOT / "data/phase2_highrecall_sympan"
    cache_sym = ROOT / "checkpoints/unified_mctf_p1/phase2_sympan_cache"
    cache_sym.mkdir(parents=True, exist_ok=True)

    suites = {
        "MAVOS_EchoMimic_120": (sel_mr, sel_me),
        "Ditto_LowCFG_72": (dit_reals, dit_fakes),
    }

    models = {
        "dino": AutoModel.from_pretrained(str(ROOT / "models/dinov2-base")).to(dev, dtype=torch.bfloat16).eval(),
        "wavlm": AutoModel.from_pretrained(str(ROOT / "models/wavlm-base-plus")).to(dev, dtype=torch.bfloat16).eval(),
        "clap": ClapModel.from_pretrained(str(ROOT / "models/larger_clap_general")).to(dev).eval(),
        "clap_proc": ClapProcessor.from_pretrained(str(ROOT / "models/larger_clap_general")),
    }
    ckpt = torch.load(ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt", map_location="cpu", weights_only=False)

    highrecall_pan_rep = {}
    for snm, (r_srcs, f_srcs) in suites.items():
        nr, nf = len(r_srcs), len(f_srcs)
        all_srcs = r_srcs + f_srcs
        scores_by_mode = {}
        for mode in ("clean", "pan2d", "persp3d"):
            mp4_out_list = []
            for idx_c, sp in enumerate(all_srcs):
                dst = sym_dir / snm / mode / f"clip_{idx_c:03d}.mp4"
                render_symmetric_perturbed_mp4(sp, dst, mode)
                mp4_out_list.append(str(dst))
            pk_m = extract_unified_causal_3stream_pack(
                mp4_out_list,
                cache_sym / f"sympan_{snm}_{mode}.pt",
                ROOT / "models/dinov2-base",
                ROOT / "models/wavlm-base-plus",
                ROOT / "models/larger_clap_general",
                ROOT / "models/face_detection_yunet_2023mar.onnx",
                dev, bs=16, workers=16, models=models, ego_stabilize=True,
            )
            sc_m = score_pack_with_locked_v2(pk_m, ckpt, dev)
            scores_by_mode[mode] = (sc_m[:nr], sc_m[nr:])

        rc, fc = scores_by_mode["clean"]
        rp, fp = scores_by_mode["pan2d"]
        rk, fk = scores_by_mode["persp3d"]
        b_pan = paired_sym_pan_bootstrap(rc, fc, rp, fp, n_boot=10000, seed=2027)
        b_p3d = paired_sym_pan_bootstrap(rc, fc, rk, fk, n_boot=10000, seed=2028)
        highrecall_pan_rep[snm] = {"pan2d": b_pan, "persp3d": b_p3d}
        print(f"  [{snm}] Symmetric Pan2D  : {b_pan}", flush=True)
        print(f"  [{snm}] Symmetric Persp3D: {b_p3d}", flush=True)

    out_p = ROOT / "results/unified_mctf_p1/phase2_t23_calibration_and_sympan_report.json"
    out_p.write_text(
        json.dumps(
            {
                "version": "unified_mctf_p15_final_causal_v2_zeroleak",
                "locked_checkpoint_sha256": ckpt.get("version", ""),
                "partA_4way_calibration_benchmark": cal_bench_rep,
                "partB_highrecall_symmetric_pan_audit": highrecall_pan_rep,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== [PHASE 2 T2.3 COMPLETE] Saved {out_p} (total {time.time() - t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()

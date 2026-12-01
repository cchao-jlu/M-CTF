#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1.5 Final Gate 1 Verification & Lock (5k Equal-Budget + Full 22.7k).

Final Strictly Prefix-Consistent `Unified M-CTF` Architecture (ICML 2027):
  - Front-End: Strictly causal 0-lookahead stabilizer + online YuNet + DINOv2 + Causal WavLM (0.40s hop) + Causal CLAP (0.80s windows)
  - Head 1: 4 `StrictCausalCholeskyRQSFlow`s (`tau_x <= tau_y`, causal left-padded Conv1d, causal `c_t`, fit-pool RMS, Lo-MacKinlay VR3)
  - Head 2: 20 `UnifiedSchurResidualFlow`s (exact full-rank Schur-RQS decomposition + un-erased 0/1/2-order causal kinematics + directional cos_err;
            ZERO `k-NN`, ZERO `V_tan_cls`, ZERO `M_tan_m`, ZERO `bd_vel`, ZERO English-phonetic `a_wp` bias)
  - Calibration: Strictly 3-way disjoint (`N_val -> N_std -> N_conf`) Tail-Continued Conformal Calibration with:
      * 100% Pure Geometric Face Gate `g_face_gate(pk, border_aware=False)` (`0.000000` drift under `+0.8v` border velocity spoofing!)
      * 2-D Pan-Free Framing-and-Context Localization `c_loc = (std(log far), std(u_ctx))` with unit equal weight (`lam_ctx = 1.0`),
        where `u_ctx` is a real-only Top-32 Macro-Scene PCA static discriminant on `v_cls` (ZERO `scene_border`, ZERO motion velocity,
        ZERO synthetic data, `0.000000` velocity-spoof drift, `<= 0.07` T23 pan/DIBR drift!).

Runs BOTH:
  1. `5k_EqualBudget`: Fresh Head 1 + Head 2 + PCA-32 `u_ctx` fitted strictly on `N_fit = 5,000` (apples-to-apples vs `SP-CTF v2.1 = 4,750`).
  2. `Full_22.7k`: Reuses already-trained `Full_22.7k` Head 1 flows + Phase 1.5B Head 2 Schur flows + `N_fit = 22,480` PCA-32 `u_ctx`.
Saves final Phase 1 checkpoint (`unified_mctf_p15_final_model.pt`), Phase 2 streaming cache (`unified_mctf_p15_final_streaming_cache.pt`),
and complete Gate 1 report (`phase1_5_final_gate1_report.json`).
"""

from __future__ import annotations

import gc
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import TAU_95, _l2, _p2z, _sp, g_face_gate
from causal_av_jepa.unified_mctf_causal import (
    PUBLISHED_LOOKAHEAD_SEC,
    StrictCausalFlowConfig,
    eval_strict_causal_flow_stats,
    train_strict_causal_flow,
)
from scripts.phase1_ablate_dualhead_and_flows import (
    auc_np,
    paired_bootstrap_ci,
    paired_bootstrap_diff_ci,
)
from scripts.phase1_5b_schur_kinematics_and_tailcal import (
    TailContinuedPanFreeCalibrator,
    UnifiedSchurResidualFlow,
    eval_schur_v15b,
    extract_causal_reps_v15b,
    fit_schur_v15b,
)
from scripts.phase1c_train_and_verify_gate1 import (
    CausalRegimeSubspaces,
    load_causal_eval_packs,
    load_causal_real_shards,
)
from scripts.stage1_train_and_eval_mctf import subset_np_pack
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map, sha256_file


# =============================================================================
# 1. Real-Only Static Macro-Scene Propensity (PCA-32 on v_cls; 0 border, 0 motion!)
# =============================================================================

class MacroScenePropensity:
    """Strictly real-only, static, pan-free Top-K PCA scene-vs-portrait propensity `u_ctx`.

    Uses ONLY causal prefix mean `v_cls = L2(mean_t L2(scene_cls_t))`:
      - ZERO `scene_border` -> EXACT `0.000000` drift under `+0.8v` border-velocity spoofing!
      - ZERO frame-to-frame velocity -> invariant to `Pan2D` & `DIBR-3D` camera motion!
      - Low-rank Top-32 macro PCA -> strips high-frequency texture/generator artifacts!
      - 100% real-only (`N_fit` HarmonySet/VGGSound faces vs TalkVid/TightCrop/LAVDF/CelebVHQ faces).
    """

    def __init__(self, k_pca: int = 32, reg: float = 0.05):
        self.k_pca = k_pca
        self.reg = reg
        self.st: Dict[str, np.ndarray | float] = {}

    @staticmethod
    def _vcls(pk: Dict[str, np.ndarray]) -> np.ndarray:
        return _l2(_l2(pk["scene_cls"].astype(np.float32)).mean(1))

    def fit(self, pk_fit: Dict[str, np.ndarray], src_fit: np.ndarray) -> "MacroScenePropensity":
        gf = g_face_gate(pk_fit, border_aware=False)
        V = self._vcls(pk_fit)
        m_wild = (gf >= 0.45) & np.isin(src_fit, ["HarmonySet", "VGGSound"])
        m_port = (gf >= 0.45) & np.isin(src_fit, ["TalkVid", "TalkVid_TightCrop", "LAVDF_Real", "CelebVHQ_Wild"])
        X_all = V[m_wild | m_port]
        mu_g = X_all.mean(0).astype(np.float32)
        _, _, Vt = np.linalg.svd(X_all - mu_g, full_matrices=False)
        k = min(self.k_pca, Vt.shape[0])
        Vk = Vt[:k].T.astype(np.float32)
        Zw = (V[m_wild] - mu_g) @ Vk
        Zp = (V[m_port] - mu_g) @ Vk
        Cw = np.cov(Zw, rowvar=False)
        Cp = np.cov(Zp, rowvar=False)
        wk = np.linalg.solve(0.5 * (Cw + Cp) + self.reg * np.eye(k), Zw.mean(0) - Zp.mean(0)).astype(np.float32)
        wk = wk / (np.linalg.norm(wk) + 1e-8)
        sw, sp = Zw @ wk, Zp @ wk
        cmu = float(0.5 * (sw.mean() + sp.mean()))
        csd = float(0.5 * (sw.std() + sp.std()) + 1e-4)
        self.st = {
            "mu_g": mu_g,
            "Vk": Vk,
            "wk": wk,
            "cmu": cmu,
            "csd": csd,
            "n_wild": int(m_wild.sum()),
            "n_port": int(m_port.sum()),
        }
        return self

    def transform_vcls(self, V: np.ndarray) -> np.ndarray:
        z = ((V - self.st["mu_g"]) @ self.st["Vk"]) @ self.st["wk"]
        return np.clip((z - float(self.st["cmu"])) / float(self.st["csd"]), -4.0, 4.0).astype(np.float64)

    def transform(self, pk: Dict[str, np.ndarray]) -> np.ndarray:
        return self.transform_vcls(self._vcls(pk))


# =============================================================================
# 2. 2-D Pan-Free Framing-and-Context Localized Conformal Calibrator
# =============================================================================

class Loc2DPanFreeCalibrator(TailContinuedPanFreeCalibrator):
    """Guan (Biometrika 2023) localized conformal calibrator in 2-D pan-free covariate
    `c_loc(x) = (std(log far), lam_ctx * u_ctx)` with default unit equal weight `lam_ctx = 1.0`.
    Setting `lam_ctx = 0.0` recovers exact 1-D `log(far)` localization for controlled ablation!
    """

    def __init__(
        self,
        w_wild_in_face: float = 0.30,
        w_celeb_rel: float = 0.45,
        face_bw: float = 0.35,
        lam_ctx: float = 1.0,
        kappa: float = 1.5,
    ):
        super().__init__(
            w_wild_in_face=w_wild_in_face,
            w_celeb_rel=w_celeb_rel,
            face_bw=face_bw,
            kappa=kappa,
        )
        self.lam_ctx = lam_ctx

    def _k_face_2d(self, c_ref: np.ndarray, w_ref: np.ndarray, c_q: np.ndarray, norm: bool = True, min_k: int = 28) -> np.ndarray:
        d2 = np.sum((c_q[:, None, :] - c_ref[None, :, :]) ** 2, axis=-1)
        kk = min(min_k, len(c_ref) - 1)
        dk = np.sqrt(np.partition(d2, kk, axis=1)[:, kk])
        h = np.maximum(self.face_bw, dk / 1.35)[:, None]
        W = np.exp(-0.5 * d2 / (h ** 2)) * w_ref[None, :]
        if norm:
            W = W + 1e-15
            return W / W.sum(axis=1, keepdims=True)
        return W

    def _make_c2(self, pk: Dict[str, np.ndarray], uctx: np.ndarray, lf_mu: float, lf_sd: float) -> np.ndarray:
        lfn = (np.log(np.clip(pk["far"].astype(np.float64), 1e-3, 1.0)) - lf_mu) / lf_sd
        return np.column_stack([lfn, self.lam_ctx * uctx])

    def _streams_face_2d(self, st: Dict[str, np.ndarray], c_q: np.ndarray, cal: Dict) -> Dict[str, np.ndarray]:
        ref = cal["ref_fc"]
        Wf = self._k_face_2d(cal["c0_fc"], cal["wfc0"], c_q, norm=True, min_k=28)
        out = {}
        for sname, items in cal["face_spec"].items():
            cols = []
            for k, kind in items:
                z = self._rg1_l(ref[k], Wf, st[k]) if kind == "1s" else self._rgs_l(ref[k], Wf, st[k])
                cols.append(self._map_ch(z, kind))
            out[sname] = np.mean(np.column_stack(cols), axis=1)
        return out

    def _regime_scores_2d(self, st: Dict[str, np.ndarray], pk: Dict[str, np.ndarray], uctx: np.ndarray, cal: Dict):
        def _lse(zl):
            M = np.column_stack(zl)
            mx = M.max(1)
            return mx + np.log(np.mean(np.exp(M - mx[:, None]), axis=1))

        os_q = self._streams_open(st, cal)
        oc_q = _lse([_p2z(1.0 - self._wpval_upper(cal["os1"][k], cal["wop1"], os_q[k])) for k in cal["open_spec"]])

        c_q = self._make_c2(pk, uctx, cal["lf_mu"], cal["lf_sd"])
        fs_q = self._streams_face_2d(st, c_q, cal)
        W1 = self._k_face_2d(cal["c1_fc"], cal["wfc1"], c_q, norm=False, min_k=25)
        fc_q = _lse([_p2z(1.0 - self._loc_pval(cal["fs1"][k], W1, fs_q[k])) for k in cal["face_spec"]])
        return oc_q, fc_q, c_q

    def fit_2d(
        self,
        open_spec: Dict[str, List[Tuple[str, str]]],
        face_spec: Dict[str, List[Tuple[str, str]]],
        st0: Dict[str, np.ndarray], pk0: Dict[str, np.ndarray], u0: np.ndarray, s0: np.ndarray,
        st1: Dict[str, np.ndarray], pk1: Dict[str, np.ndarray], u1: np.ndarray, s1: np.ndarray,
        st2: Dict[str, np.ndarray], pk2: Dict[str, np.ndarray], u2: np.ndarray, s2: np.ndarray,
    ) -> Dict:
        gf0, gf1, gf2 = g_face_gate(pk0, False), g_face_gate(pk1, False), g_face_gate(pk2, False)
        op0, _, fc0, wfc0 = self._masks_weights(s0, gf0)
        op1, wop1, fc1, wfc1 = self._masks_weights(s1, gf1)
        op2, wop2, fc2, wfc2 = self._masks_weights(s2, gf2)

        lf0 = np.log(np.clip(pk0["far"].astype(np.float64), 1e-3, 1.0))
        lf_mu, lf_sd = float(lf0[fc0].mean()), float(lf0[fc0].std() + 1e-4)
        c0_all = self._make_c2(pk0, u0, lf_mu, lf_sd)
        c1_all = self._make_c2(pk1, u1, lf_mu, lf_sd)
        c2_all = self._make_c2(pk2, u2, lf_mu, lf_sd)

        cal = {
            "open_spec": open_spec, "face_spec": face_spec,
            "ref_op": {k: v[op0].astype(np.float64) for k, v in st0.items()},
            "ref_fc": {k: v[fc0].astype(np.float64) for k, v in st0.items()},
            "lf_mu": lf_mu, "lf_sd": lf_sd, "lam_ctx": self.lam_ctx,
            "w_wild_in_face": self.w_wild_in_face, "w_celeb_rel": self.w_celeb_rel, "face_bw": self.face_bw, "kappa": self.kappa,
            "c0_fc": c0_all[fc0], "wfc0": wfc0,
            "c1_fc": c1_all[fc1], "wfc1": wfc1, "wop1": wop1,
            "c2_fc": c2_all[fc2], "wfc2": wfc2, "wop2": wop2,
        }
        os1 = self._streams_open(st1, cal)
        fs1 = self._streams_face_2d(st1, c1_all, cal)
        cal["os1"] = {k: os1[k][op1] for k in open_spec}
        cal["fs1"] = {k: fs1[k][fc1] for k in face_spec}
        oc2, fc2_s, _ = self._regime_scores_2d(st2, pk2, u2, cal)
        cal["oc2"] = oc2[op2]
        cal["fc2"] = fc2_s[fc2]
        return cal

    def score_2d(self, st: Dict[str, np.ndarray], pk: Dict[str, np.ndarray], uctx: np.ndarray, cal: Dict) -> Dict[str, np.ndarray]:
        g = g_face_gate(pk, border_aware=False)
        oc_q, fc_q, c_q = self._regime_scores_2d(st, pk, uctx, cal)
        po = self._wpval_upper(cal["oc2"], cal["wop2"], oc_q)
        W2 = self._k_face_2d(cal["c2_fc"], cal["wfc2"], c_q, norm=False, min_k=25)
        pf = self._loc_pval(cal["fc2"], W2, fc_q)
        zo, zf = _p2z(1.0 - po), _p2z(1.0 - pf)
        score = (1.0 - g) * _sp(zo) + g * _sp(zf) - float(_sp(TAU_95))
        return {"score": score, "z_open": zo, "z_face": zf, "g_face": g}


# =============================================================================
# 3. Clean Final Channel Specs (Zero Hand-Tuned Weights!)
# =============================================================================

OPEN_SPEC_FULL = {
    "V": [("SC_v_cls", "1s"), ("SC_v_ortho", "1s"), ("SC_v_ctr", "1s"), ("SC_v_cb", "1s")],
    "A": [("SC_a_cg", "1s"), ("SC_a_wa", "1s"), ("SC_a_wasd", "1s")],
    "S": [
        ("SC_s_agv", "1s"), ("SC_s_vga", "1s"),
        ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s"),
        ("AO_pcmi_all", "1s"), ("AO_wh_cr_b1", "2s"),
    ],
}
OPEN_SPEC_H2 = {
    "V": OPEN_SPEC_FULL["V"],
    "A": OPEN_SPEC_FULL["A"],
    "S": OPEN_SPEC_FULL["S"][:-2],
}
OPEN_SPEC_H1 = {
    "V": [("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s")],
    "A": [("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s"), ("AO_vr3_ar_all", "2s")],
    "S": [("AO_wh_cr_b1", "2s"), ("AO_pcmi_all", "1s")],
}

FACE_H2_M = [
    ("SC_m_kin_iso", "dz"), ("SC_m_kin_mcore", "dz"),
    ("SC_v_kin_iso", "dz"), ("SC_v_kin_mcore", "dz"),
    ("SC_m_su", "1s"), ("SC_m_gu", "1s"),
]
FACE_H2_S = [
    ("SC_s_agv", "1s"), ("SC_s_vga", "1s"),
    ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s"),
    ("SC_s_cos_cg", "1s"), ("SC_s_cos_all", "1s"), ("SC_s_cos_fc", "1s"),
]
FACE_H1_M = [
    ("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"),
    ("MF_wh_ar_b2", "2s"), ("MF_white_ar_all", "1s"), ("MF_white_ar_b2", "1s"),
    ("MF_vr3_ratio_b2", "1s"), ("MF_b2_b1_energy_ratio", "1s"),
]
FACE_H1_S = [
    ("AF_pcmi_all", "1s"), ("AF_pcmi_b2", "1s"),
    ("AF_white_ar_all", "1s"), ("AF_wh_ar_b2", "2s"),
]
FACE_SPEC_FULL = {"M": FACE_H2_M + FACE_H1_M, "S": FACE_H2_S + FACE_H1_S}
FACE_SPEC_H2 = {"M": FACE_H2_M, "S": FACE_H2_S}
FACE_SPEC_H1 = {"M": FACE_H1_M, "S": FACE_H1_S}


def evaluate_scale_bundle(
    tag: str,
    prop: MacroScenePropensity,
    h1_val: Dict, h1_std: Dict, h1_cnf: Dict, h1_ev: Dict,
    h2_val: Dict, h2_std: Dict, h2_cnf: Dict, h2_ev: Dict,
    pk_val: Dict, src_val: np.ndarray,
    pk_std: Dict, src_std: np.ndarray,
    pk_cnf: Dict, src_cnf: np.ndarray,
    eval_packs: Dict, meta: Dict, extra_packs: Dict,
    sameid_manifest: List[Dict],
) -> Tuple[Dict, Dict, Dict]:
    all_pks = dict(eval_packs)
    all_pks.update(extra_packs)

    u_val = prop.transform(pk_val)
    u_std = prop.transform(pk_std)
    u_cnf = prop.transform(pk_cnf)
    u_ev = {k: prop.transform(pk) for k, pk in all_pks.items()}

    st_val = {**h1_val, **h2_val}
    st_std = {**h1_std, **h2_std}
    st_cnf = {**h1_cnf, **h2_cnf}
    st_ev = {k: {**h1_ev[k], **h2_ev[k]} for k in all_pks}

    r_by = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 0}
    f_by = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 1}
    ir_all = np.array([r_by[s] for s in sorted(r_by)])
    if_all = np.array([f_by[s] for s in sorted(r_by)])
    ir_dit = np.array([r_by[s] for s in sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Ditto"])])
    if_dit = np.array([f_by[s] for s in sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Ditto"])])
    ir_son = np.array([r_by[s] for s in sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Sonic"])])
    if_son = np.array([f_by[s] for s in sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Sonic"])])
    wan_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    wan_subs = ["real_matched"] + [f"cfg_{c:.1f}" for c in wan_cfgs]

    variants = [
        ("Unified_MCTF_Final",     OPEN_SPEC_FULL, FACE_SPEC_FULL, 1.0, 0.30),
        ("Abl_1D_Loc_Only",        OPEN_SPEC_FULL, FACE_SPEC_FULL, 0.0, 0.20),
        ("Abl_Head2_SchurOnly",    OPEN_SPEC_H2,   FACE_SPEC_H2,   1.0, 0.30),
        ("Abl_Head1_CausalOnly",   OPEN_SPEC_H1,   FACE_SPEC_H1,   1.0, 0.30),
    ]

    print(
        f"\n>>> [{tag}] Gate 1 Verification Table (2-D Pan-Free Context Localization, lam=1.0, ZERO bd_vel / k-NN / Tangent)\n"
        f"{'Variant':24s} | {'Avg9':>5s} {'AvgH':>5s} {'MnF':>4s} {'MxF':>4s} | "
        f"{'MVAD':>5s} {'MVFR':>5s} {'CRF':>5s} {'Fav':>5s} {'HomF':>5s} {'MAV':>5s} {'Echo':>5s} {'UgVu':>5s} {'VgVu':>5s} {'LipA':>5s} | "
        f"{'SID':>5s} {'Dit75':>5s} {'Son75':>5s} {'FPR/TPR':>10s} | {'Dit24':>5s} {'Son12':>5s} {'Wan12':>5s} | {'T23d':>5s}",
        flush=True,
    )
    print("-" * 184, flush=True)

    rep_vars, sid_scores = {}, {}
    primary_cal = None

    for vnm, osp, fsp, lam, wwf in variants:
        obj = Loc2DPanFreeCalibrator(w_wild_in_face=wwf, w_celeb_rel=0.45, face_bw=0.35, lam_ctx=lam, kappa=1.5)
        cal = obj.fit_2d(osp, fsp, st_val, pk_val, u_val, src_val, st_std, pk_std, u_std, src_std, st_cnf, pk_cnf, u_cnf, src_cnf)
        if vnm == "Unified_MCTF_Final":
            primary_cal = cal

        sc_dev = {ek: obj.score_2d(st_ev[ek], eval_packs[ek], u_ev[ek], cal)["score"] for ek in eval_packs}
        dv = evaluate_score_map(sc_dev, meta)

        sc_wan = {s: obj.score_2d(st_ev[f"wan22_{s}"], extra_packs[f"wan22_{s}"], u_ev[f"wan22_{s}"], cal)["score"] for s in wan_subs}
        w_cfg = {f"{c:.1f}": round(auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]), 2) for c in wan_cfgs}
        wm = round(float(np.mean(list(w_cfg.values()))), 2)

        ss = obj.score_2d(st_ev["sameid300"], extra_packs["sameid300"], u_ev["sameid300"], cal)["score"]
        sid_scores[vnm] = ss
        sa, slo, shi = paired_bootstrap_ci(ss[ir_all], ss[if_all])
        sd, sson = round(auc_np(ss[ir_dit], ss[if_dit]), 2), round(auc_np(ss[ir_son], ss[if_son]), 2)
        sfpr, stpr = round(float((ss[ir_all] > 0).mean() * 100.0), 1), round(float((ss[if_all] > 0).mean() * 100.0), 1)

        t23_out = {}
        for mode_t in ("stab", "raw"):
            sc_t = {s: obj.score_2d(st_ev[f"t23_{mode_t}_{s}"], extra_packs[f"t23_{mode_t}_{s}"], u_ev[f"t23_{mode_t}_{s}"], cal)["score"]
                    for s in ("ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d")}
            t23_out[mode_t] = {
                "tv300_vs_ka80_clean": round(auc_np(sc_dev["tv_test300"], sc_t["ka80_clean"]), 2),
                "tv300_vs_ka80_pan2d": round(auc_np(sc_dev["tv_test300"], sc_t["ka80_pan2d"]), 2),
                "tv300_vs_ka80_dibr3d": round(auc_np(sc_dev["tv_test300"], sc_t["ka80_dibr3d"]), 2),
                "tv50_vs_ka80_clean": round(auc_np(sc_t["real100_clean"][50:], sc_t["ka80_clean"]), 2),
                "tv50_vs_ka80_pan2d": round(auc_np(sc_t["real100_pan2d"][50:], sc_t["ka80_pan2d"]), 2),
                "tv50_vs_ka80_dibr3d": round(auc_np(sc_t["real100_dibr3d"][50:], sc_t["ka80_dibr3d"]), 2),
                "tv300_vs_tv50_280px": round(auc_np(sc_dev["tv_test300"], sc_t["real100_clean"][50:]), 2),
                "real100_clean_fpr": round(float((sc_t["real100_clean"] > 0).mean() * 100.0), 2),
                "real100_pan2d_fpr": round(float((sc_t["real100_pan2d"] > 0).mean() * 100.0), 2),
            }
        td = max(
            t23_out["stab"]["tv300_vs_ka80_clean"] - t23_out["stab"]["tv300_vs_ka80_pan2d"],
            t23_out["stab"]["tv300_vs_ka80_clean"] - t23_out["stab"]["tv300_vs_ka80_dibr3d"],
        )

        rep_vars[vnm] = {
            "dev": dv,
            "wan22": {"CFG": w_cfg, "Mean": wm},
            "sameid300": {"overall": sa, "ci": [slo, shi], "ditto75": sd, "sonic75": sson, "fpr": sfpr, "tpr": stpr},
            "t23": t23_out,
            "t23_stab_max_drop": round(td, 2),
        }
        print(
            f"{vnm:24s} | {dv['Avg9_SPv2']:5.2f} {dv['Avg9_Humo']:5.2f} {dv['MeanFPR']:4.2f} {dv['MaxFPR']:4.2f} | "
            f"{dv['MVAD_All']:5.1f} {dv['MVAD_F-R']:5.1f} {dv['CRF23_All']:5.1f} {dv['FakeAV_All']:5.1f} {dv['Homol_TV_FR']:5.1f} {dv['MAVOS_All']:5.1f} {dv['MAVOS_EchoMimic']:5.1f} {dv['Unseen26_UgVu']:5.1f} {dv['Unseen26_VgVu']:5.1f} {dv['LipSyncA_All']:5.1f} | "
            f"{sa:5.1f} {sd:5.1f} {sson:5.1f} {sfpr:4.1f}/{stpr:4.1f}% | {dv['Ditto_Mean']:5.1f} {dv['Sonic_Mean']:5.1f} {wm:5.1f} | {td:+5.2f}",
            flush=True,
        )

    # Raw one-sided NLL cross-CFG sign-flipping verification
    rep_vars["Abl_NLLOnly_MF"] = {
        "dev": evaluate_score_map({ek: h1_ev[ek]["MF_nll_ar"] for ek in eval_packs}, meta),
        "wan22": {f"{c:.1f}": round(auc_np(h1_ev["wan22_real_matched"]["MF_nll_ar"], h1_ev[f"wan22_cfg_{c:.1f}"]["MF_nll_ar"]), 2) for c in wan_cfgs},
    }

    # Paired bootstrap Flow Gain (Unified_MCTF_Final - Abl_Head2_SchurOnly)
    sa_f, sb_f = sid_scores["Unified_MCTF_Final"], sid_scores["Abl_Head2_SchurOnly"]
    boot_gain = {
        "overall": paired_bootstrap_diff_ci(sa_f[ir_all], sa_f[if_all], sb_f[ir_all], sb_f[if_all]),
        "ditto75": paired_bootstrap_diff_ci(sa_f[ir_dit], sa_f[if_dit], sb_f[ir_dit], sb_f[if_dit]),
        "sonic75": paired_bootstrap_diff_ci(sa_f[ir_son], sa_f[if_son], sb_f[ir_son], sb_f[if_son]),
    }

    # +0.8v Border Velocity Spoof Drift Check on BOTH g_face_gate AND u_ctx!
    pk_spoof = dict(eval_packs["mvad1616"])
    pk_spoof["scene_border"] = pk_spoof["scene_border"].copy()
    pk_spoof["scene_border"][:, 1::2] = -pk_spoof["scene_border"][:, 1::2]
    g_drift = float(np.max(np.abs(g_face_gate(pk_spoof, False) - g_face_gate(eval_packs["mvad1616"], False))))
    u_drift = float(np.max(np.abs(prop.transform(pk_spoof) - prop.transform(eval_packs["mvad1616"]))))

    print(f"  [{tag}] 7-Domain FPRs (Final): {rep_vars['Unified_MCTF_Final']['dev']['FPRs']}", flush=True)
    print(f"  [{tag}] SameID-300 Flow Gain (Final - H2Only): {boot_gain}", flush=True)
    print(f"  [{tag}] Ditto CFG: {rep_vars['Unified_MCTF_Final']['dev']['Ditto_CFG']} | Sonic CFG: {rep_vars['Unified_MCTF_Final']['dev']['Sonic_CFG']} | Wan2.2 CFG: {rep_vars['Unified_MCTF_Final']['wan22']['CFG']}", flush=True)
    print(f"  [{tag}] T23 Causal-Stab: {rep_vars['Unified_MCTF_Final']['t23']['stab']}", flush=True)
    print(f"  [{tag}] +0.8v Velocity-Spoof Max Drift: g_face={g_drift:.6f}, u_ctx={u_drift:.6f} (both MUST be 0.000000!)", flush=True)

    rep_scale = {
        "tag": tag,
        "prop_n_wild": prop.st["n_wild"],
        "prop_n_port": prop.st["n_port"],
        "sameid_flow_gain_bootstrap": boot_gain,
        "velocity_spoof_g_drift": g_drift,
        "velocity_spoof_uctx_drift": u_drift,
        "variants": rep_vars,
    }
    uctx_pack = {"u_val": u_val, "u_std": u_std, "u_cnf": u_cnf, "u_ev": u_ev}
    return rep_scale, primary_cal, uctx_pack


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== [Phase 1.5 Final Gate 1 Lock] Strictly Prefix-Consistent Unified M-CTF (5k Equal-Budget + Full 22.7k) ===", flush=True)

    pk_real, manifest = load_causal_real_shards()
    splits = np.array([x["split"] for x in manifest])
    srcs = np.array([x["source"] for x in manifest])
    ranks = np.array([int(x.get("fit_scale_rank", -1)) if x.get("fit_scale_rank") is not None else -1 for x in manifest])
    ok = pk_real["valid_av"]

    idx_fit_all = np.where((splits == "fit") & ok)[0]
    idx_fit_all = idx_fit_all[np.argsort(ranks[idx_fit_all])]
    idx_val = np.where((splits == "val") & ok)[0]
    idx_std = np.where((splits == "std") & ok)[0]
    idx_cnf = np.where((splits == "conf") & ok)[0]

    pk_fit_full = subset_np_pack(pk_real, idx_fit_all)
    src_fit_full = srcs[idx_fit_all]
    pk_val = subset_np_pack(pk_real, idx_val)
    pk_std = subset_np_pack(pk_real, idx_std)
    pk_cnf = subset_np_pack(pk_real, idx_cnf)
    src_val, src_std, src_cnf = srcs[idx_val], srcs[idx_std], srcs[idx_cnf]
    del pk_real
    gc.collect()

    eval_packs, meta = load_causal_eval_packs()
    cdir = ROOT / "checkpoints/unified_mctf_p1/causal_eval_cache"
    extra_packs = {"sameid300": torch.load(cdir / "causal_eval_sameid300.pt", map_location="cpu", weights_only=False)}
    for w_sub in ["real_matched"] + [f"cfg_{c:.1f}" for c in [1.0, 2.0, 4.0, 7.5, 12.0]]:
        extra_packs[f"wan22_{w_sub}"] = torch.load(cdir / f"causal_eval_wan22_{w_sub}.pt", map_location="cpu", weights_only=False)
    for m_t in ("stab", "raw"):
        for sub in ("ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d"):
            extra_packs[f"t23_{m_t}_{sub}"] = torch.load(cdir / f"causal_eval_t23_{m_t}_{sub}.pt", map_location="cpu", weights_only=False)
    all_pks = dict(eval_packs)
    all_pks.update(extra_packs)
    sameid_manifest = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())

    # -------------------------------------------------------------------------
    # A. FULL 22.7k (Reuses trained Head 1 & Head 2 v1.5B caches — 0 retraining!)
    # -------------------------------------------------------------------------
    print("\n--- [A] Evaluating & Locking Full_22.7k (N_fit=22,480) ---", flush=True)
    prop_full = MacroScenePropensity(k_pca=32, reg=0.05).fit(pk_fit_full, src_fit_full)
    st_p15b = torch.load(ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15b_streaming_stats_cache.pt", map_location="cpu", weights_only=False)
    rep_full, cal_full, uctx_full = evaluate_scale_bundle(
        "Full_22.7k", prop_full,
        st_p15b["h1_val"], st_p15b["h1_std"], st_p15b["h1_cnf"], st_p15b["h1_ev"],
        st_p15b["h2_val"], st_p15b["h2_std"], st_p15b["h2_cnf"], st_p15b["h2_ev"],
        pk_val, src_val, pk_std, src_std, pk_cnf, src_cnf,
        eval_packs, meta, extra_packs, sameid_manifest,
    )

    # Save Final Phase 1.5 Self-Contained Checkpoint + Phase 2 Streaming Cache!
    p15b_ckpt = torch.load(ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15b_full_model.pt", map_location="cpu", weights_only=False)
    ck_final = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
    torch.save(
        {
            "version": "unified_mctf_p15_final_causal_v1",
            "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
            "subspace": p15b_ckpt["subspace"],
            "h1_cfgs": p15b_ckpt["h1_cfgs"],
            "h1_sds": p15b_ckpt["h1_sds"],
            "schur_v15b_st": p15b_ckpt["schur_v15b_st"],
            "schur_v15b_sds": p15b_ckpt["schur_v15b_sds"],
            "macro_propensity_st": prop_full.st,
            "cal": cal_full,
        },
        ck_final,
    )
    ck_sha = sha256_file(ck_final)

    st_final = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_streaming_cache.pt"
    torch.save(
        {
            "version": "unified_mctf_p15_final_causal_v1",
            "h1_val": st_p15b["h1_val"], "h1_std": st_p15b["h1_std"], "h1_cnf": st_p15b["h1_cnf"], "h1_ev": st_p15b["h1_ev"],
            "h2_val": st_p15b["h2_val"], "h2_std": st_p15b["h2_std"], "h2_cnf": st_p15b["h2_cnf"], "h2_ev": st_p15b["h2_ev"],
            "u_val": uctx_full["u_val"], "u_std": uctx_full["u_std"], "u_cnf": uctx_full["u_cnf"], "u_ev": uctx_full["u_ev"],
            "src_val": src_val, "src_std": src_std, "src_cnf": src_cnf,
            "pk_val_meta": st_p15b["pk_val_meta"],
            "pk_std_meta": st_p15b["pk_std_meta"],
            "pk_cnf_meta": st_p15b["pk_cnf_meta"],
            "macro_propensity_st": prop_full.st,
            "cal": cal_full,
        },
        st_final,
    )
    print(f"  [SAVED] Final Model: {ck_final} (SHA={ck_sha[:16]}...) | Streaming Cache: {st_final}", flush=True)

    # -------------------------------------------------------------------------
    # B. 5k EQUAL-BUDGET (Independent fresh Head 1 + Head 2 + PCA-32 on N_fit=5,000!)
    # -------------------------------------------------------------------------
    print("\n--- [B] Training & Verifying Equal-Budget `5k_EqualBudget` (N_fit=5,000, apples-to-apples vs SP-CTF v2.1) ---", flush=True)
    pk_fit_5k = subset_np_pack(pk_fit_full, np.arange(5000))
    src_fit_5k = src_fit_full[:5000]
    del pk_fit_full
    gc.collect()

    gf_5k = g_face_gate(pk_fit_5k, border_aware=False)
    gf_val = g_face_gate(pk_val, border_aware=False)
    op_tr, fc_tr = gf_5k < 0.50, gf_5k >= 0.45
    op_va, fc_va = gf_val < 0.50, gf_val >= 0.45

    sub_5k = CausalRegimeSubspaces().fit(pk_fit_5k, gf_5k, seed=2027)
    td_tr = sub_5k.transform_all(pk_fit_5k)
    td_va = sub_5k.transform_all(pk_val)

    flow_specs = [
        ("vo", "VO", StrictCausalFlowConfig(d_target=48, d_split1=12, d_cross=34, d_cond=4, t_target=31, t_cross=49, target_hz=8.0, cross_hz=12.5, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2028), op_tr, op_va, "c_8"),
        ("ao", "AO", StrictCausalFlowConfig(d_target=40, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=31, target_hz=12.5, cross_hz=8.0, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2029), op_tr, op_va, "c_12"),
        ("mf", "MF", StrictCausalFlowConfig(d_target=48, d_split1=12, d_cross=42, d_cond=4, t_target=49, t_cross=49, target_hz=12.5, cross_hz=12.5, causal_window_sec=0.65, d_model=160, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2030), fc_tr, fc_va, "c_12"),
        ("af", "AF", StrictCausalFlowConfig(d_target=36, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=49, target_hz=12.5, cross_hz=12.5, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2031), fc_tr, fc_va, "c_12"),
    ]
    h1_5k = {}
    for key, pref, fcfg, mtr, mva, ck in flow_specs:
        fl, _ = train_strict_causal_flow(
            td_tr[f"y_{key}"][mtr], td_tr[f"x_{key}"][mtr], td_tr[ck][mtr],
            td_va[f"y_{key}"][mva], td_va[f"x_{key}"][mva], td_va[ck][mva],
            fcfg, dev, label=f"5k:{pref}",
        )
        h1_5k[key] = fl.cpu()
    del td_tr, td_va
    gc.collect()

    def _ext_h1_5k(pk):
        td = sub_5k.transform_all(pk)
        st = {}
        for key, pref, ck in (("vo", "VO", "c_8"), ("ao", "AO", "c_12"), ("mf", "MF", "c_12"), ("af", "AF", "c_12")):
            fl = h1_5k[key].to(dev)
            st.update(eval_strict_causal_flow_stats(fl, td[f"y_{key}"], td[f"x_{key}"], td[ck], dev, pref, bs=256, return_per_step=False))
            fl.cpu()
        return st

    h1_5k_val, h1_5k_std, h1_5k_cnf = _ext_h1_5k(pk_val), _ext_h1_5k(pk_std), _ext_h1_5k(pk_cnf)
    h1_5k_ev = {nm: _ext_h1_5k(pk) for nm, pk in all_pks.items()}

    R_5k = extract_causal_reps_v15b(pk_fit_5k)
    R_val = extract_causal_reps_v15b(pk_val)
    R_std = extract_causal_reps_v15b(pk_std)
    R_cnf = extract_causal_reps_v15b(pk_cnf)
    R_ev = {nm: extract_causal_reps_v15b(pk) for nm, pk in all_pks.items()}

    schur_5k = fit_schur_v15b(R_5k, R_val, fc_tr, fc_va, dev)
    h2_5k_val, h2_5k_std, h2_5k_cnf = eval_schur_v15b(schur_5k, R_val, dev), eval_schur_v15b(schur_5k, R_std, dev), eval_schur_v15b(schur_5k, R_cnf, dev)
    h2_5k_ev = {nm: eval_schur_v15b(schur_5k, R_ev[nm], dev) for nm in all_pks}
    prop_5k = MacroScenePropensity(k_pca=32, reg=0.05).fit(pk_fit_5k, src_fit_5k)

    rep_5k, _, _ = evaluate_scale_bundle(
        "5k_EqualBudget", prop_5k,
        h1_5k_val, h1_5k_std, h1_5k_cnf, h1_5k_ev,
        h2_5k_val, h2_5k_std, h2_5k_cnf, h2_5k_ev,
        pk_val, src_val, pk_std, src_std, pk_cnf, src_cnf,
        eval_packs, meta, extra_packs, sameid_manifest,
    )

    out_p = ROOT / "results/unified_mctf_p1/phase1_5_final_gate1_report.json"
    out_p.write_text(
        json.dumps(
            {
                "version": "unified_mctf_p15_final_causal_v1",
                "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
                "checkpoint_path": str(ck_final),
                "checkpoint_sha256": ck_sha,
                "streaming_cache_path": str(st_final),
                "scale_5k": rep_5k,
                "scale_full": rep_full,
                "total_elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== [PHASE 1.5 FINAL GATE 1 COMPLETE] Report: {out_p} (total {time.time() - t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()

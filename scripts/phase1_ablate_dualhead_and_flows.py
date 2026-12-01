#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1 Milestone 1B: Complete Unified Dual-Head Architecture & 4-Way Static Subspace-Residual Ablation.

Tests on cached 22.7k pure-real shards + 21 Dev/CFG eval packs + SameID-300 + Wan 2.2 + T23:
  1. Head 1: Strictly Causal Cholesky-RQS Temporal Flows (`StrictCausalCholeskyRQSFlow`)
     - Strict causal cross-attention (`tau_x <= tau_y`), strict causal left-padded Conv1d,
       pure geometric pan-free gate (ZERO `bd_vel`), ZERO non-causal hand-crafted motion stats!
     - Compares `1-Step Only` vs `Multi-Horizon (1-step + 3-step Lo-MacKinlay VR3 + Cholesky b2/b1 ratio)`.
  2. Head 2: 4-Way Equal-Budget Static Head Ablation (replacing ALL 20+ heuristic Maha/Ridge/k-NN/Tangent branches!)
     - `S1_Proj64`            : 64D whitened principal projections only
     - `S2_Proj64_RawOrtho`   : 64D + standardized log(||x_perp||^2)
     - `S3_Proj64_WhiteOrtho` : 64D + standardized log(x_perp^T (Sigma_perp + reg I)^{-1} x_perp) [Proposed]
     - `S4_FullMaha_ClosedForm`: Closed-form full-rank Mahalanobis + Ridge residual (no V_tan_cls / M_tan_m / kNN)
  3. Operating-Point Calibration Diagnosis on `SameID-300`:
     - Compares legacy `_fmw` (which accidentally dropped `CelebVHQ_Wild`!) vs clean inclusive portrait weights.
  4. Resolution-Shift & Pan/DIBR Robustness Check on T23 (`tv300_vs_tv50`, `tv50_vs_ka80`, `tv300_vs_ka80`).

ZERO modifications to locked legacy checkpoints or legacy modules.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import (
    MCTFv3RegimeSubspaces,
    TAU_95,
    _l2,
    _p2z,
    _sp,
    g_face_gate,
    _gpu_fit_prec,
    _gpu_eval_prec,
    _gpu_fit_ridge_prec,
    _gpu_eval_ridge_prec,
)
from causal_av_jepa.unified_mctf_causal import (
    StrictCausalFlowConfig,
    StrictCausalCholeskyRQSFlow,
    SubspaceResidualProjector,
    eval_static_subspace_flow_stats,
    eval_strict_causal_flow_stats,
    train_static_subspace_flow,
    train_strict_causal_flow,
)
from scripts.stage1_train_and_eval_mctf import (
    auroc,
    fpr_at_0,
    load_eval_packs,
    load_real25k_shards,
    subset_np_pack,
)
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map


def auc_np(r: np.ndarray, f: np.ndarray) -> float:
    return float(auroc(r, f))


def paired_bootstrap_ci(r: np.ndarray, f: np.ndarray, n_boot: int = 2000, seed: int = 2027) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(r)
    pt = auc_np(r, f)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = auc_np(r[idx], f[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(pt, 2), round(float(lo), 2), round(float(hi), 2)


def paired_bootstrap_diff_ci(
    ra: np.ndarray, fa: np.ndarray, rb: np.ndarray, fb: np.ndarray, n_boot: int = 2000, seed: int = 2027
) -> Tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(ra)
    pt = auc_np(ra, fa) - auc_np(rb, fb)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = auc_np(ra[idx], fa[idx]) - auc_np(rb[idx], fb[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(pt, 2), round(float(lo), 2), round(float(hi), 2), round(float(np.mean(diffs <= 0.0)), 4)


def extract_clean_static_reps(pk: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Extract strictly clean L2-normalized temporal-mean modality representations for Head 2."""
    sc = _l2(pk["scene_cls"].astype(np.float32))
    sct = _l2(pk["scene_center"].astype(np.float32))
    sbd = _l2(pk["scene_border"].astype(np.float32))
    m12 = _l2(pk["mouth_12hz"].astype(np.float32))
    u12 = _l2(pk["upper_12hz"].astype(np.float32))
    wa = _l2(pk["wavlm_acou_12hz"].astype(np.float32))
    wp = _l2(pk["wavlm_phon_12hz"].astype(np.float32))
    cg = _l2(pk["clap_global"].astype(np.float32))

    v_cls = _l2(sc.mean(1))
    v_ctr = _l2(sct.mean(1))
    v_brd = _l2(sbd.mean(1))
    v_cb = _l2(v_ctr - v_brd)
    m_m = _l2(m12.mean(1))
    u_m = _l2(u12.mean(1))
    wa_m = _l2(wa.mean(1))
    wp_m = _l2(wp.mean(1))

    return {
        "v_open": np.concatenate([v_cls, v_ctr], axis=-1).astype(np.float32),          # 1536D
        "a_open": np.concatenate([cg, wa_m], axis=-1).astype(np.float32),              # 1280D
        "v_face": np.concatenate([m_m, u_m], axis=-1).astype(np.float32),              # 1536D
        "a_face": np.concatenate([cg, wa_m, wp_m], axis=-1).astype(np.float32),        # 2048D
        "m_m": m_m.astype(np.float32),                                                 # 768D
        "u_m": u_m.astype(np.float32),                                                 # 768D
        "v_cls": v_cls.astype(np.float32),
        "v_ctr": v_ctr.astype(np.float32),
        "v_cb": v_cb.astype(np.float32),
        "cg": cg.astype(np.float32),
        "wa_m": wa_m.astype(np.float32),
    }


class CleanCalibrator:
    """3-way disjoint calibration (`val -> std -> conf`) with pure geometric pan-free gate (`border_aware=False`)."""

    def __init__(self, include_celebvhq: bool = True, face_bw: float = 0.30, pi_op_hm: float = 0.35):
        self.include_celebvhq = include_celebvhq
        self.face_bw = face_bw
        self.pi_op_hm = pi_op_hm

    @staticmethod
    def _rgs_g(ref: np.ndarray, q: np.ndarray) -> np.ndarray:
        n = len(ref)
        r = np.searchsorted(np.sort(ref), q, side="right")
        return _p2z((r + 0.5) / (n + 1.0))

    @staticmethod
    def _rg1_g(ref: np.ndarray, q: np.ndarray) -> np.ndarray:
        return CleanCalibrator._rgs_g(ref, q)

    @staticmethod
    def _rgs_l(ref: np.ndarray, W: np.ndarray, q: np.ndarray) -> np.ndarray:
        cdf = np.sum(W * (ref[None, :] <= q[:, None]), axis=1)
        return _p2z(np.clip(cdf, 1e-4, 1.0 - 1e-4))

    @staticmethod
    def _rg1_l(ref: np.ndarray, W: np.ndarray, q: np.ndarray) -> np.ndarray:
        return CleanCalibrator._rgs_l(ref, W, q)

    @staticmethod
    def _wpval_upper(ref: np.ndarray, w: np.ndarray, q: np.ndarray) -> np.ndarray:
        return np.clip((1.0 + np.sum(w[None, :] * (ref[None, :] >= q[:, None]), axis=1)) / (1.0 + float(w.sum())), 1e-4, 1.0 - 1e-4)

    @staticmethod
    def _loc_pval(ref: np.ndarray, Wr: np.ndarray, q: np.ndarray) -> np.ndarray:
        return np.clip((1.0 + np.sum(Wr * (ref[None, :] >= q[:, None]), axis=1)) / (1.0 + np.sum(Wr, axis=1)), 1e-4, 1.0 - 1e-4)

    def _k_face(self, lf_ref: np.ndarray, w_ref: np.ndarray, lf_q: np.ndarray, norm: bool = True, min_k: int = 28) -> np.ndarray:
        d2 = (lf_q[:, None] - lf_ref[None, :]) ** 2
        kk = min(min_k, len(lf_ref) - 1)
        dk = np.sqrt(np.partition(d2, kk, axis=1)[:, kk])
        h = np.maximum(self.face_bw, dk / 1.35)[:, None]
        W = np.exp(-0.5 * d2 / (h ** 2)) * w_ref[None, :]
        if norm:
            W = W + 1e-15
            return W / W.sum(axis=1, keepdims=True)
        return W

    def _masks_weights(self, src: np.ndarray, gf: np.ndarray):
        # Open pool weights
        is_op = (gf < 0.50) & np.isin(src, ["HarmonySet", "VGGSound", "GreatestHits"])
        ss_o = src[is_op]
        wo = np.zeros(len(ss_o), dtype=np.float64)
        mh = ss_o == "HarmonySet"
        wo[mh] = self.pi_op_hm / max(mh.sum(), 1)
        wo[~mh] = (1.0 - self.pi_op_hm) / max((~mh).sum(), 1)
        wo = wo / (wo.mean() + 1e-12)

        # Face pool weights (strictly pan-free `gf >= 0.50`)
        is_fc = gf >= 0.50
        ss_f = src[is_fc]
        wf = np.zeros(len(ss_f), dtype=np.float64)
        mt = ss_f == "TalkVid"
        mc = ss_f == "TalkVid_TightCrop"
        ml = ss_f == "LAVDF_Real"
        mcb = ss_f == "CelebVHQ_Wild"
        mw = (ss_f == "HarmonySet") | (ss_f == "VGGSound")
        wf[mt] = 1.0
        wf[mc] = 0.5 if self.include_celebvhq else 1.0
        wf[ml] = (0.5 * max(mt.sum(), 1) / max(ml.sum(), 1)) if self.include_celebvhq else (max(mc.sum(), 1) / max(ml.sum(), 1))
        if self.include_celebvhq and mcb.any():
            # Include CelebVHQ_Wild cleanly with equal portrait source balance!
            wf[mcb] = max(mt.sum(), 1) / max(mcb.sum(), 1)
        if mw.any():
            ww = 0.07
            wf[mw] = (ww / max(1.0 - ww, 1e-4)) * (wf[mt].sum() / max(mw.sum(), 1))
        pos = wf > 0
        m_fc = np.zeros(len(src), dtype=bool)
        m_fc[np.where(is_fc)[0][pos]] = True
        wp = wf[pos]
        return is_op, wo, m_fc, wp / (np.median(wp) + 1e-12)

    def fit_and_eval(
        self,
        open_spec: Dict[str, List[Tuple[str, str]]],  # stream -> list of (key, "2s" | "1s")
        face_spec: Dict[str, List[Tuple[str, str]]],
        st0: Dict[str, np.ndarray], pk0: Dict[str, np.ndarray], src0: np.ndarray,
        st1: Dict[str, np.ndarray], pk1: Dict[str, np.ndarray], src1: np.ndarray,
        st2: Dict[str, np.ndarray], pk2: Dict[str, np.ndarray], src2: np.ndarray,
    ) -> Dict:
        gf0 = g_face_gate(pk0, border_aware=False)
        gf1 = g_face_gate(pk1, border_aware=False)
        gf2 = g_face_gate(pk2, border_aware=False)

        op0, _, fc0, wfc0 = self._masks_weights(src0, gf0)
        op1, wop1, fc1, wfc1 = self._masks_weights(src1, gf1)
        op2, wop2, fc2, wfc2 = self._masks_weights(src2, gf2)

        lf0 = np.log(np.clip(pk0["far"].astype(np.float64), 1e-3, 1.0))
        lf_mu, lf_sd = float(lf0[fc0].mean()), float(lf0[fc0].std() + 1e-4)
        lfn0_fc = (lf0[fc0] - lf_mu) / lf_sd
        lfn1_all = (np.log(np.clip(pk1["far"].astype(np.float64), 1e-3, 1.0)) - lf_mu) / lf_sd
        lfn2_all = (np.log(np.clip(pk2["far"].astype(np.float64), 1e-3, 1.0)) - lf_mu) / lf_sd

        cal = {
            "open_spec": open_spec,
            "face_spec": face_spec,
            "ref_op": {k: v[op0].astype(np.float64) for k, v in st0.items()},
            "ref_fc": {k: v[fc0].astype(np.float64) for k, v in st0.items()},
            "lf_mu": lf_mu, "lf_sd": lf_sd,
            "lfn0_fc": lfn0_fc, "wfc0": wfc0,
            "lfn1_fc": lfn1_all[fc1], "wfc1": wfc1, "wop1": wop1,
            "lfn2_fc": lfn2_all[fc2], "wfc2": wfc2, "wop2": wop2,
        }

        os1 = self._streams_open(st1, cal)
        fs1 = self._streams_face(st1, lfn1_all, cal)
        cal["os1"] = {k: os1[k][op1] for k in open_spec}
        cal["fs1"] = {k: fs1[k][fc1] for k in face_spec}

        oc2, fc2_s = self._regime_scores(st2, pk2, cal)
        cal["oc2"] = oc2[op2]
        cal["fc2"] = fc2_s[fc2]
        return cal

    def _streams_open(self, st: Dict[str, np.ndarray], cal: Dict) -> Dict[str, np.ndarray]:
        ref = cal["ref_op"]
        out = {}
        for sname, items in cal["open_spec"].items():
            cols = []
            for k, kind in items:
                if kind == "2s":
                    cols.append(_sp(np.abs(self._rgs_g(ref[k], st[k])) - 0.6745))
                else:
                    cols.append(_sp(self._rg1_g(ref[k], st[k])))
            out[sname] = np.mean(np.column_stack(cols), axis=1)
        return out

    def _streams_face(self, st: Dict[str, np.ndarray], lfn: np.ndarray, cal: Dict) -> Dict[str, np.ndarray]:
        ref = cal["ref_fc"]
        Wf = self._k_face(cal["lfn0_fc"], cal["wfc0"], lfn, norm=True, min_k=28)
        out = {}
        for sname, items in cal["face_spec"].items():
            cols = []
            for k, kind in items:
                if kind == "2s":
                    cols.append(_sp(np.abs(self._rgs_l(ref[k], Wf, st[k])) - 0.6745))
                else:
                    cols.append(_sp(self._rg1_l(ref[k], Wf, st[k])))
            out[sname] = np.mean(np.column_stack(cols), axis=1)
        return out

    def _regime_scores(self, st: Dict[str, np.ndarray], pk: Dict[str, np.ndarray], cal: Dict) -> Tuple[np.ndarray, np.ndarray]:
        def _lse(zl):
            M = np.column_stack(zl)
            mx = M.max(1)
            return mx + np.log(np.mean(np.exp(M - mx[:, None]), axis=1))

        os_q = self._streams_open(st, cal)
        oc_q = _lse([_p2z(1.0 - self._wpval_upper(cal["os1"][k], cal["wop1"], os_q[k])) for k in cal["open_spec"]])

        lfn = (np.log(np.clip(pk["far"].astype(np.float64), 1e-3, 1.0)) - cal["lf_mu"]) / cal["lf_sd"]
        fs_q = self._streams_face(st, lfn, cal)
        W1 = self._k_face(cal["lfn1_fc"], cal["wfc1"], lfn, norm=False, min_k=25)
        fc_q = _lse([_p2z(1.0 - self._loc_pval(cal["fs1"][k], W1, fs_q[k])) for k in cal["face_spec"]])
        return oc_q, fc_q

    def score(self, st: Dict[str, np.ndarray], pk: Dict[str, np.ndarray], cal: Dict) -> Dict[str, np.ndarray]:
        g = g_face_gate(pk, border_aware=False)  # Strictly pan-free pure geometric gate!
        oc_q, fc_q = self._regime_scores(st, pk, cal)
        po = self._wpval_upper(cal["oc2"], cal["wop2"], oc_q)
        lfn = (np.log(np.clip(pk["far"].astype(np.float64), 1e-3, 1.0)) - cal["lf_mu"]) / cal["lf_sd"]
        W2 = self._k_face(cal["lfn2_fc"], cal["wfc2"], lfn, norm=False, min_k=25)
        pf = self._loc_pval(cal["fc2"], W2, fc_q)
        zo, zf = _p2z(1.0 - po), _p2z(1.0 - pf)
        score = (1.0 - g) * _sp(zo) + g * _sp(zf) - float(_sp(TAU_95))
        return {"score": score, "z_open": zo, "z_face": zf, "g_face": g}


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== [Phase 1 Milestone 1B] Unified Dual-Head & 4-Way Static Subspace-Residual Ablation ===", flush=True)

    # 1. Load 22.7k real shards + disjoint val/std/conf
    pk_real, manifest = load_real25k_shards()
    splits = np.array([x["split"] for x in manifest])
    srcs = np.array([x["source"] for x in manifest])
    ranks = np.array([int(x.get("fit_scale_rank", -1)) if x.get("fit_scale_rank") is not None else -1 for x in manifest])
    ok = pk_real["valid_av"]

    idx_fit = np.where((splits == "fit") & ok)[0]
    idx_fit = idx_fit[np.argsort(ranks[idx_fit])]
    idx_val = np.where((splits == "val") & ok)[0]
    idx_std = np.where((splits == "std") & ok)[0]
    idx_cnf = np.where((splits == "conf") & ok)[0]

    pk_fit = subset_np_pack(pk_real, idx_fit)
    pk_val = subset_np_pack(pk_real, idx_val)
    pk_std = subset_np_pack(pk_real, idx_std)
    pk_cnf = subset_np_pack(pk_real, idx_cnf)
    src_val, src_std, src_cnf = srcs[idx_val], srcs[idx_std], srcs[idx_cnf]
    del pk_real
    gc.collect()
    print(f"  Pure-real splits: fit={len(idx_fit):,}, val={len(idx_val):,}, std={len(idx_std):,}, conf={len(idx_cnf):,}", flush=True)

    # Load all eval packs: 21 Dev/CFG + SameID-300 + Wan 2.2 + T23
    eval_packs, meta = load_eval_packs()
    cache_dir = ROOT / "checkpoints/m_ctf/stage1_eval_cache"
    pk_sameid = torch.load(cache_dir / "v3_eval_sameid300.pt", map_location="cpu", weights_only=False)
    sameid_manifest = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())

    wan_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    wan_subs = ["real_matched"] + [f"cfg_{c:.1f}" for c in wan_cfgs]
    wan_packs = {s: torch.load(cache_dir / f"v3_eval_wan22_{s}.pt", map_location="cpu", weights_only=False) for s in wan_subs}

    t23_subs = ["ka80_clean", "ka80_pan2d", "ka80_dibr3d", "real100_clean", "real100_pan2d", "real100_dibr3d"]
    t23_raw = {s: torch.load(cache_dir / f"v3_eval_t23_raw_{s}.pt", map_location="cpu", weights_only=False) for s in t23_subs}
    t23_stab = {s: torch.load(cache_dir / f"v3_eval_t23_ego_stabilized_{s}.pt", map_location="cpu", weights_only=False) for s in t23_subs}

    all_eval_pks = dict(eval_packs)
    all_eval_pks["sameid300"] = pk_sameid
    for s in wan_subs:
        all_eval_pks[f"wan_{s}"] = wan_packs[s]
    for s in t23_subs:
        all_eval_pks[f"t23_raw_{s}"] = t23_raw[s]
        all_eval_pks[f"t23_stab_{s}"] = t23_stab[s]

    # 2. Train Head 1: Strictly Causal Cholesky-RQS Temporal Flows (strictly pan-free gate, ZERO bd_vel!)
    gf_fit = g_face_gate(pk_fit, border_aware=False)
    gf_val = g_face_gate(pk_val, border_aware=False)
    op_tr, fc_tr = gf_fit < 0.50, gf_fit >= 0.45
    op_va, fc_va = gf_val < 0.50, gf_val >= 0.45

    h1_cache_path = ROOT / "checkpoints/m_ctf/phase1_1b_h1_cache.pt"
    if h1_cache_path.exists():
        print(f"\n>>> [Head 1 CacheHit] Loading cached strict causal flow stats from {h1_cache_path}...", flush=True)
        h1c = torch.load(h1_cache_path, map_location="cpu", weights_only=False)
        h1_logs = h1c["h1_logs"]
        h1_val, h1_std, h1_cnf, h1_ev = h1c["h1_val"], h1c["h1_std"], h1c["h1_cnf"], h1c["h1_ev"]
    else:
        print("\n>>> [Head 1] Training 4 StrictCausalCholeskyRQSFlows (causal cross-attn + causal Conv1d + pan-free gate)...", flush=True)
        sub = MCTFv3RegimeSubspaces()
        sub.fit(pk_fit, gf_fit, seed=2027)
        td_tr = sub.transform_all(pk_fit)
        td_va = sub.transform_all(pk_val)

        flow_specs = [
            ("vo", "VO", StrictCausalFlowConfig(d_target=48, d_split1=12, d_cross=34, d_cond=4, t_target=31, t_cross=49, target_hz=8.0, cross_hz=12.5, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=30, batch_size=256, lr=1.0e-3, seed=2028), op_tr, op_va),
            ("ao", "AO", StrictCausalFlowConfig(d_target=40, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=31, target_hz=12.5, cross_hz=8.0, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=30, batch_size=256, lr=1.0e-3, seed=2029), op_tr, op_va),
            ("mf", "MF", StrictCausalFlowConfig(d_target=48, d_split1=12, d_cross=42, d_cond=4, t_target=49, t_cross=49, target_hz=12.5, cross_hz=12.5, causal_window_sec=0.65, d_model=160, n_layers=3, n_heads=4, epochs=30, batch_size=256, lr=1.0e-3, seed=2030), fc_tr, fc_va),
            ("af", "AF", StrictCausalFlowConfig(d_target=36, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=49, target_hz=12.5, cross_hz=12.5, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=30, batch_size=256, lr=1.0e-3, seed=2031), fc_tr, fc_va),
        ]
        h1_flows = {}
        h1_logs = {}
        for key, pref, fcfg, mtr, mva in flow_specs:
            fl, lg = train_strict_causal_flow(
                td_tr[f"y_{key}"][mtr], td_tr[f"x_{key}"][mtr], td_tr["c"][mtr],
                td_va[f"y_{key}"][mva], td_va[f"x_{key}"][mva], td_va["c"][mva],
                fcfg, dev, label=f"H1:{pref}",
            )
            h1_flows[key] = fl.cpu()
            h1_logs[key] = lg
        del td_tr, td_va
        gc.collect()

        print(">>> [Head 1] Extracting strictly causal multi-horizon innovation stats across cal + all eval packs...", flush=True)
        def _extract_h1(pk: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            td = sub.transform_all(pk)
            st = {}
            for key, pref in (("vo", "VO"), ("ao", "AO"), ("mf", "MF"), ("af", "AF")):
                fl = h1_flows[key].to(dev)
                st.update(eval_strict_causal_flow_stats(fl, td[f"y_{key}"], td[f"x_{key}"], td["c"], dev, pref, bs=256))
                fl.cpu()
            return st

        h1_val = _extract_h1(pk_val)
        h1_std = _extract_h1(pk_std)
        h1_cnf = _extract_h1(pk_cnf)
        h1_ev = {nm: _extract_h1(pk) for nm, pk in all_eval_pks.items()}
        torch.save(
            {
                "h1_logs": h1_logs,
                "h1_val": h1_val,
                "h1_std": h1_std,
                "h1_cnf": h1_cnf,
                "h1_ev": h1_ev,
                "flow_sds": {k: v.state_dict() for k, v in h1_flows.items()},
                "subspace": sub.st,
            },
            h1_cache_path,
        )
        print(f"  [SAVED Head 1 Cache] {h1_cache_path}", flush=True)

    # 3. Train Head 2: 4-Way Equal-Budget Static Subspace-Residual Ablation!
    print("\n>>> [Head 2] Fitting 4-Way Equal-Budget Static Subspace-Residual Variants (S1/S2/S3/S4)...", flush=True)
    R_fit = extract_clean_static_reps(pk_fit)
    R_val = extract_clean_static_reps(pk_val)
    R_std = extract_clean_static_reps(pk_std)
    R_cnf = extract_clean_static_reps(pk_cnf)
    R_ev = {nm: extract_clean_static_reps(pk) for nm, pk in all_eval_pks.items()}

    # Fit shared real-only eigendecompositions (`N_fit` ONLY!)
    proj_vop = SubspaceResidualProjector(d_par=64, reg=0.02).fit(R_fit["v_open"])
    proj_aop = SubspaceResidualProjector(d_par=64, reg=0.02).fit(R_fit["a_open"])
    proj_vfc = SubspaceResidualProjector(d_par=64, reg=0.02).fit(R_fit["v_face"][fc_tr])
    proj_afc = SubspaceResidualProjector(d_par=64, reg=0.02).fit(R_fit["a_face"][fc_tr])
    proj_mm = SubspaceResidualProjector(d_par=64, reg=0.02).fit(R_fit["m_m"][fc_tr])
    proj_um = SubspaceResidualProjector(d_par=64, reg=0.02).fit(R_fit["u_m"][fc_tr])

    h2_stats_val: Dict[str, Dict[str, np.ndarray]] = {}
    h2_stats_std: Dict[str, Dict[str, np.ndarray]] = {}
    h2_stats_cnf: Dict[str, Dict[str, np.ndarray]] = {}
    h2_stats_ev: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    h2_logs: Dict[str, Dict] = {}

    for var_tag, var_mode in [
        ("S1_Proj64", "proj64"),
        ("S2_Proj64_RawOrtho", "proj64_raw_ortho"),
        ("S3_Proj64_WhiteOrtho", "proj64_white_ortho"),
    ]:
        print(f"  Training Head 2 Flow Variant `{var_tag}`...", flush=True)
        # 3 clean FactorizedSubspaceResidualFlows: Open (V<->A), Face (V<->A), Face (Mouth<->Upper)
        fl_op, lg_op = train_static_subspace_flow(
            torch.from_numpy(proj_vop.transform(R_fit["v_open"], var_mode)),
            torch.from_numpy(proj_aop.transform(R_fit["a_open"], var_mode)),
            torch.from_numpy(proj_vop.transform(R_val["v_open"], var_mode)),
            torch.from_numpy(proj_aop.transform(R_val["a_open"], var_mode)),
            dev, epochs=36, bs=512, lr=1.4e-3, dm=256, seed=2040,
        )
        fl_fc, lg_fc = train_static_subspace_flow(
            torch.from_numpy(proj_vfc.transform(R_fit["v_face"][fc_tr], var_mode)),
            torch.from_numpy(proj_afc.transform(R_fit["a_face"][fc_tr], var_mode)),
            torch.from_numpy(proj_vfc.transform(R_val["v_face"][fc_va], var_mode)),
            torch.from_numpy(proj_afc.transform(R_val["a_face"][fc_va], var_mode)),
            dev, epochs=36, bs=512, lr=1.4e-3, dm=256, seed=2041,
        )
        fl_mu, lg_mu = train_static_subspace_flow(
            torch.from_numpy(proj_um.transform(R_fit["u_m"][fc_tr], var_mode)),
            torch.from_numpy(proj_mm.transform(R_fit["m_m"][fc_tr], var_mode)),
            torch.from_numpy(proj_um.transform(R_val["u_m"][fc_va], var_mode)),
            torch.from_numpy(proj_mm.transform(R_val["m_m"][fc_va], var_mode)),
            dev, epochs=36, bs=512, lr=1.4e-3, dm=256, seed=2042,
        )
        h2_logs[var_tag] = {"open": lg_op, "face_va": lg_fc, "face_mu": lg_mu}
        print(f"    {var_tag}: open_nll={lg_op['best_val_nll']}, face_va_nll={lg_fc['best_val_nll']}, face_mu_nll={lg_mu['best_val_nll']}", flush=True)

        def _eval_h2(R: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            out = {}
            out.update(eval_static_subspace_flow_stats(
                fl_op,
                torch.from_numpy(proj_vop.transform(R["v_open"], var_mode)),
                torch.from_numpy(proj_aop.transform(R["a_open"], var_mode)),
                dev, prefix="SOP",
            ))
            out.update(eval_static_subspace_flow_stats(
                fl_fc,
                torch.from_numpy(proj_vfc.transform(R["v_face"], var_mode)),
                torch.from_numpy(proj_afc.transform(R["a_face"], var_mode)),
                dev, prefix="SFC",
            ))
            out.update(eval_static_subspace_flow_stats(
                fl_mu,
                torch.from_numpy(proj_um.transform(R["u_m"], var_mode)),
                torch.from_numpy(proj_mm.transform(R["m_m"], var_mode)),
                dev, prefix="SMU",
            ))
            return out

        h2_stats_val[var_tag] = _eval_h2(R_val)
        h2_stats_std[var_tag] = _eval_h2(R_std)
        h2_stats_cnf[var_tag] = _eval_h2(R_cnf)
        h2_stats_ev[var_tag] = {nm: _eval_h2(R_ev[nm]) for nm in all_eval_pks}
        del fl_op, fl_fc, fl_mu
        torch.cuda.empty_cache()

    # S4: Clean Closed-Form Full-Rank Mahalanobis + Ridge Baseline (ZERO V_tan_cls, M_tan_m, kNN!)
    print("  Fitting Head 2 Baseline `S4_FullMaha_ClosedForm` (NO V_tan_cls / M_tan_m / kNN)...", flush=True)
    maha_p = {
        "v_cls": _gpu_fit_prec(R_fit["v_cls"], dev, 0.015, 32),
        "v_ctr": _gpu_fit_prec(R_fit["v_ctr"], dev, 0.015, 32),
        "v_cb": _gpu_fit_prec(R_fit["v_cb"], dev, 0.015, 24),
        "cg": _gpu_fit_prec(R_fit["cg"], dev, 0.015, 24),
        "wa": _gpu_fit_prec(R_fit["wa_m"], dev, 0.015, 24),
        "r_agv": _gpu_fit_ridge_prec(R_fit["v_open"], R_fit["cg"], dev, 0.02),
        "r_vga": _gpu_fit_ridge_prec(R_fit["a_open"], R_fit["v_cls"], dev, 0.02),
        "r_wagv": _gpu_fit_ridge_prec(R_fit["v_open"], R_fit["wa_m"], dev, 0.02),
        "r_mu": _gpu_fit_ridge_prec(R_fit["u_m"][fc_tr], R_fit["m_m"][fc_tr], dev, 0.02),
        "p_m": _gpu_fit_prec(R_fit["m_m"][fc_tr], dev, 0.015, 24),
    }

    def _eval_s4(R: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        a_cg = _gpu_eval_prec(R["cg"], maha_p["cg"], dev, "P_full")
        v_cls = _gpu_eval_prec(R["v_cls"], maha_p["v_cls"], dev, "P_full")
        a_wa = _gpu_eval_prec(R["wa_m"], maha_p["wa"], dev, "P_full")
        agv = _gpu_eval_ridge_prec(R["v_open"], R["cg"], maha_p["r_agv"], dev)
        vga = _gpu_eval_ridge_prec(R["a_open"], R["v_cls"], maha_p["r_vga"], dev)
        wagv = _gpu_eval_ridge_prec(R["v_open"], R["wa_m"], maha_p["r_wagv"], dev)
        return {
            "S4_v_cls": v_cls,
            "S4_v_ortho": _gpu_eval_prec(R["v_cls"], maha_p["v_cls"], dev, "P_ortho"),
            "S4_v_ctr": _gpu_eval_prec(R["v_ctr"], maha_p["v_ctr"], dev, "P_full"),
            "S4_v_cb": _gpu_eval_prec(R["v_cb"], maha_p["v_cb"], dev, "P_full"),
            "S4_a_cg": a_cg,
            "S4_a_wa": a_wa,
            "S4_agv": agv,
            "S4_vga": vga,
            "S4_pcmi_av": agv - a_cg,
            "S4_pcmi_va": vga - v_cls,
            "S4_pcmi_wav": wagv - a_wa,
            "S4_m_full": _gpu_eval_prec(R["m_m"], maha_p["p_m"], dev, "P_full"),
            "S4_m_given_u": _gpu_eval_ridge_prec(R["u_m"], R["m_m"], maha_p["r_mu"], dev),
        }

    h2_stats_val["S4_FullMaha_ClosedForm"] = _eval_s4(R_val)
    h2_stats_std["S4_FullMaha_ClosedForm"] = _eval_s4(R_std)
    h2_stats_cnf["S4_FullMaha_ClosedForm"] = _eval_s4(R_cnf)
    h2_stats_ev["S4_FullMaha_ClosedForm"] = {nm: _eval_s4(R_ev[nm]) for nm in all_eval_pks}

    # 4. Define clean specs for Head 1 (1-step vs Multi-Horizon), Head 2 Standalone (S1..S4), and Unified Dual-Head!
    h1_op_1step = {
        "V": [("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("MF_wh_ar_b2", "2s"), ("MF_white_ar_b2", "1s")],
        "A": [("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s"), ("AF_white_ar_b2", "2s")],
        "S": [("AO_wh_cr_b1", "2s"), ("VO_pcmi_all", "1s")],
    }
    h1_fc_1step = {
        "M": [("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("MF_wh_ar_b2", "2s"), ("MF_white_ar_all", "1s")],
        "S": [("MF_pcmi_all", "1s"), ("MF_pcmi_b2", "1s"), ("AF_pcmi_all", "1s"), ("AF_pcmi_b2", "1s"), ("AF_white_ar_all", "1s"), ("AF_wh_ar_b2", "1s")],
    }
    h1_op_mh = {
        "V": h1_op_1step["V"] + [("VO_vr3_ar_all", "2s")],
        "A": h1_op_1step["A"] + [("AO_vr3_ar_all", "2s")],
        "S": h1_op_1step["S"],
    }
    h1_fc_mh = {
        "M": h1_fc_1step["M"] + [("MF_vr3_ar_b2", "2s"), ("MF_vr3_ratio_b2", "2s"), ("MF_b2_b1_energy_ratio", "2s")],
        "S": h1_fc_1step["S"],
    }

    h2_flow_op = {
        "V": [("SOP_nll_vm", "1s"), ("SOP_wh_vm", "2s")],
        "A": [("SOP_nll_am", "1s"), ("SOP_wh_am", "2s")],
        "S": [("SOP_nll_agv", "1s"), ("SOP_nll_vga", "1s"), ("SOP_pgd_av", "1s"), ("SOP_pgd_va", "1s")],
    }
    h2_flow_fc = {
        "M": [("SMU_nll_agv", "1s"), ("SMU_nll_am", "1s"), ("SMU_wh_agv", "2s"), ("SFC_nll_vm", "1s")],
        "S": [("SFC_nll_agv", "1s"), ("SFC_nll_vga", "1s"), ("SFC_pgd_av", "1s"), ("SFC_pgd_va", "1s"), ("SOP_pgd_av", "1s"), ("SOP_pgd_va", "1s")],
    }
    h2_s4_op = {
        "V": [("S4_v_cls", "1s"), ("S4_v_ortho", "1s"), ("S4_v_ctr", "1s"), ("S4_v_cb", "1s")],
        "A": [("S4_a_cg", "1s"), ("S4_a_wa", "1s")],
        "S": [("S4_agv", "1s"), ("S4_vga", "1s"), ("S4_pcmi_av", "1s"), ("S4_pcmi_va", "1s"), ("S4_pcmi_wav", "1s")],
    }
    h2_s4_fc = {
        "M": [("S4_m_full", "1s"), ("S4_m_given_u", "1s"), ("S4_v_cls", "1s")],
        "S": [("S4_agv", "1s"), ("S4_vga", "1s"), ("S4_pcmi_av", "1s"), ("S4_pcmi_va", "1s"), ("S4_pcmi_wav", "1s")],
    }

    def _merge_specs(a: Dict[str, List], b: Dict[str, List]) -> Dict[str, List]:
        return {k: list(a[k]) + list(b[k]) for k in a}

    def _merge_dicts(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        d = dict(a)
        d.update(b)
        return d

    # Speaker pairing for SameID-300
    r_by_spk = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 0}
    f_by_spk = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 1}
    all_spks = sorted(r_by_spk.keys())
    dit_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Ditto"])
    son_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Sonic"])
    ir_all, if_all = np.array([r_by_spk[s] for s in all_spks]), np.array([f_by_spk[s] for s in all_spks])
    ir_dit, if_dit = np.array([r_by_spk[s] for s in dit_spks]), np.array([f_by_spk[s] for s in dit_spks])
    ir_son, if_son = np.array([r_by_spk[s] for s in son_spks]), np.array([f_by_spk[s] for s in son_spks])

    experiments = [
        # Head 1 Only ablations
        ("H1_1StepOnly", h1_op_1step, h1_fc_1step, None, True),
        ("H1_MultiHorizon", h1_op_mh, h1_fc_mh, None, True),
        # Head 2 Standalone (4-way equal budget)
        ("H2_S1_Proj64", h2_flow_op, h2_flow_fc, "S1_Proj64", True),
        ("H2_S2_RawOrtho", h2_flow_op, h2_flow_fc, "S2_Proj64_RawOrtho", True),
        ("H2_S3_WhiteOrtho", h2_flow_op, h2_flow_fc, "S3_Proj64_WhiteOrtho", True),
        ("H2_S4_FullMaha", h2_s4_op, h2_s4_fc, "S4_FullMaha_ClosedForm", True),
        # Unified Dual-Head (Head 1 Multi-Horizon + Head 2 variants!)
        ("Dual_S1_Proj64", _merge_specs(h1_op_mh, h2_flow_op), _merge_specs(h1_fc_mh, h2_flow_fc), "S1_Proj64", True),
        ("Dual_S2_RawOrtho", _merge_specs(h1_op_mh, h2_flow_op), _merge_specs(h1_fc_mh, h2_flow_fc), "S2_Proj64_RawOrtho", True),
        ("Dual_S3_WhiteOrtho", _merge_specs(h1_op_mh, h2_flow_op), _merge_specs(h1_fc_mh, h2_flow_fc), "S3_Proj64_WhiteOrtho", True),
        ("Dual_S3_LegacyCal", _merge_specs(h1_op_mh, h2_flow_op), _merge_specs(h1_fc_mh, h2_flow_fc), "S3_Proj64_WhiteOrtho", False),
        ("Dual_S4_FullMaha", _merge_specs(h1_op_mh, h2_s4_op), _merge_specs(h1_fc_mh, h2_s4_fc), "S4_FullMaha_ClosedForm", True),
    ]

    results = {}
    sid_scores = {}

    print("\n" + "=" * 146, flush=True)
    print(
        f"{'Variant':20s} | {'Avg9':>5s} {'MeanF':>5s} {'MaxF':>5s} | {'FakeAV':>6s} {'HomFR':>5s} {'Echo':>5s} {'LipA':>5s} | "
        f"{'SID':>5s} {'Dit75':>5s} {'Son75':>5s} {'FPR/TPR':>11s} | {'Dit24':>5s} {'Son12':>5s} {'Wan12':>5s} | {'T300_KA':>7s} {'T50_KA':>6s} {'T300_T50':>8s}",
        flush=True,
    )
    print("-" * 146, flush=True)

    for nm, op_sp, fc_sp, h2_key, inc_cb in experiments:
        st0 = h1_val if h2_key is None else _merge_dicts(h1_val, h2_stats_val[h2_key])
        st1 = h1_std if h2_key is None else _merge_dicts(h1_std, h2_stats_std[h2_key])
        st2 = h1_cnf if h2_key is None else _merge_dicts(h1_cnf, h2_stats_cnf[h2_key])
        cal_obj = CleanCalibrator(include_celebvhq=inc_cb)
        cal = cal_obj.fit_and_eval(op_sp, fc_sp, st0, pk_val, src_val, st1, pk_std, src_std, st2, pk_cnf, src_cnf)

        sc_dev = {}
        for ek in eval_packs:
            ste = h1_ev[ek] if h2_key is None else _merge_dicts(h1_ev[ek], h2_stats_ev[h2_key][ek])
            sc_dev[ek] = cal_obj.score(ste, eval_packs[ek], cal)["score"]
        dev_m = evaluate_score_map(sc_dev, meta)

        # Wan 2.2
        sc_wan = {}
        for s in wan_subs:
            ek = f"wan_{s}"
            ste = h1_ev[ek] if h2_key is None else _merge_dicts(h1_ev[ek], h2_stats_ev[h2_key][ek])
            sc_wan[s] = cal_obj.score(ste, wan_packs[s], cal)["score"]
        wan_mean = round(float(np.mean([auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]) for c in wan_cfgs])), 2)

        # SameID-300
        ste_sid = h1_ev["sameid300"] if h2_key is None else _merge_dicts(h1_ev["sameid300"], h2_stats_ev[h2_key]["sameid300"])
        sc_sid = cal_obj.score(ste_sid, pk_sameid, cal)["score"]
        sid_scores[nm] = sc_sid
        sid_all, sid_lo, sid_hi = paired_bootstrap_ci(sc_sid[ir_all], sc_sid[if_all])
        sid_dit = round(auc_np(sc_sid[ir_dit], sc_sid[if_dit]), 2)
        sid_son = round(auc_np(sc_sid[ir_son], sc_sid[if_son]), 2)
        sid_fpr = round(float((sc_sid[ir_all] > 0.0).mean() * 100.0), 1)
        sid_tpr = round(float((sc_sid[if_all] > 0.0).mean() * 100.0), 1)

        # T23 resolution shift & pan check
        def _sc_t23(key: str) -> np.ndarray:
            ste = h1_ev[key] if h2_key is None else _merge_dicts(h1_ev[key], h2_stats_ev[h2_key][key])
            return cal_obj.score(ste, all_eval_pks[key], cal)["score"]

        sc_tv300 = sc_dev["tv_test300"]
        sc_r100_c = _sc_t23("t23_raw_real100_clean")
        sc_ka80_c = _sc_t23("t23_raw_ka80_clean")
        sc_r100_p = _sc_t23("t23_stab_real100_pan2d")
        sc_ka80_p = _sc_t23("t23_stab_ka80_pan2d")
        t300_ka = round(auc_np(sc_tv300, sc_ka80_c), 1)
        t50_ka = round(auc_np(sc_r100_c[50:], sc_ka80_c), 1)
        t50_ka_pan = round(auc_np(sc_r100_p[50:], sc_ka80_p), 1)
        t300_t50_shift = round(auc_np(sc_tv300, sc_r100_c[50:]), 1)

        results[nm] = {
            "dev": dev_m,
            "wan22_mean": wan_mean,
            "sameid": {
                "overall": sid_all, "ci": [sid_lo, sid_hi], "ditto75": sid_dit, "sonic75": sid_son,
                "fpr": sid_fpr, "tpr": sid_tpr,
            },
            "t23": {
                "tv300_vs_ka80_clean": t300_ka,
                "tv50_vs_ka80_clean": t50_ka,
                "tv50_vs_ka80_stab_pan2d": t50_ka_pan,
                "tv300_vs_tv50_280px_shift": t300_t50_shift,
            },
        }
        print(
            f"{nm:20s} | {dev_m['Avg9_SPv2']:5.2f} {dev_m['MeanFPR']:5.2f} {dev_m['MaxFPR']:5.2f} | "
            f"{dev_m['FakeAV_All']:6.2f} {dev_m['Homol_TV_FR']:5.1f} {dev_m['MAVOS_EchoMimic']:5.1f} {dev_m['LipSyncA_All']:5.1f} | "
            f"{sid_all:5.1f} {sid_dit:5.1f} {sid_son:5.1f} {sid_fpr:4.1f}%/{sid_tpr:4.1f}% | "
            f"{dev_m['Ditto_Mean']:5.1f} {dev_m['Sonic_Mean']:5.1f} {wan_mean:5.1f} | "
            f"{t300_ka:7.1f} {t50_ka:6.1f} {t300_t50_shift:8.1f}",
            flush=True,
        )

    # Check multi-horizon individual channel X-ray on SameID-300 & Wan 2.2
    print("\n--- Head 1 New Multi-Horizon Causal Channels X-Ray (Raw AUROC) ---", flush=True)
    for k in ("MF_vr3_ar_b2", "MF_vr3_ratio_b2", "MF_b2_b1_energy_ratio", "MF_white_ar_all", "VO_vr3_ar_all", "VO_nll_ar", "MF_pcmi_all", "AF_pcmi_all"):
        a_sid = auc_np(h1_ev["sameid300"][k][ir_all], h1_ev["sameid300"][k][if_all])
        a_dit = auc_np(h1_ev["sameid300"][k][ir_dit], h1_ev["sameid300"][k][if_dit])
        a_son = auc_np(h1_ev["sameid300"][k][ir_son], h1_ev["sameid300"][k][if_son])
        a_wan = float(np.mean([auc_np(h1_ev["wan_real_matched"][k], h1_ev[f"wan_cfg_{c:.1f}"][k]) for c in wan_cfgs]))
        print(f"  {k:24s} | SID_All={a_sid:5.1f} | SID_Dit={a_dit:5.1f} | SID_Son={a_son:5.1f} | Wan22={a_wan:5.1f}", flush=True)

    # Paired bootstrap diffs on SameID-300
    print("\n--- Paired Bootstrap Diffs on SameID-300 (delta AUROC, [lo, hi], p<=0) ---", flush=True)
    for lbl, a_nm, b_nm in [
        ("Dual_S3 vs H2_S3 (Flow Gain)", "Dual_S3_WhiteOrtho", "H2_S3_WhiteOrtho"),
        ("Dual_S3 vs Dual_S1 (WhiteOrtho Gain)", "Dual_S3_WhiteOrtho", "Dual_S1_Proj64"),
        ("H1_MultiHorizon vs H1_1Step", "H1_MultiHorizon", "H1_1StepOnly"),
    ]:
        sa, sb = sid_scores[a_nm], sid_scores[b_nm]
        print(
            f"  {lbl:38s} | All: {paired_bootstrap_diff_ci(sa[ir_all], sa[if_all], sb[ir_all], sb[if_all])} "
            f"| Dit75: {paired_bootstrap_diff_ci(sa[ir_dit], sa[if_dit], sb[ir_dit], sb[if_dit])} "
            f"| Son75: {paired_bootstrap_diff_ci(sa[ir_son], sa[if_son], sb[ir_son], sb[if_son])}",
            flush=True,
        )

    out_path = ROOT / "results/m_ctf/phase1_milestone1b_ablation_report.json"
    out_path.write_text(
        json.dumps(
            {"h1_logs": h1_logs, "h2_logs": h2_logs, "results": results, "elapsed_sec": round(time.time() - t0, 1)},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {out_path} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

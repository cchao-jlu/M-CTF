#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1 Milestone 1C: End-to-End Strictly Prefix-Consistent Unified M-CTF Training & Gate 1 Verification.

Strictly ZERO future leakage from raw RGB/audio through every covariate & flow:
  - Input packs extracted via unit-tested `extract_unified_causal_3stream_pack` (`ego_stabilize=True`)
  - Strictly causal `CausalRegimeSubspaces`: fixed real-fit-pool RMS normalization (NO whole-clip rms.mean(1)!),
    strictly causal time-varying AdaLN covariates `c_8 [N, 31, 4]` & `c_12 [N, 49, 4]`!
  - Head 1: 4 `StrictCausalCholeskyRQSFlow`s (`tau_x <= tau_y`, causal left-padded Conv1d, multi-horizon VR3)
  - Head 2: Unified `SchurResidualFlow`s (exact non-Gaussian core + exact whitened orthogonal residual tail;
    ZERO `V_tan_cls`, ZERO `M_tan_m`, ZERO `k-NN`, ZERO `bd_vel`, ZERO 20+ heuristic branches!)
  - Equal-budget `5k` fit (apples-to-apples vs `SP-CTF v2.1 4,750`) + Full `22.7k` fit
  - Complete Gate 1 verification: Dev 9-Suite + 7-Domain FPR + SameID-300 (paired bootstrap CI) +
    Ditto/Sonic/Wan2.2 CFG sweeps + T23 Pan2D/DIBR-3D + `+0.8v` velocity-spoof invariance check.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf import _apply_pca_projector, _fit_pca_projector
from causal_av_jepa.m_ctf_final import TAU_95, _l2, _p2z, _sp, g_face_gate
from causal_av_jepa.unified_mctf_causal import (
    PUBLISHED_LOOKAHEAD_SEC,
    StrictCausalCholeskyRQSFlow,
    StrictCausalFlowConfig,
    eval_strict_causal_flow_stats,
    train_strict_causal_flow,
)
from scripts.phase1_ablate_dualhead_and_flows import (
    auc_np,
    paired_bootstrap_ci,
    paired_bootstrap_diff_ci,
)
from scripts.phase1_verify_1b_fixes import BalancedPanFreeCalibrator
from scripts.phase1_verify_schur_flow import SchurResidualFlow
from scripts.run_r3_step2_complete_suite import fetch_untouched_fakeavceleb_1280
from scripts.stage1_train_and_eval_mctf import subset_np_pack
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map, sha256_file


# =============================================================================
# 1. Strictly Causal Subspace Transformer (ZERO whole-clip RMS or covariate leak!)
# =============================================================================

class CausalRegimeSubspaces:
    """Real-only PCA subspaces with strictly causal time-varying `c_8 / c_12` and fit-pool RMS norm."""

    def __init__(self):
        self.st: Dict = {}

    @staticmethod
    def _t_diff(x: np.ndarray) -> np.ndarray:
        return x[:, 1:] - x[:, :-1]

    @staticmethod
    def _causal_upsample_cw(cw: np.ndarray, t_out: int = 49) -> np.ndarray:
        """Strictly causal mapping of 5 CLAP causal cumulative windows (ending at 0.8, 1.6, 2.4, 3.2, 4.0s)
        onto 49 innovation steps (timestamps 0.08..3.92s) — step `i` ONLY reads the latest completed window
        with `end_sec <= tau_i` (or zero before 0.8s)!
        """
        # cw: [B, 5, 512] -> clap_causal_cum at t_end = [0.8, 1.6, 2.4, 3.2, 4.0]
        B, _, D = cw.shape
        out = np.zeros((B, t_out, D), dtype=np.float32)
        ends = np.array([0.8, 1.6, 2.4, 3.2, 4.0], dtype=np.float32)
        taus = (np.arange(t_out, dtype=np.float32) + 1.0) / 12.5
        for i, tau in enumerate(taus):
            done = np.where(ends <= tau + 1e-5)[0]
            if len(done) > 0:
                out[:, i, :] = cw[:, int(done[-1]), :]
        return out

    def fit(self, pk_fit: Dict[str, np.ndarray], gf_fit: np.ndarray, seed: int = 2027) -> "CausalRegimeSubspaces":
        rng = np.random.default_rng(seed)
        op = gf_fit < 0.50
        fc = gf_fit >= 0.45

        def _sub(mask, max_n=6000):
            idx = np.where(mask)[0]
            if len(idx) > max_n:
                idx = rng.choice(idx, size=max_n, replace=False)
            return idx

        io, ifc = _sub(op, 6000), _sub(fc, 6000)

        d_bd = self._t_diff(_l2(pk_fit["scene_border"][io])).reshape(-1, 768)
        d_ct = self._t_diff(_l2(pk_fit["scene_center"][io])).reshape(-1, 768)
        d_cl = self._t_diff(_l2(pk_fit["scene_cls"][io])).reshape(-1, 768)
        self.st["v_op_bd"] = _fit_pca_projector(d_bd, 12)
        self.st["v_op_ct"] = _fit_pca_projector(d_ct, 24)
        self.st["v_op_cl"] = _fit_pca_projector(d_cl, 12)

        wa_o = self._t_diff(pk_fit["wavlm_acou_12hz"][io].astype(np.float32)).reshape(-1, 768)
        wp_o = self._t_diff(pk_fit["wavlm_phon_12hz"][io].astype(np.float32)).reshape(-1, 768)
        self.st["a_op_ac"] = _fit_pca_projector(wa_o, 16)
        self.st["a_op_ph"] = _fit_pca_projector(wp_o, 16)
        self.st["a_op_cw"] = _fit_pca_projector(_l2(pk_fit["clap_causal_cum"][io]).reshape(-1, 512), 16)
        whf_o = pk_fit["wavlm_25hz_hf"][io, 1:].reshape(-1, 4).astype(np.float32)
        self.st["a_op_hf_mu"] = whf_o.mean(0).astype(np.float32)
        self.st["a_op_hf_sd"] = (whf_o.std(0) + 1e-4).astype(np.float32)

        # Fit-pool global RMS standardization (100% causal, ZERO whole-clip mean/std leak!)
        rms_fit = pk_fit["aud_rms_25hz"].astype(np.float32).reshape(-1, 50, 2).mean(-1)
        self.st["rms_mu"] = float(rms_fit.mean())
        self.st["rms_sd"] = float(rms_fit.std() + 1e-4)

        d_u = self._t_diff(_l2(pk_fit["upper_12hz"][ifc])).reshape(-1, 768)
        d_m = self._t_diff(_l2(pk_fit["mouth_12hz"][ifc])).reshape(-1, 768)
        self.st["m_fc_u"] = _fit_pca_projector(d_u, 12)
        self.st["m_fc_m"] = _fit_pca_projector(d_m, 30)
        mhf_f = pk_fit["mouth_25hz_hf"][ifc, 1:].reshape(-1, 6).astype(np.float32)
        self.st["m_fc_hf_mu"] = mhf_f.mean(0).astype(np.float32)
        self.st["m_fc_hf_sd"] = (mhf_f.std(0) + 1e-4).astype(np.float32)

        wa_f = self._t_diff(pk_fit["wavlm_acou_12hz"][ifc].astype(np.float32)).reshape(-1, 768)
        wp_f = self._t_diff(pk_fit["wavlm_phon_12hz"][ifc].astype(np.float32)).reshape(-1, 768)
        self.st["a_fc_ac"] = _fit_pca_projector(wa_f, 16)
        self.st["a_fc_ph"] = _fit_pca_projector(wp_f, 24)
        whf_f = pk_fit["wavlm_25hz_hf"][ifc, 1:].reshape(-1, 4).astype(np.float32)
        self.st["a_fc_hf_mu"] = whf_f.mean(0).astype(np.float32)
        self.st["a_fc_hf_sd"] = (whf_f.std(0) + 1e-4).astype(np.float32)

        # Causal covariate standardization stats from N_fit
        far_f = pk_fit["far_12hz"].astype(np.float32)
        fdr_f = pk_fit["fdr_12hz"].astype(np.float32)
        hf_f = pk_fit["has_face_12hz"].astype(np.float32)
        c_mat = np.stack([hf_f, far_f, np.log(np.clip(far_f, 1e-3, 1.0)), fdr_f], axis=-1).reshape(-1, 4)
        self.st["c_mu"] = c_mat.mean(0).astype(np.float32)
        self.st["c_sd"] = (c_mat.std(0) + 1e-4).astype(np.float32)
        return self

    def transform_all(self, pk: Dict[str, np.ndarray], chunk_n: int = 2048) -> Dict[str, torch.Tensor]:
        N = len(pk["has_face"])
        st = self.st
        out = {
            "y_vo": np.empty((N, 31, 48), dtype=np.float32),
            "x_vo": np.empty((N, 49, 34), dtype=np.float32),
            "y_ao": np.empty((N, 49, 40), dtype=np.float32),
            "x_ao": np.empty((N, 31, 48), dtype=np.float32),
            "y_mf": np.empty((N, 49, 48), dtype=np.float32),
            "x_mf": np.empty((N, 49, 42), dtype=np.float32),
            "y_af": np.empty((N, 49, 36), dtype=np.float32),
            "x_af": np.empty((N, 49, 48), dtype=np.float32),
            "c_8": np.empty((N, 31, 4), dtype=np.float32),
            "c_12": np.empty((N, 49, 4), dtype=np.float32),
        }
        for i0 in range(0, N, chunk_n):
            i1 = min(N, i0 + chunk_n)
            B = i1 - i0

            # Strictly causal per-step covariates at 8 Hz (frames 1..31) & 12.5 Hz (frames 1..49)
            def _make_c(hf_a, far_a, fdr_a):
                raw = np.stack([
                    hf_a[:, 1:].astype(np.float32),
                    far_a[:, 1:].astype(np.float32),
                    np.log(np.clip(far_a[:, 1:].astype(np.float32), 1e-3, 1.0)),
                    fdr_a[:, 1:].astype(np.float32),
                ], axis=-1)
                return np.clip((raw - st["c_mu"]) / st["c_sd"], -5.0, 5.0).astype(np.float32)

            out["c_8"][i0:i1] = _make_c(pk["has_face_8hz"][i0:i1], pk["far_8hz"][i0:i1], pk["fdr_8hz"][i0:i1])
            out["c_12"][i0:i1] = _make_c(pk["has_face_12hz"][i0:i1], pk["far_12hz"][i0:i1], pk["fdr_12hz"][i0:i1])

            d_bd = self._t_diff(_l2(pk["scene_border"][i0:i1]))
            d_ct = self._t_diff(_l2(pk["scene_center"][i0:i1]))
            d_cl = self._t_diff(_l2(pk["scene_cls"][i0:i1]))
            y_vo = np.concatenate([
                _apply_pca_projector(d_bd.reshape(-1, 768), st["v_op_bd"]).reshape(B, 31, 12),
                _apply_pca_projector(d_ct.reshape(-1, 768), st["v_op_ct"]).reshape(B, 31, 24),
                _apply_pca_projector(d_cl.reshape(-1, 768), st["v_op_cl"]).reshape(B, 31, 12),
            ], axis=-1)

            wa = self._t_diff(pk["wavlm_acou_12hz"][i0:i1].astype(np.float32))
            wp = self._t_diff(pk["wavlm_phon_12hz"][i0:i1].astype(np.float32))
            cw_raw = self._causal_upsample_cw(_l2(pk["clap_causal_cum"][i0:i1]), 49)
            cw49 = _apply_pca_projector(cw_raw.reshape(-1, 512), st["a_op_cw"]).reshape(B, 49, 16)

            # Strictly causal fit-pool RMS standardization (ZERO future leak!)
            rms = pk["aud_rms_25hz"][i0:i1].astype(np.float32).reshape(B, 50, 2).mean(-1)
            rms_n = np.clip((rms - st["rms_mu"]) / st["rms_sd"], -5.0, 5.0)
            drms = np.diff(rms_n, axis=1)
            rms_pair = np.stack([rms_n[:, 1:], drms], axis=-1)

            wa_o = _apply_pca_projector(wa.reshape(-1, 768), st["a_op_ac"]).reshape(B, 49, 16)
            wp_o = _apply_pca_projector(wp.reshape(-1, 768), st["a_op_ph"]).reshape(B, 49, 16)
            whf_o = np.clip((pk["wavlm_25hz_hf"][i0:i1, 1:].astype(np.float32) - st["a_op_hf_mu"]) / st["a_op_hf_sd"], -5.0, 5.0)
            out["y_vo"][i0:i1] = y_vo
            out["x_vo"][i0:i1] = np.concatenate([wa_o, cw49, rms_pair], axis=-1)
            out["y_ao"][i0:i1] = np.concatenate([wa_o, wp_o, whf_o, cw49[:, :, :4]], axis=-1)
            out["x_ao"][i0:i1] = y_vo

            du = self._t_diff(_l2(pk["upper_12hz"][i0:i1]))
            dm = self._t_diff(_l2(pk["mouth_12hz"][i0:i1]))
            mhf_f = np.clip((pk["mouth_25hz_hf"][i0:i1, 1:].astype(np.float32) - st["m_fc_hf_mu"]) / st["m_fc_hf_sd"], -5.0, 5.0)
            y_mf = np.concatenate([
                _apply_pca_projector(du.reshape(-1, 768), st["m_fc_u"]).reshape(B, 49, 12),
                _apply_pca_projector(dm.reshape(-1, 768), st["m_fc_m"]).reshape(B, 49, 30),
                mhf_f,
            ], axis=-1)
            wa_f = _apply_pca_projector(wa.reshape(-1, 768), st["a_fc_ac"]).reshape(B, 49, 16)
            wp_f = _apply_pca_projector(wp.reshape(-1, 768), st["a_fc_ph"]).reshape(B, 49, 24)
            whf_f = np.clip((pk["wavlm_25hz_hf"][i0:i1, 1:].astype(np.float32) - st["a_fc_hf_mu"]) / st["a_fc_hf_sd"], -5.0, 5.0)
            out["y_mf"][i0:i1] = y_mf
            out["x_mf"][i0:i1] = np.concatenate([wp_f, wa_f, rms_pair], axis=-1)
            out["y_af"][i0:i1] = np.concatenate([wa_f, wp_f[:, :, :16], whf_f], axis=-1)
            out["x_af"][i0:i1] = y_mf

        return {k: torch.from_numpy(v) for k, v in out.items()}


def extract_causal_static_reps(pk: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Strictly causal temporal-mean & causal 4-window reps aligned to CLAP windows `[0..1.6, 0.8..2.4, 1.6..3.2, 2.4..4.0]s`."""
    sc = _l2(pk["scene_cls"].astype(np.float32))
    sct = _l2(pk["scene_center"].astype(np.float32))
    sbd = _l2(pk["scene_border"].astype(np.float32))
    m12 = _l2(pk["mouth_12hz"].astype(np.float32))
    u12 = _l2(pk["upper_12hz"].astype(np.float32))
    wa = _l2(pk["wavlm_acou_12hz"].astype(np.float32))
    cg = _l2(pk["clap_global"].astype(np.float32))   # = clap_causal_cum[:, -1]
    cw4 = _l2(pk["clap_win4"].astype(np.float32))    # 4 causal 1.6s windows ending at 1.6, 2.4, 3.2, 4.0s

    v_cls = _l2(sc.mean(1))
    v_ctr = _l2(sct.mean(1))
    v_brd = _l2(sbd.mean(1))
    v_cb = _l2(v_ctr - v_brd)
    m_m = _l2(m12.mean(1))
    u_m = _l2(u12.mean(1))
    wa_m = _l2(wa.mean(1))
    wa_sd = _l2(wa.std(1))

    # 8Hz frames aligned strictly to `[0..1.6, 0.8..2.4, 1.6..3.2, 2.4..4.0]s`: [0:13], [6:19], [13:26], [19:32]
    s4 = np.stack([
        _l2(sc[:, 0:13].mean(1)),
        _l2(sc[:, 6:19].mean(1)),
        _l2(sc[:, 13:26].mean(1)),
        _l2(sc[:, 19:32].mean(1)),
    ], axis=1).astype(np.float32)

    return {
        "v_cls": v_cls.astype(np.float32),
        "v_ctr": v_ctr.astype(np.float32),
        "v_cb": v_cb.astype(np.float32),
        "v_joint": np.concatenate([v_cls, v_ctr], axis=-1).astype(np.float32),
        "cg": cg.astype(np.float32),
        "wa_m": wa_m.astype(np.float32),
        "wa_sd": wa_sd.astype(np.float32),
        "a_joint": np.concatenate([cg, wa_m], axis=-1).astype(np.float32),
        "m_m": m_m.astype(np.float32),
        "u_m": u_m.astype(np.float32),
        "m_su": np.concatenate([m_m, _l2(m_m - u_m)], axis=-1).astype(np.float32),
        "s4": s4,
        "cw4": cw4.astype(np.float32),
    }


def load_causal_real_shards() -> Tuple[Dict[str, np.ndarray], List[Dict]]:
    shard_dir = ROOT / "checkpoints/unified_mctf_p1/causal_real_shards"
    manifest = json.load(open(ROOT / "data/mctf_stage1_real_pool/real_pool_manifest.json"))
    shards = sorted(shard_dir.glob("real_shard_*.pt"))
    assert len(shards) == 14, f"Expected 14 causal real shards, found {len(shards)}"
    print(f"Loading {len(shards)} causal real shards into RAM...", flush=True)
    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in shards]
    keys = [k for k in loaded[0].keys() if isinstance(loaded[0][k], np.ndarray)]
    merged = {k: np.concatenate([d[k] for d in loaded], axis=0) for k in keys}
    return merged, manifest


def load_causal_eval_packs() -> Tuple[Dict[str, Dict], Dict]:
    cdir = ROOT / "checkpoints/unified_mctf_p1/causal_eval_cache"
    eval_packs = {}
    base_names = [
        "mvad1616", "mvad_crf23_996", "unseen2026", "tv_test300", "vgg_test400",
        "mavos1000", "fav960", "lipsynca700", "lavdf640", "cfg_ditto_real24",
    ]
    ditto_cfgs = [0.5, 1.0, 2.0, 4.0, 7.0, 12.0]
    sonic_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    for c in ditto_cfgs:
        base_names.append(f"cfg_ditto_{c:.1f}")
    for c in sonic_cfgs:
        base_names.append(f"cfg_sonic_{c:.1f}")
    for nm in base_names:
        eval_packs[nm] = torch.load(cdir / f"causal_eval_{nm}.pt", map_location="cpu", weights_only=False)

    # Load exact metadata matching stage1_train_and_eval_mctf.py
    with h5py.File(ROOT / "features/test_mvad.h5", "r") as f:
        mv_y = f["label"][:].astype(int)
        mv_mod = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
    with h5py.File(ROOT / "features/test_mvad_crf23.h5", "r") as f:
        cr_y = f["label"][:].astype(int)
    u_meta = json.loads((ROOT / "checkpoints/m_ctf/stage1_eval_cache/unseen2026_meta.json").read_text())
    mavos_it = json.load(open(ROOT / "data/mavos_dd_1000/mavos_dd_1000_manifest.json"))
    f1280, n0 = fetch_untouched_fakeavceleb_1280(str(ROOT), n_target_pairs=320, seed=20270520)
    fav_it = f1280[n0:]
    ls_it = json.load(open(ROOT / "data/lipsynca_blind_700/lipsynca_blind_700_manifest.json"))
    lav_it = json.loads((ROOT / "checkpoints/m_ctf/stage1_eval_cache/lavdf640_meta.json").read_text())

    meta = {
        "mv_y": mv_y, "mv_mod": mv_mod, "cr_y": cr_y,
        "u_y": np.array([x["label"] for x in u_meta]),
        "u_src": np.array([x["source"] for x in u_meta]),
        "mav_y": np.array([x["label"] for x in mavos_it]),
        "mav_src": np.array([x["source"] for x in mavos_it]),
        "fav_y": np.array([x["label"] for x in fav_it]),
        "fav_src": np.array([x["source"] for x in fav_it]),
        "ls_y": np.array([x["label"] for x in ls_it]),
        "lav_y": np.array([x["label"] for x in lav_it]),
        "ditto_cfgs": ditto_cfgs,
        "sonic_cfgs": sonic_cfgs,
    }
    return eval_packs, meta


def train_and_eval_scale(
    tag: str,
    pk_fit: Dict[str, np.ndarray],
    pk_val: Dict[str, np.ndarray], src_val: np.ndarray,
    pk_std: Dict[str, np.ndarray], src_std: np.ndarray,
    pk_cnf: Dict[str, np.ndarray], src_cnf: np.ndarray,
    eval_packs: Dict[str, Dict], meta: Dict,
    extra_packs: Dict[str, Dict],
    sameid_manifest: List[Dict],
    dev: torch.device,
    save_checkpoint: bool = False,
) -> Dict:
    t0 = time.time()
    print(f"\n{'=' * 120}\n>>> [Unified M-CTF Causal `{tag}`] N_fit={len(pk_fit['has_face']):,} (ZERO bd_vel, ZERO k-NN/Tangent)\n{'=' * 120}", flush=True)

    gf_fit = g_face_gate(pk_fit, border_aware=False)
    gf_val = g_face_gate(pk_val, border_aware=False)
    op_tr, fc_tr = gf_fit < 0.50, gf_fit >= 0.45
    op_va, fc_va = gf_val < 0.50, gf_val >= 0.45

    sub = CausalRegimeSubspaces().fit(pk_fit, gf_fit, seed=2027)
    td_tr = sub.transform_all(pk_fit)
    td_va = sub.transform_all(pk_val)

    flow_specs = [
        ("vo", "VO", StrictCausalFlowConfig(d_target=48, d_split1=12, d_cross=34, d_cond=4, t_target=31, t_cross=49, target_hz=8.0, cross_hz=12.5, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2028), op_tr, op_va, "c_8"),
        ("ao", "AO", StrictCausalFlowConfig(d_target=40, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=31, target_hz=12.5, cross_hz=8.0, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2029), op_tr, op_va, "c_12"),
        ("mf", "MF", StrictCausalFlowConfig(d_target=48, d_split1=12, d_cross=42, d_cond=4, t_target=49, t_cross=49, target_hz=12.5, cross_hz=12.5, causal_window_sec=0.65, d_model=160, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2030), fc_tr, fc_va, "c_12"),
        ("af", "AF", StrictCausalFlowConfig(d_target=36, d_split1=16, d_cross=48, d_cond=4, t_target=49, t_cross=49, target_hz=12.5, cross_hz=12.5, causal_window_sec=0.65, d_model=144, n_layers=3, n_heads=4, epochs=32, batch_size=256, lr=1.0e-3, seed=2031), fc_tr, fc_va, "c_12"),
    ]
    h1_flows, h1_cfgs, h1_logs = {}, {}, {}
    for key, pref, fcfg, mtr, mva, ck in flow_specs:
        fl, lg = train_strict_causal_flow(
            td_tr[f"y_{key}"][mtr], td_tr[f"x_{key}"][mtr], td_tr[ck][mtr],
            td_va[f"y_{key}"][mva], td_va[f"x_{key}"][mva], td_va[ck][mva],
            fcfg, dev, label=f"{tag}:{pref}",
        )
        h1_flows[key] = fl.cpu()
        h1_cfgs[key] = fcfg
        h1_logs[key] = lg
    del td_tr, td_va
    gc.collect()

    all_pks = dict(eval_packs)
    all_pks.update(extra_packs)

    def _ext_h1(pk: Dict[str, np.ndarray], ret_steps: bool = False) -> Dict[str, np.ndarray]:
        td = sub.transform_all(pk)
        st = {}
        for key, pref, ck in (("vo", "VO", "c_8"), ("ao", "AO", "c_12"), ("mf", "MF", "c_12"), ("af", "AF", "c_12")):
            fl = h1_flows[key].to(dev)
            st.update(eval_strict_causal_flow_stats(fl, td[f"y_{key}"], td[f"x_{key}"], td[ck], dev, pref, bs=256, return_per_step=ret_steps))
            fl.cpu()
        return st

    print(f"  [{tag}] Extracting Head 1 strictly causal flow stats...", flush=True)
    h1_val = _ext_h1(pk_val, ret_steps=save_checkpoint)
    h1_std = _ext_h1(pk_std, ret_steps=save_checkpoint)
    h1_cnf = _ext_h1(pk_cnf, ret_steps=save_checkpoint)
    stream_keys = {"mvad1616", "mavos1000", "lavdf640", "sameid300", "cfg_ditto_real24", "cfg_ditto_2.0", "cfg_ditto_7.0"}
    h1_ev = {nm: _ext_h1(pk, ret_steps=(save_checkpoint and nm in stream_keys)) for nm, pk in all_pks.items()}

    # Head 2: Unified Schur-Residual Conditional Flows
    print(f"  [{tag}] Fitting Head 2 Unified Schur-Residual Flows...", flush=True)
    R_fit = extract_causal_static_reps(pk_fit)
    R_val = extract_causal_static_reps(pk_val)
    R_std = extract_causal_static_reps(pk_std)
    R_cnf = extract_causal_static_reps(pk_cnf)
    R_ev = {nm: extract_causal_static_reps(pk) for nm, pk in all_pks.items()}
    N_tr, N_va = len(R_fit["v_cls"]), len(R_val["v_cls"])

    schur = {
        "v_cls": SchurResidualFlow(48).fit(R_fit["v_cls"], R_val["v_cls"], dev, seed=2101),
        "v_ctr": SchurResidualFlow(48).fit(R_fit["v_ctr"], R_val["v_ctr"], dev, seed=2102),
        "v_cb": SchurResidualFlow(32).fit(R_fit["v_cb"], R_val["v_cb"], dev, seed=2103),
        "a_cg": SchurResidualFlow(48).fit(R_fit["cg"], R_val["cg"], dev, seed=2104),
        "a_wa": SchurResidualFlow(48).fit(R_fit["wa_m"], R_val["wa_m"], dev, seed=2105),
        "a_wasd": SchurResidualFlow(32).fit(R_fit["wa_sd"], R_val["wa_sd"], dev, seed=2106),
        "s_agv": SchurResidualFlow(48).fit(R_fit["cg"], R_val["cg"], dev, X_tr=R_fit["v_joint"], X_va=R_val["v_joint"], seed=2107),
        "s_vga": SchurResidualFlow(48).fit(R_fit["v_cls"], R_val["v_cls"], dev, X_tr=R_fit["a_joint"], X_va=R_val["a_joint"], seed=2108),
        "s_wagv": SchurResidualFlow(48).fit(R_fit["wa_m"], R_val["wa_m"], dev, X_tr=R_fit["v_joint"], X_va=R_val["v_joint"], seed=2109),
        "s_w4": SchurResidualFlow(48).fit(
            R_fit["cw4"].reshape(N_tr * 4, 512), R_val["cw4"].reshape(N_va * 4, 512), dev,
            X_tr=R_fit["s4"].reshape(N_tr * 4, 768), X_va=R_val["s4"].reshape(N_va * 4, 768), seed=2110,
        ),
        "m_su": SchurResidualFlow(48).fit(R_fit["m_su"][fc_tr], R_val["m_su"][fc_va], dev, seed=2111),
        "m_gu": SchurResidualFlow(48).fit(R_fit["m_m"][fc_tr], R_val["m_m"][fc_va], dev, X_tr=R_fit["u_m"][fc_tr], X_va=R_val["u_m"][fc_va], seed=2112),
    }

    def _ev_sc(R: Dict[str, np.ndarray], key_m: str = "nll_full") -> Dict[str, np.ndarray]:
        N = len(R["v_cls"])
        vc = schur["v_cls"].eval_stats(R["v_cls"], dev)
        vct = schur["v_ctr"].eval_stats(R["v_ctr"], dev)
        vcb = schur["v_cb"].eval_stats(R["v_cb"], dev)
        acg = schur["a_cg"].eval_stats(R["cg"], dev)
        awa = schur["a_wa"].eval_stats(R["wa_m"], dev)
        awasd = schur["a_wasd"].eval_stats(R["wa_sd"], dev)
        agv = schur["s_agv"].eval_stats(R["cg"], dev, X_np=R["v_joint"])
        vga = schur["s_vga"].eval_stats(R["v_cls"], dev, X_np=R["a_joint"])
        wagv = schur["s_wagv"].eval_stats(R["wa_m"], dev, X_np=R["v_joint"])
        w4 = schur["s_w4"].eval_stats(R["cw4"].reshape(N * 4, 512), dev, X_np=R["s4"].reshape(N * 4, 768))[key_m].reshape(N, 4).mean(1)
        msu = schur["m_su"].eval_stats(R["m_su"], dev)
        mgu = schur["m_gu"].eval_stats(R["m_m"], dev, X_np=R["u_m"])
        return {
            "SC_v_cls": vc[key_m], "SC_v_ortho": vc["nll_ortho"], "SC_v_ctr": vct[key_m], "SC_v_cb": vcb[key_m],
            "SC_a_cg": acg[key_m], "SC_a_wa": awa[key_m], "SC_a_wasd": awasd[key_m],
            "SC_s_agv": agv[key_m], "SC_s_vga": vga[key_m],
            "SC_s_pgd_av": agv[key_m] - acg[key_m], "SC_s_pgd_va": vga[key_m] - vc[key_m], "SC_s_pgd_wav": wagv[key_m] - awa[key_m],
            "SC_s_w4": w4, "SC_m_su": msu[key_m], "SC_m_gu": mgu[key_m],
        }

    h2_val, h2_std, h2_cnf = _ev_sc(R_val), _ev_sc(R_std), _ev_sc(R_cnf)
    h2_ev = {nm: _ev_sc(R_ev[nm]) for nm in all_pks}
    h2_core_val, h2_core_std, h2_core_cnf = _ev_sc(R_val, "nll_core"), _ev_sc(R_std, "nll_core"), _ev_sc(R_cnf, "nll_core")
    h2_core_ev = {nm: _ev_sc(R_ev[nm], "nll_core") for nm in all_pks}

    h1_op = {
        "V": [("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"), ("MF_wh_ar_b2", "2s"), ("MF_white_ar_b2", "1s")],
        "A": [("AO_nll_ar", "2s"), ("AO_white_ar_all", "2s"), ("AF_white_ar_b2", "2s")],
        "S": [("AO_wh_cr_b1", "2s"), ("VO_pcmi_all", "1s")],
    }
    h1_fc = {
        "M": [
            ("VO_nll_ar", "2s"), ("VO_wh_ar_all", "2s"), ("VO_vr3_ar_all", "2s"),
            ("MF_wh_ar_b2", "2s"), ("MF_white_ar_all", "1s"),
            ("MF_vr3_ratio_b2", "1s"), ("MF_b2_b1_energy_ratio", "1s"),
        ],
        "S": [("AF_pcmi_all", "1s"), ("AF_pcmi_b2", "1s"), ("AF_white_ar_all", "1s"), ("AF_wh_ar_b2", "1s")],
    }
    h2_op = {
        "V": [("SC_v_cls", "1s"), ("SC_v_ortho", "1s"), ("SC_v_ctr", "1s"), ("SC_v_cb", "1s")],
        "A": [("SC_a_cg", "1s"), ("SC_a_wa", "1s"), ("SC_a_wasd", "1s")],
        "S": [("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s")],
    }
    h2_fc = {
        "M": [("SC_m_su", "1s"), ("SC_m_gu", "1s"), ("SC_v_cls", "1s")],
        "S": [("SC_s_agv", "1s"), ("SC_s_vga", "1s"), ("SC_s_pgd_av", "1s"), ("SC_s_pgd_va", "1s"), ("SC_s_pgd_wav", "1s"), ("SC_s_w4", "1s")],
    }
    def _ms(a, b): return {k: list(a[k]) + list(b[k]) for k in a}
    def _md(a, b): d = dict(a); d.update(b); return d

    # Speaker pairing for SameID-300
    r_by_spk = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 0}
    f_by_spk = {x["speaker_id"]: i for i, x in enumerate(sameid_manifest) if x["label"] == 1}
    all_spks = sorted(r_by_spk.keys())
    dit_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Ditto"])
    son_spks = sorted([x["speaker_id"] for x in sameid_manifest if x["generator"] == "Sonic"])
    ir_all, if_all = np.array([r_by_spk[s] for s in all_spks]), np.array([f_by_spk[s] for s in all_spks])
    ir_dit, if_dit = np.array([r_by_spk[s] for s in dit_spks]), np.array([f_by_spk[s] for s in dit_spks])
    ir_son, if_son = np.array([r_by_spk[s] for s in son_spks]), np.array([f_by_spk[s] for s in son_spks])
    wan_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    wan_subs = ["real_matched"] + [f"cfg_{c:.1f}" for c in wan_cfgs]

    cal_obj = BalancedPanFreeCalibrator(w_wild_in_face=0.20, w_celeb_rel=0.45)

    variants = [
        ("Unified_MCTF_Full", _ms(h1_op, h2_op), _ms(h1_fc, h2_fc), _md(h1_val, h2_val), _md(h1_std, h2_std), _md(h1_cnf, h2_cnf), {k: _md(h1_ev[k], h2_ev[k]) for k in all_pks}),
        ("Abl_Head1_CausalFlowOnly", h1_op, h1_fc, h1_val, h1_std, h1_cnf, h1_ev),
        ("Abl_Head2_SchurFlowOnly", h2_op, h2_fc, h2_val, h2_std, h2_cnf, h2_ev),
        ("Abl_Head2_Core48Only", h2_op, h2_fc, h2_core_val, h2_core_std, h2_core_cnf, h2_core_ev),
    ]

    rep = {"tag": tag, "n_fit": int(len(pk_fit["has_face"])), "h1_logs": h1_logs, "variants": {}}
    sid_scores = {}
    primary_cal = None

    print(
        f"{'Variant':26s} | {'Avg9':>5s} {'MeanF':>5s} {'MaxF':>5s} | {'MVAD':>5s} {'Fav':>5s} {'HomFR':>5s} {'MAV':>5s} {'Echo':>5s} {'UgVu':>5s} {'LipA':>5s} | "
        f"{'SID':>5s} {'Dit75':>5s} {'Son75':>5s} {'FPR/TPR':>11s} | {'Dit24':>5s} {'Son12':>5s} {'Wan12':>5s}",
        flush=True,
    )
    print("-" * 142, flush=True)

    for vnm, osp, fsp, s0, s1, s2, evm in variants:
        cal = cal_obj.fit_and_eval(osp, fsp, s0, pk_val, src_val, s1, pk_std, src_std, s2, pk_cnf, src_cnf)
        if vnm == "Unified_MCTF_Full":
            primary_cal = cal

        sc_dev = {ek: cal_obj.score(evm[ek], eval_packs[ek], cal)["score"] for ek in eval_packs}
        dv = evaluate_score_map(sc_dev, meta)

        sc_wan = {s: cal_obj.score(evm[f"wan22_{s}"], extra_packs[f"wan22_{s}"], cal)["score"] for s in wan_subs}
        w_cfg = {f"{c:.1f}": round(auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]), 2) for c in wan_cfgs}
        wm = round(float(np.mean(list(w_cfg.values()))), 2)

        ss = cal_obj.score(evm["sameid300"], extra_packs["sameid300"], cal)["score"]
        sid_scores[vnm] = ss
        sa, slo, shi = paired_bootstrap_ci(ss[ir_all], ss[if_all])
        sd, sson = round(auc_np(ss[ir_dit], ss[if_dit]), 2), round(auc_np(ss[ir_son], ss[if_son]), 2)
        sfpr, stpr = round(float((ss[ir_all] > 0).mean() * 100.0), 2), round(float((ss[if_all] > 0).mean() * 100.0), 2)

        # T23 causal-stabilized & raw pan/dibr checks
        t23_out = {}
        for mode_t in ("stab", "raw"):
            sc_t = {s: cal_obj.score(evm[f"t23_{mode_t}_{s}"], extra_packs[f"t23_{mode_t}_{s}"], cal)["score"]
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

        rep["variants"][vnm] = {
            "dev": dv,
            "wan22": {"CFG": w_cfg, "Mean": wm},
            "sameid300": {"overall": sa, "ci": [slo, shi], "ditto75": sd, "sonic75": sson, "fpr": sfpr, "tpr": stpr},
            "t23": t23_out,
        }
        print(
            f"{vnm:26s} | {dv['Avg9_SPv2']:5.2f} {dv['MeanFPR']:5.2f} {dv['MaxFPR']:5.2f} | "
            f"{dv['MVAD_All']:5.1f} {dv['FakeAV_All']:5.1f} {dv['Homol_TV_FR']:5.1f} {dv['MAVOS_All']:5.1f} {dv['MAVOS_EchoMimic']:5.1f} {dv['Unseen26_UgVu']:5.1f} {dv['LipSyncA_All']:5.1f} | "
            f"{sa:5.1f} {sd:5.1f} {sson:5.1f} {sfpr:4.1f}%/{stpr:4.1f}% | "
            f"{dv['Ditto_Mean']:5.1f} {dv['Sonic_Mean']:5.1f} {wm:5.1f}",
            flush=True,
        )

    # Raw one-sided NLL cross-CFG sign-flipping verification
    sc_nll_dev = {ek: h1_ev[ek]["MF_nll_ar"] for ek in eval_packs}
    rep["variants"]["Abl_NLLOnly_MF"] = {
        "dev": evaluate_score_map(sc_nll_dev, meta),
        "wan22": {f"{c:.1f}": round(auc_np(h1_ev["wan22_real_matched"]["MF_nll_ar"], h1_ev[f"wan22_cfg_{c:.1f}"]["MF_nll_ar"]), 2) for c in wan_cfgs},
    }

    # Paired bootstrap diff (Full vs Head2-Only) on SameID-300
    sa_f, sb_f = sid_scores["Unified_MCTF_Full"], sid_scores["Abl_Head2_SchurFlowOnly"]
    rep["sameid_flow_gain_bootstrap"] = {
        "overall": paired_bootstrap_diff_ci(sa_f[ir_all], sa_f[if_all], sb_f[ir_all], sb_f[if_all]),
        "ditto75": paired_bootstrap_diff_ci(sa_f[ir_dit], sa_f[if_dit], sb_f[ir_dit], sb_f[if_dit]),
        "sonic75": paired_bootstrap_diff_ci(sa_f[ir_son], sa_f[if_son], sb_f[ir_son], sb_f[if_son]),
    }

    # +0.8v Velocity Spoof Invariance Check on Pure Geometric Gate
    pk_spoof = dict(eval_packs["mvad1616"])
    pk_spoof["scene_border"] = pk_spoof["scene_border"].copy()
    pk_spoof["scene_border"][:, 1::2] = -pk_spoof["scene_border"][:, 1::2]  # massive +0.8v border velocity spoof!
    g_clean = g_face_gate(eval_packs["mvad1616"], border_aware=False)
    g_spoof = g_face_gate(pk_spoof, border_aware=False)
    rep["velocity_spoof_gate_max_drift"] = float(np.max(np.abs(g_spoof - g_clean)))

    print(f"  [{tag}] SameID-300 Flow Gain Bootstrap (Full - Head2Only): {rep['sameid_flow_gain_bootstrap']}", flush=True)
    print(f"  [{tag}] 7-Domain Real FPRs (Full): {rep['variants']['Unified_MCTF_Full']['dev']['FPRs']}", flush=True)
    print(f"  [{tag}] T23 Causal-Stab (Full): {rep['variants']['Unified_MCTF_Full']['t23']['stab']}", flush=True)
    print(f"  [{tag}] T23 Raw         (Full): {rep['variants']['Unified_MCTF_Full']['t23']['raw']}", flush=True)
    print(f"  [{tag}] +0.8v Velocity-Spoof Gate Drift = {rep['velocity_spoof_gate_max_drift']:.6f} (must be 0.000000)", flush=True)

    if save_checkpoint:
        ck_dir = ROOT / "checkpoints/unified_mctf_p1"
        ck_dir.mkdir(parents=True, exist_ok=True)
        ck_p = ck_dir / "unified_mctf_p1_full_model.pt"
        torch.save(
            {
                "version": "unified_mctf_p1_causal_v1",
                "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
                "subspace": sub.st,
                "h1_cfgs": {k: asdict(v) for k, v in h1_cfgs.items()},
                "h1_sds": {k: v.state_dict() for k, v in h1_flows.items()},
                "schur_st": {k: v.st for k, v in schur.items()},
                "schur_sds": {k: (v.flow_head.state_dict() if v.flow_head is not None else None) for k, v in schur.items()},
                "cal": primary_cal,
            },
            ck_p,
        )
        rep["checkpoint_path"] = str(ck_p)
        rep["checkpoint_sha256"] = sha256_file(ck_p)

        # Save per-step streaming stats cache for Phase 2 Finite-Horizon Prefix-Max!
        st_p = ck_dir / "unified_mctf_p1_streaming_stats_cache.pt"
        torch.save(
            {
                "h1_val": h1_val, "h1_std": h1_std, "h1_cnf": h1_cnf,
                "h2_val": h2_val, "h2_std": h2_std, "h2_cnf": h2_cnf,
                "src_val": src_val, "src_std": src_std, "src_cnf": src_cnf,
                "pk_val_meta": {k: pk_val[k] for k in ("has_face", "far", "fdr", "has_face_12hz", "far_12hz", "fdr_12hz")},
                "pk_std_meta": {k: pk_std[k] for k in ("has_face", "far", "fdr", "has_face_12hz", "far_12hz", "fdr_12hz")},
                "pk_cnf_meta": {k: pk_cnf[k] for k in ("has_face", "far", "fdr", "has_face_12hz", "far_12hz", "fdr_12hz")},
                "h1_ev": h1_ev, "h2_ev": h2_ev,
            },
            st_p,
        )
        print(f"  [SAVED] Model: {ck_p} (SHA={rep['checkpoint_sha256'][:16]}...) | Streaming Cache: {st_p}", flush=True)

    rep["elapsed_sec"] = round(time.time() - t0, 1)
    return rep


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== [Phase 1 Milestone 1C] End-to-End Strictly Prefix-Consistent Unified M-CTF Training & Gate 1 ===", flush=True)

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

    sameid_manifest = json.loads((ROOT / "data/v3_sameid_audiodriven_blind300/sameid_audiodriven_blind300_manifest.json").read_text())

    # 1. Equal-Budget `5k` run (apples-to-apples vs SP-CTF v2.1 4,750 fit!)
    pk_fit_5k = subset_np_pack(pk_fit_full, np.arange(5000))
    rep_5k = train_and_eval_scale(
        "5k_EqualBudget", pk_fit_5k, pk_val, src_val, pk_std, src_std, pk_cnf, src_cnf,
        eval_packs, meta, extra_packs, sameid_manifest, dev, save_checkpoint=False,
    )
    del pk_fit_5k
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Full `22.7k` run (saves locked Phase 1 checkpoint + Phase 2 streaming stats cache!)
    rep_full = train_and_eval_scale(
        "Full_22.7k", pk_fit_full, pk_val, src_val, pk_std, src_std, pk_cnf, src_cnf,
        eval_packs, meta, extra_packs, sameid_manifest, dev, save_checkpoint=True,
    )

    out_p = ROOT / "results/unified_mctf_p1/phase1_gate1_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "version": "unified_mctf_p1_causal_v1",
                "published_lookahead_sec": PUBLISHED_LOOKAHEAD_SEC,
                "scale_5k": rep_5k,
                "scale_full": rep_full,
                "total_elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== [PHASE 1 GATE 1 COMPLETE] Saved {out_p} (total {time.time() - t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()

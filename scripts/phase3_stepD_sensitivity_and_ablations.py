#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E3 + E4 Hyperparameter Sensitivity and Sub-Component Ablation Sweep on Frozen Unified M-CTF v2."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_final import TAU_95, _dz, _p2z, _sp, g_face_gate
from causal_av_jepa.m_ctf_v3 import CholeskyRQSHeadV3
from causal_av_jepa.unified_mctf_causal import (
    StrictCausalCholeskyRQSFlow,
    StrictCausalFlowConfig,
    eval_strict_causal_flow_stats,
)
from scripts.phase1_ablate_dualhead_and_flows import auc_np
from scripts.phase1_5b_schur_kinematics_and_tailcal import (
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
from scripts.phase1c_train_and_verify_gate1 import (
    CausalRegimeSubspaces,
    load_causal_eval_packs,
    load_causal_real_shards,
)
from scripts.phase2_t23_calibration_and_highrecall_pan import compute_5stratum_conditional_fprs
from scripts.stage1_train_and_lock_mctf_v3 import evaluate_score_map, sha256_file


class ConfigurableLoc2DCalibrator(Loc2DPanFreeCalibrator):
    def __init__(
        self,
        w_wild_in_face: float = 0.30,
        w_celeb_rel: float = 0.45,
        face_bw: float = 0.35,
        lam_ctx: float = 1.0,
        kappa: float = 1.5,
        k_pval: int = 25,
        k_rg: int = 28,
        dz_mode: str = "dz",        # "dz", "1s" (kappa->inf), "2s" (folded median)
        agg_mode: str = "lse",      # "lse", "mean", "max"
        gate_mode: str = "smooth",  # "smooth", "hard", "raw_has_face", "open_only", "equal_half"
        mix_mode: str = "softplus", # "softplus", "linear_z"
    ):
        super().__init__(
            w_wild_in_face=w_wild_in_face,
            w_celeb_rel=w_celeb_rel,
            face_bw=face_bw,
            lam_ctx=lam_ctx,
            kappa=kappa,
        )
        self.k_pval = k_pval
        self.k_rg = k_rg
        self.dz_mode = dz_mode
        self.agg_mode = agg_mode
        self.gate_mode = gate_mode
        self.mix_mode = mix_mode

    def _gate_fn(self, pk: Dict[str, np.ndarray], for_pool_split: bool = False) -> np.ndarray:
        if self.gate_mode == "raw_has_face":
            return pk["has_face"].astype(np.float64)
        gf = g_face_gate(pk, border_aware=False)
        if for_pool_split:
            return gf
        if self.gate_mode == "hard":
            return (gf >= 0.50).astype(np.float64)
        if self.gate_mode == "open_only":
            return np.zeros_like(gf)
        if self.gate_mode == "equal_half":
            return np.full_like(gf, 0.50)
        return gf

    def _map_ch(self, z: np.ndarray, kind: str) -> np.ndarray:
        if kind == "2s":
            return _sp(np.abs(z) - 0.6745)
        if kind == "dz":
            if self.dz_mode == "1s":
                return _sp(z)
            if self.dz_mode == "2s":
                return _sp(np.abs(z) - 0.6745)
            return _dz(z, self.kappa)
        return _sp(z)

    def _agg(self, zl: List[np.ndarray]) -> np.ndarray:
        M = np.column_stack(zl)
        if self.agg_mode == "mean":
            return np.mean(M, axis=1)
        if self.agg_mode == "max":
            return np.max(M, axis=1)
        mx = M.max(1)
        return mx + np.log(np.mean(np.exp(M - mx[:, None]), axis=1))

    def _streams_face_2d(self, st: Dict[str, np.ndarray], c_q: np.ndarray, cal: Dict) -> Dict[str, np.ndarray]:
        ref = cal["ref_fc"]
        Wf = self._k_face_2d(cal["c0_fc"], cal["wfc0"], c_q, norm=True, min_k=self.k_rg)
        out = {}
        for sname, items in cal["face_spec"].items():
            cols = []
            for k, kind in items:
                z = self._rg1_l(ref[k], Wf, st[k]) if kind == "1s" else self._rgs_l(ref[k], Wf, st[k])
                cols.append(self._map_ch(z, kind))
            out[sname] = np.mean(np.column_stack(cols), axis=1)
        return out

    def _regime_scores_2d(self, st: Dict[str, np.ndarray], pk: Dict[str, np.ndarray], uctx: np.ndarray, cal: Dict):
        os_q = self._streams_open(st, cal)
        oc_q = self._agg([_p2z(1.0 - self._wpval_upper(cal["os1"][k], cal["wop1"], os_q[k])) for k in cal["open_spec"]])

        c_q = self._make_c2(pk, uctx, cal["lf_mu"], cal["lf_sd"])
        fs_q = self._streams_face_2d(st, c_q, cal)
        W1 = self._k_face_2d(cal["c1_fc"], cal["wfc1"], c_q, norm=False, min_k=self.k_pval)
        fc_q = self._agg([_p2z(1.0 - self._loc_pval(cal["fs1"][k], W1, fs_q[k])) for k in cal["face_spec"]])
        return oc_q, fc_q, c_q

    def fit_2d(self, open_spec, face_spec, st0, pk0, u0, s0, st1, pk1, u1, s1, st2, pk2, u2, s2) -> Dict:
        gf0 = self._gate_fn(pk0, for_pool_split=True)
        gf1 = self._gate_fn(pk1, for_pool_split=True)
        gf2 = self._gate_fn(pk2, for_pool_split=True)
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
            "w_wild_in_face": self.w_wild_in_face, "w_celeb_rel": self.w_celeb_rel,
            "face_bw": self.face_bw, "kappa": self.kappa,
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
        g = self._gate_fn(pk, for_pool_split=False)
        oc_q, fc_q, c_q = self._regime_scores_2d(st, pk, uctx, cal)
        po = self._wpval_upper(cal["oc2"], cal["wop2"], oc_q)
        W2 = self._k_face_2d(cal["c2_fc"], cal["wfc2"], c_q, norm=False, min_k=self.k_pval)
        pf = self._loc_pval(cal["fc2"], W2, fc_q)
        zo, zf = _p2z(1.0 - po), _p2z(1.0 - pf)
        if self.mix_mode == "linear_z":
            score = (1.0 - g) * zo + g * zf - float(TAU_95)
        else:
            score = (1.0 - g) * _sp(zo) + g * _sp(zf) - float(_sp(TAU_95))
        return {"score": score, "z_open": zo, "z_face": zf, "g_face": g}


def main():
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt_p = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
    sc_p = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_streaming_cache.pt"
    sha_ck = sha256_file(ckpt_p)
    assert sha_ck == "28f7815c4bdb79eb63455fe0e9486f2538189bbc13b834224e9deb783eba0984", f"Unexpected ckpt SHA: {sha_ck}"
    print(f"[Verified Locked Model SHA256] {sha_ck[:16]}...", flush=True)

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    sc = torch.load(sc_p, map_location="cpu", weights_only=False)

    st_val = {**sc["h1_val"], **sc["h2_val"]}
    st_std = {**sc["h1_std"], **sc["h2_std"]}
    st_cnf = {**sc["h1_cnf"], **sc["h2_cnf"]}
    st_ev = {k: {**sc["h1_ev"][k], **sc["h2_ev"][k]} for k in sc["h1_ev"]}

    pk_val_m, pk_std_m, pk_cnf_m = sc["pk_val_meta"], sc["pk_std_meta"], sc["pk_cnf_meta"]
    src_val, src_std, src_cnf = sc["src_val"], sc["src_std"], sc["src_cnf"]
    u_val, u_std, u_cnf, u_ev = sc["u_val"], sc["u_std"], sc["u_cnf"], sc["u_ev"]

    eval_packs, meta = load_causal_eval_packs()
    cdir = ROOT / "checkpoints/unified_mctf_p1/causal_eval_cache"
    wan_cfgs = [1.0, 2.0, 4.0, 7.5, 12.0]
    wan_subs = ["real_matched"] + [f"cfg_{c:.1f}" for c in wan_cfgs]
    extra_packs = {f"wan22_{s}": torch.load(cdir / f"causal_eval_wan22_{s}.pt", map_location="cpu", weights_only=False) for s in wan_subs}

    # Pre-extract frozen flow stats once on the 6 held-out blind suites
    sub = CausalRegimeSubspaces()
    sub.st = ckpt["subspace"]
    flows = {}
    for key in ("vo", "ao", "mf", "af"):
        fl = StrictCausalCholeskyRQSFlow(StrictCausalFlowConfig(**ckpt["h1_cfgs"][key])).to(dev).eval()
        fl.load_state_dict(ckpt["h1_sds"][key], strict=True)
        flows[key] = fl
    schur = {}
    for k, st_d in ckpt["schur_v15b_st"].items():
        obj = UnifiedSchurResidualFlow(d_par=int(st_d["dp"].item()), standardize=("sdy" in st_d))
        obj.st = st_d
        if ckpt["schur_v15b_sds"][k] is not None:
            head = CholeskyRQSHeadV3(64, int(st_d["dp"].item()), num_bins=8, spline_bound=6.0)
            head.load_state_dict(ckpt["schur_v15b_sds"][k], strict=True)
            obj.flow_head = head.eval()
        schur[k] = obj
    prop32 = MacroScenePropensity(k_pca=32)
    prop32.st = ckpt["macro_propensity_st"]

    blind_cfg = [
        ("LTX2_120", ROOT / "data/phase3_ltx2_jointav_blind120/ltx2_jointav_blind120_manifest.json", "causal_LTX2_JointAV_Blind_120.pt", True),
        ("Hallo3_100", ROOT / "data/phase3_hallo3_sameid_blind100/hallo3_sameid_blind100_manifest.json", "causal_Hallo3_SameID_Blind_100.pt", False),
        ("THB_600", ROOT / "data/homol_avatar_blind_600/homol_avatar_blind600_manifest.json", "causal_Homol_Avatar_Blind_600.pt", True),
        ("NativeAV_300", ROOT / "data/v3_unseen_t2av2026_blind300/unseen_t2av2026_blind300_manifest.json", "causal_Unseen_T2AV_2026_Blind_300.pt", True),
        ("OpenT2AV_600", ROOT / "data/open_t2av_blind_600/open_t2av_blind600_manifest.json", "causal_Open_T2AV_Blind_600.pt", True),
        ("DFDC_600", ROOT / "data/dfdc_blind_600/dfdc_blind_600_manifest.json", "causal_DFDC_Blind_600.pt", False),
    ]
    p3_dir = ROOT / "cache/unified_mctf_p3_blind"
    blind_pks, blind_st, blind_u32, blind_y = {}, {}, {}, {}
    with torch.no_grad():
        for bnm, mp, pt_nm, _ in blind_cfg:
            items = json.loads(mp.read_text())
            pk_b = torch.load(p3_dir / pt_nm, map_location="cpu", weights_only=False)
            td = sub.transform_all(pk_b)
            h1_b = {}
            for key, pref, ck in (("vo", "VO", "c_8"), ("ao", "AO", "c_12"), ("mf", "MF", "c_12"), ("af", "AF", "c_12")):
                h1_b.update(eval_strict_causal_flow_stats(flows[key], td[f"y_{key}"], td[f"x_{key}"], td[ck], dev, pref, bs=128))
            h2_b = eval_schur_v15b(schur, extract_causal_reps_v15b(pk_b), dev)
            blind_pks[bnm] = pk_b
            blind_st[bnm] = {**h1_b, **h2_b}
            blind_u32[bnm] = prop32.transform(pk_b)
            blind_y[bnm] = np.array([int(x["label"]) for x in items], dtype=np.int64)
    for fl in flows.values():
        fl.cpu()
    torch.cuda.empty_cache()
    print(f"[Pre-extracted 6 blind suites in {time.time() - t0:.1f}s]", flush=True)

    def run_cfg(tag: str, u_bundle=None, **kw) -> Dict:
        uv0, uv1, uv2, uev_d, ubl_d = (u_val, u_std, u_cnf, u_ev, blind_u32) if u_bundle is None else u_bundle
        obj = ConfigurableLoc2DCalibrator(**kw)
        cal = obj.fit_2d(
            OPEN_SPEC_FULL, FACE_SPEC_FULL,
            st_val, pk_val_m, uv0, src_val,
            st_std, pk_std_m, uv1, src_std,
            st_cnf, pk_cnf_m, uv2, src_cnf,
        )
        sc_dev = {ek: obj.score_2d(st_ev[ek], eval_packs[ek], uev_d[ek], cal)["score"] for ek in eval_packs}
        dv = evaluate_score_map(sc_dev, meta)
        grp_fprs = compute_5stratum_conditional_fprs(sc_dev, eval_packs, meta)

        sc_wan = {s: obj.score_2d(st_ev[f"wan22_{s}"], extra_packs[f"wan22_{s}"], uev_d[f"wan22_{s}"], cal)["score"] for s in wan_subs}
        w_vals = [round(auc_np(sc_wan["real_matched"], sc_wan[f"cfg_{c:.1f}"]), 2) for c in wan_cfgs]
        wan_mean = round(float(np.mean(w_vals)), 2)

        dev_avg = round(float(dv["Avg9_SPv2"]), 2)
        ditto_mean = round(float(dv["Ditto_Mean"]), 2)
        suite3_min = round(min(dev_avg, ditto_mean, wan_mean), 2)
        suite3_avg = round(float(np.mean([dev_avg, ditto_mean, wan_mean])), 2)

        bl_res = {}
        gen4_aucs, gen4_tprs, all6_fprs = [], [], []
        tot_r_fp, tot_r_n = 0, 0
        for bnm, _, _, is_g4 in blind_cfg:
            sb = obj.score_2d(blind_st[bnm], blind_pks[bnm], ubl_d[bnm], cal)["score"]
            yb = blind_y[bnm]
            sr, sf = sb[yb == 0], sb[yb == 1]
            b_auc = round(float(auc_np(sr, sf)), 2)
            b_fpr = round(float((sr > 0.0).mean() * 100.0), 2)
            b_tpr = round(float((sf > 0.0).mean() * 100.0), 2)
            tot_r_fp += int((sr > 0.0).sum())
            tot_r_n += len(sr)
            bl_res[bnm] = {"auroc": b_auc, "fpr": b_fpr, "tpr": b_tpr}
            all6_fprs.append(b_fpr)
            if is_g4:
                gen4_aucs.append(b_auc)
                gen4_tprs.append(b_tpr)

        res = {
            "tag": tag,
            "params": kw,
            "dev_avg": dev_avg,
            "ditto": ditto_mean,
            "wan22": wan_mean,
            "suite3_min": suite3_min,
            "suite3_avg": suite3_avg,
            "source_max_fpr": round(float(dv["MaxFPR"]), 2),
            "source_mean_fpr": round(float(dv["MeanFPR"]), 2),
            "group_max_fpr": round(float(grp_fprs["Worst_Stratum_FPR"]), 2),
            "group_fprs": grp_fprs,
            "heldout_gen4_mean_auroc": round(float(np.mean(gen4_aucs)), 2),
            "heldout_gen4_mean_tpr": round(float(np.mean(gen4_tprs)), 2),
            "heldout_max6_fpr": round(float(max(all6_fprs)), 2),
            "heldout_pooled_fpr": round(100.0 * tot_r_fp / tot_r_n, 2),
            "heldout_suites": bl_res,
        }
        print(
            f"{tag:34s} | Dev={dev_avg:5.2f} Dit={ditto_mean:5.2f} Wan={wan_mean:5.2f} | "
            f"Min={suite3_min:5.2f} Avg={suite3_avg:5.2f} | SrcFPR={res['source_max_fpr']:4.2f} GrpFPR={res['group_max_fpr']:4.2f} | "
            f"HO4_AUC={res['heldout_gen4_mean_auroc']:5.2f} HO4_TPR={res['heldout_gen4_mean_tpr']:5.2f} HO_MaxFPR={res['heldout_max6_fpr']:4.2f} (Pool={res['heldout_pooled_fpr']:4.2f})",
            flush=True,
        )
        return res

    report = {"verified_ckpt_sha256": sha_ck, "sweeps": {}}

    print("\n=== [0] Baseline Parity Check ===", flush=True)
    base = run_cfg("Default_Locked (M-CTF Ours)")
    assert base["dev_avg"] == 76.59 and base["ditto"] == 84.52 and base["wan22"] == 73.33, f"Parity mismatch: {base}"
    assert base["source_max_fpr"] == 5.00 and base["group_max_fpr"] == 3.50, f"FPR parity mismatch: {base}"
    assert base["heldout_gen4_mean_auroc"] == 75.86 and base["heldout_max6_fpr"] == 3.33, f"Heldout parity mismatch: {base}"
    report["baseline_locked"] = base

    print("\n=== [E3-A & E4-DeadZone] Dead-Zone Width kappa & Kinematic Tail Form ===", flush=True)
    report["sweeps"]["kappa_and_deadzone"] = [
        run_cfg("dz_1sided (kappa -> inf)", dz_mode="1s"),
        run_cfg("dz_folded_2s (psi(|z|-c0))", dz_mode="2s"),
        run_cfg("kappa = 0.0 (sym no dead-zone)", kappa=0.0),
        run_cfg("kappa = 0.5", kappa=0.5),
        run_cfg("kappa = 1.0", kappa=1.0),
        run_cfg("kappa = 1.5 (Default)", kappa=1.5),
        run_cfg("kappa = 2.0", kappa=2.0),
        run_cfg("kappa = 3.0", kappa=3.0),
    ]

    print("\n=== [E3-B] 2D Kernel Neighborhood Size k (k_pval, k_rg=k+3) ===", flush=True)
    report["sweeps"]["k_neighbors_coupled"] = [
        run_cfg(f"k = {kv} (k_rg={kv+3})", k_pval=kv, k_rg=kv+3)
        for kv in (10, 15, 25, 40, 60, 100)
    ]

    print("\n=== [E3-B2] 2D Conformal k_pval Only (k_rg=28 fixed) ===", flush=True)
    report["sweeps"]["k_pval_only"] = [
        run_cfg(f"k_pval = {kv} (k_rg=28)", k_pval=kv, k_rg=28)
        for kv in (10, 15, 25, 40, 60, 100)
    ]

    print("\n=== [E3-C] 2D Kernel Bandwidth Floor h_min (face_bw) ===", flush=True)
    report["sweeps"]["bandwidth_h"] = [
        run_cfg(f"h_min = {hv:.2f}", face_bw=hv)
        for hv in (0.15, 0.25, 0.35, 0.50, 0.75)
    ]

    print("\n=== [E3-D] 2D Scene-Context Weight lambda_ctx ===", flush=True)
    report["sweeps"]["lambda_ctx"] = [
        run_cfg(f"lambda_ctx = {lv:.2f}", lam_ctx=lv)
        for lv in (0.00, 0.25, 0.50, 1.00, 1.50, 2.00)
    ]

    print("\n=== [E4-Gate] Geometric Face Gate g_face Ablations ===", flush=True)
    report["sweeps"]["gate_mode"] = [
        run_cfg("Gate: No Gate (Open-Only, g=0)", gate_mode="open_only"),
        run_cfg("Gate: Equal 50/50 Mix (g=0.5)", gate_mode="equal_half"),
        run_cfg("Gate: Raw Presence (I_face)", gate_mode="raw_has_face"),
        run_cfg("Gate: Hard Binary (I{g>=0.5})", gate_mode="hard"),
        run_cfg("Gate: Smooth Geometric (Ours)", gate_mode="smooth"),
    ]

    print("\n=== [E4-Aggregation] Subgroup Aggregation Eq.(9) & Outer Softplus Eq.(10) ===", flush=True)
    report["sweeps"]["aggregation_and_mixing"] = [
        run_cfg("Agg: Arithmetic Mean", agg_mode="mean"),
        run_cfg("Agg: Hard Maximum", agg_mode="max"),
        run_cfg("Agg: Log-Sum-Exp (Ours, Eq.9)", agg_mode="lse"),
        run_cfg("Mix: Linear Normal z (No psi)", mix_mode="linear_z"),
    ]

    print("\n=== [E3-E] Macro-Scene Context PCA Dimensionality d_ctx ===", flush=True)
    pk_real, manifest = load_causal_real_shards()
    splits = np.array([x["split"] for x in manifest])
    srcs = np.array([x["source"] for x in manifest])
    ranks = np.array([int(x.get("fit_scale_rank", -1)) if x.get("fit_scale_rank") is not None else -1 for x in manifest])
    ok = pk_real["valid_av"]
    idx_fit = np.where((splits == "fit") & ok)[0]
    idx_fit = idx_fit[np.argsort(ranks[idx_fit])]
    idx_val = np.where((splits == "val") & ok)[0]
    idx_std = np.where((splits == "std") & ok)[0]
    idx_cnf = np.where((splits == "conf") & ok)[0]

    pk_fit_v = {
        "has_face": pk_real["has_face"][idx_fit],
        "far": pk_real["far"][idx_fit],
        "fdr": pk_real["fdr"][idx_fit],
        "scene_cls": pk_real["scene_cls"][idx_fit],
    }
    src_fit = srcs[idx_fit]
    pk_val_v = {"scene_cls": pk_real["scene_cls"][idx_val]}
    pk_std_v = {"scene_cls": pk_real["scene_cls"][idx_std]}
    pk_cnf_v = {"scene_cls": pk_real["scene_cls"][idx_cnf]}
    del pk_real
    gc.collect()

    all_ev_pks = {**eval_packs, **extra_packs}
    dctx_list = []
    for k_pca in (8, 16, 32, 64, 128):
        pr = MacroScenePropensity(k_pca=k_pca, reg=0.05).fit(pk_fit_v, src_fit)
        ub = (
            pr.transform(pk_val_v),
            pr.transform(pk_std_v),
            pr.transform(pk_cnf_v),
            {ek: pr.transform(pk) for ek, pk in all_ev_pks.items()},
            {bnm: pr.transform(pk) for bnm, pk in blind_pks.items()},
        )
        dctx_list.append(run_cfg(f"d_ctx (u_ctx PCA) = {k_pca}", u_bundle=ub))
    report["sweeps"]["d_ctx_pca"] = dctx_list

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out_p = ROOT / "results/unified_mctf_p1/e3_e4_sensitivity_and_ablations_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE in {report['elapsed_sec']}s] Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()

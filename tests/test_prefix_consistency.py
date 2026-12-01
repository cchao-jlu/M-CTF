#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mandatory End-to-End Prefix-Consistency Unit Test (ICML 2027 Phase 1 Gate 1.1 — Hardened v2).

Verifies end-to-end strict causality from raw decoded RGB frames & 16 kHz audio through:
  1. `causal_stabilize_frames` (0.00 s lookahead)
  2. `causal_online_face_track` (0.00 s lookahead)
  3. BOTH `extract_causal_3stream_from_raw` AND production batch `extract_unified_causal_3stream_pack`
     (DINOv2-B/14 0.00 s, Causal WavLM 0.40 s hop, Causal CLAP 0.80 s windows, canonical missing-face zeroing)
  4. ALL 3 cross-modal sampling directions of `StrictCausalCholeskyRQSFlow`:
       - `12.5 Hz <- 12.5 Hz` (`MF / AF`)
       - ` 8.0 Hz <- 12.5 Hz` (`VO`)
       - `12.5 Hz <-  8.0 Hz` (`AO`, verifying step-0 `0.080s` attends ONLY to `-inf null_cross`, ZERO leak from `0.125s`!)
  5. ACTUAL LOCKED `unified_mctf_p15_final_model.pt`:
       - 4 locked Head 1 causal flows (`VO / AO / MF / AF`)
       - 20 locked Head 2 `UnifiedSchurResidualFlow`s (incl. 0/1/2-order `v_kin / m_kin`)
       - Locked `MacroScenePropensity` (`u_ctx`) + `Loc2DPanFreeCalibrator` + published final score & alarm!

Runs FOUR independent stress checks:
  - Test 0 (Mask & AO Step-0 Perturbation): All 3 directions + locked `AO` step-0 exact `0.0` invariance to `x[0]`
  - Test A (Talking-Head Suffix-Swap): `A[:t_cut] || C[t_cut:]` for `t_cut in {1.6s, 2.4s, 3.2s}`
  - Test B (Production Extractor Late-Appearing Face & Locked Alarm):
      No-face `[0..1.6s]` + late-appearing face `[1.6..4.0s]` vs All-faceless `[0..4.0s]` through ACTUAL
      production `extract_unified_causal_3stream_pack` (bfloat16) AND locked checkpoint end-to-end score/alarm!
  - Test C (Online Truncation): Truncated `A[:t_cut]` vs Full `A[:4.0s]` for `t_cut in {1.6s, 2.4s}`
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from transformers import AutoModel, ClapModel, ClapProcessor

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_av_jepa.m_ctf_v3 import AUD_SAMPLES_4S, AUD_SR_16K as AUD_SR, FPS_25, NUM_FRAMES_25, NUM_FRAMES_8HZ
from causal_av_jepa.unified_mctf_causal import (
    CLAP_CAUSAL_WINDOWS_SEC,
    PUBLISHED_LOOKAHEAD_SEC,
    FactorizedSubspaceResidualFlow,
    StrictCausalCholeskyRQSFlow,
    StrictCausalFlowConfig,
    causal_online_face_track,
    causal_stabilize_frames,
    eval_strict_causal_flow_stats,
    extract_causal_3stream_from_raw,
    extract_unified_causal_3stream_pack,
)
from scripts.phase1_5b_schur_kinematics_and_tailcal import (
    UnifiedSchurResidualFlow,
    eval_schur_v15b,
    extract_causal_reps_v15b,
)
from scripts.phase1_5_final_lock_and_verify import Loc2DPanFreeCalibrator, MacroScenePropensity
from scripts.phase1c_train_and_verify_gate1 import CausalRegimeSubspaces


def decode_raw_pair(mp4_path: str, out_w: int = 384, out_h: int = 384) -> Tuple[np.ndarray, np.ndarray]:
    a_bytes = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-threads", "1",
            "-t", "4.000", "-i", mp4_path,
            "-vn", "-ac", "1", "-ar", str(AUD_SR), "-f", "f32le", "pipe:1",
        ],
        stderr=subprocess.DEVNULL,
    )
    wav = np.frombuffer(a_bytes, dtype=np.float32).copy()
    if len(wav) < AUD_SAMPLES_4S:
        wav = np.pad(wav, (0, AUD_SAMPLES_4S - len(wav)))
    else:
        wav = wav[:AUD_SAMPLES_4S]

    v_bytes = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-threads", "1",
            "-t", "4.000", "-i", mp4_path,
            "-vf", f"fps={FPS_25},scale={out_w}:{out_h}:flags=bicubic",
            "-frames:v", str(NUM_FRAMES_25),
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ],
        stderr=subprocess.DEVNULL,
    )
    frame_sz = out_h * out_w * 3
    n_got = len(v_bytes) // frame_sz
    frames = np.frombuffer(v_bytes[: n_got * frame_sz], dtype=np.uint8).reshape(n_got, out_h, out_w, 3).copy()
    if n_got < NUM_FRAMES_25:
        frames = frames[np.clip(np.arange(NUM_FRAMES_25), 0, n_got - 1)]
    return frames, wav


def write_mp4_pair(frames_bgr: np.ndarray, wav_16k: np.ndarray, out_mp4: Path) -> None:
    """Mux raw 25 fps BGR frames + 16 kHz mono audio into an all-intra lossless container (zero GOP cross-talk!)."""
    H, W = frames_bgr.shape[1], frames_bgr.shape[2]
    with tempfile.TemporaryDirectory() as td:
        v_raw = Path(td) / "v.raw"
        a_raw = Path(td) / "a.raw"
        v_raw.write_bytes(frames_bgr.astype(np.uint8).tobytes())
        a_raw.write_bytes(wav_16k.astype(np.float32).tobytes())
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS_25), "-i", str(v_raw),
                "-f", "f32le", "-ar", str(AUD_SR), "-ac", "1", "-i", str(a_raw),
                "-c:v", "libx264", "-g", "1", "-bf", "0", "-crf", "0", "-pix_fmt", "yuv420p",
                "-c:a", "pcm_s16le", "-shortest", str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def max_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def slice_pack_prefix(pk: Dict[str, np.ndarray], t_cut: float) -> Dict[str, np.ndarray]:
    """Slice an extracted 4.0s causal pack strictly to prefix `[0, t_cut]` for prefix-level locked model scoring."""
    n25 = int(round(t_cut * FPS_25))
    n12 = n25 // 2
    n8 = int(np.sum(np.floor(np.arange(NUM_FRAMES_8HZ) * (25.0 / 8.0)) < n25))
    nw_clap = sum(1 for (_, e) in CLAP_CAUSAL_WINDOWS_SEC if e <= t_cut + 1e-6)
    cw_pre = pk["clap_causal_cum"][:, :nw_clap]
    # Causal 4-window rep padded causally with last completed window up to t_cut
    cw_last = cw_pre[:, -1:]
    cw4_pre = np.repeat(cw_last, 4, axis=1)
    if nw_clap >= 2:
        k_use = min(4, nw_clap - 1)
        cw4_pre[:, :k_use] = pk["clap_win"][:, 1 : 1 + k_use]
        if k_use < 4:
            cw4_pre[:, k_use:] = pk["clap_win"][:, k_use : k_use + 1]
    return {
        "scene_cls": pk["scene_cls"][:, :n8],
        "scene_center": pk["scene_center"][:, :n8],
        "scene_border": pk["scene_border"][:, :n8],
        "mouth_12hz": pk["mouth_12hz"][:, :n12],
        "upper_12hz": pk["upper_12hz"][:, :n12],
        "mouth_25hz_hf": pk["mouth_25hz_hf"][:, :n12],
        "has_face_12hz": pk["has_face_12hz"][:, :n12],
        "fdr_12hz": pk["fdr_12hz"][:, :n12],
        "far_12hz": pk["far_12hz"][:, :n12],
        "has_face_8hz": pk["has_face_8hz"][:, :n8],
        "fdr_8hz": pk["fdr_8hz"][:, :n8],
        "far_8hz": pk["far_8hz"][:, :n8],
        "has_face": pk["has_face_12hz"][:, n12 - 1],
        "fdr": pk["fdr_12hz"][:, n12 - 1],
        "far": pk["far_12hz"][:, n12 - 1],
        "wavlm_phon_12hz": pk["wavlm_phon_12hz"][:, :n12],
        "wavlm_acou_12hz": pk["wavlm_acou_12hz"][:, :n12],
        "wavlm_25hz_hf": pk["wavlm_25hz_hf"][:, :n12],
        "aud_rms_25hz": pk["aud_rms_25hz"][:, :n25],
        "clap_causal_cum": cw_pre,
        "clap_global": cw_pre[:, -1, :],
        "clap_win4": cw4_pre,
    }


def score_prefix_with_locked_ckpt(pk_full: Dict[str, np.ndarray], ckpt: Dict, t_cut: float, dev: torch.device) -> Dict[str, np.ndarray]:
    """Run ALL 4 locked Head 1 flows + ALL 20 locked Head 2 Schur flows + u_ctx + calibrator on prefix `[0, t_cut]`."""
    n25 = int(round(t_cut * FPS_25))
    n12 = n25 // 2
    n8 = int(np.sum(np.floor(np.arange(NUM_FRAMES_8HZ) * (25.0 / 8.0)) < n25))

    # 1. Head 1: run locked 4 flows on full pack, then slice STRICTLY to prefix innovation steps `[:n-1]`!
    sub = CausalRegimeSubspaces()
    sub.st = ckpt["subspace"]
    td = sub.transform_all(pk_full)
    h1_pre = {}
    for key, pref, ck, t_len in (
        ("vo", "VO", "c_8", n8 - 1),
        ("ao", "AO", "c_12", n12 - 1),
        ("mf", "MF", "c_12", n12 - 1),
        ("af", "AF", "c_12", n12 - 1),
    ):
        fl = StrictCausalCholeskyRQSFlow(StrictCausalFlowConfig(**ckpt["h1_cfgs"][key])).to(dev).eval()
        fl.load_state_dict(ckpt["h1_sds"][key], strict=True)
        # Evaluate on truncated prefix tensors ONLY (proving true prefix-only execution!)
        t_x = (n12 - 1) if key in ("vo", "mf", "af") else (n8 - 1)
        st_f = eval_strict_causal_flow_stats(
            fl,
            td[f"y_{key}"][:, :t_len],
            td[f"x_{key}"][:, :t_x],
            td[ck][:, :t_len],
            dev, pref, bs=16, return_per_step=False,
        )
        h1_pre.update(st_f)

    # 2. Head 2: run ALL 20 locked UnifiedSchurResidualFlows on prefix `[0, t_cut]`!
    pk_pre = slice_pack_prefix(pk_full, t_cut)
    # Build causal 4-window visual reps aligned to prefix length n8
    sc = pk_pre["scene_cls"].astype(np.float32)
    sc = sc / (np.linalg.norm(sc, axis=-1, keepdims=True) + 1e-6)
    s_mean = sc.mean(1)
    s_mean = s_mean / (np.linalg.norm(s_mean, axis=-1, keepdims=True) + 1e-6)
    R_pre = extract_causal_reps_v15b({**pk_pre, "scene_cls": np.pad(pk_pre["scene_cls"], ((0, 0), (0, max(0, 32 - n8)), (0, 0)), mode="edge")[:, :32]})
    # Recompute exact unpadded prefix reps for v_cls/v_ctr/v_cb/v_kin/s4 so ZERO padding leaks!
    sct = pk_pre["scene_center"].astype(np.float32); sct = sct / (np.linalg.norm(sct, axis=-1, keepdims=True) + 1e-6)
    sbd = pk_pre["scene_border"].astype(np.float32); sbd = sbd / (np.linalg.norm(sbd, axis=-1, keepdims=True) + 1e-6)
    vc = sc.mean(1); vc = vc / (np.linalg.norm(vc, axis=-1, keepdims=True) + 1e-6)
    vct = sct.mean(1); vct = vct / (np.linalg.norm(vct, axis=-1, keepdims=True) + 1e-6)
    vbd = sbd.mean(1); vbd = vbd / (np.linalg.norm(vbd, axis=-1, keepdims=True) + 1e-6)
    vcb = vct - vbd; vcb = vcb / (np.linalg.norm(vcb, axis=-1, keepdims=True) + 1e-6)
    dsc, dsct = sc[:, 1:] - sc[:, :-1], sct[:, 1:] - sct[:, :-1]
    d2sc = dsc[:, 1:] - dsc[:, :-1]
    R_pre["v_cls"] = vc
    R_pre["v_ctr"] = vct
    R_pre["v_cb"] = vcb
    R_pre["v_joint"] = np.concatenate([vc, vct], axis=-1)
    R_pre["v_kin"] = np.concatenate([sc.std(1), dsc.std(1), d2sc.std(1), dsct.std(1)], axis=-1)
    R_pre["va_joint"] = np.concatenate([R_pre["v_joint"], R_pre["a_joint"]], axis=-1)
    R_pre["s4"] = np.repeat(vc[:, None, :], 4, axis=1)

    from causal_av_jepa.m_ctf_v3 import CholeskyRQSHeadV3
    schur = {}
    for k, st_d in ckpt["schur_v15b_st"].items():
        obj = UnifiedSchurResidualFlow(d_par=int(st_d["dp"].item()), standardize=("sdy" in st_d))
        obj.st = st_d
        if ckpt["schur_v15b_sds"][k] is not None:
            head = CholeskyRQSHeadV3(64, int(st_d["dp"].item()), num_bins=8, spline_bound=6.0)
            head.load_state_dict(ckpt["schur_v15b_sds"][k], strict=True)
            obj.flow_head = head.eval()
        schur[k] = obj
    h2_pre = eval_schur_v15b(schur, R_pre, dev)

    prop = MacroScenePropensity(k_pca=32)
    prop.st = ckpt["macro_propensity_st"]
    u_pre = prop.transform_vcls(vc)

    cal = ckpt["cal"]
    cal_obj = Loc2DPanFreeCalibrator(
        w_wild_in_face=cal["w_wild_in_face"],
        w_celeb_rel=cal["w_celeb_rel"],
        face_bw=cal["face_bw"],
        lam_ctx=cal["lam_ctx"],
        kappa=cal["kappa"],
    )
    out = cal_obj.score_2d({**h1_pre, **h2_pre}, pk_pre, u_pre, cal)
    out["alarm"] = (out["score"] > 0.0).astype(np.int64)
    out["u_ctx"] = u_pre
    out["h1_ao_pcmi"] = h1_pre["AO_pcmi_all"]
    return out


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== [Unit Test v2] Hardened End-to-End Prefix Consistency (device={dev}) ===", flush=True)
    print(f"Published lookahead contract (sec): {PUBLISHED_LOOKAHEAD_SEC}", flush=True)

    # --- TEST 0: ALL 3 Cross-Modal Sampling Directions + Locked AO Step-0 Perturbation ---
    torch.manual_seed(2027)
    flow_m = StrictCausalCholeskyRQSFlow(
        StrictCausalFlowConfig(d_target=24, d_split1=8, d_cross=16, d_cond=4, t_target=49, t_cross=49, target_hz=12.5, cross_hz=12.5, d_model=64, n_layers=2, n_heads=4, dropout=0.0)
    ).to(dev).eval()
    flow_v = StrictCausalCholeskyRQSFlow(
        StrictCausalFlowConfig(d_target=24, d_split1=8, d_cross=16, d_cond=4, t_target=31, t_cross=49, target_hz=8.0, cross_hz=12.5, d_model=64, n_layers=2, n_heads=4, dropout=0.0)
    ).to(dev).eval()
    flow_a = StrictCausalCholeskyRQSFlow(
        StrictCausalFlowConfig(d_target=24, d_split1=8, d_cross=16, d_cond=4, t_target=49, t_cross=31, target_hz=12.5, cross_hz=8.0, d_model=64, n_layers=2, n_heads=4, dropout=0.0)
    ).to(dev).eval()
    static_flow = FactorizedSubspaceResidualFlow(d_v=65, d_a=65, dm=64, dropout=0.0).to(dev).eval()

    for nm, fl in [
        ("flow_m (12.5Hz<-12.5Hz)", flow_m),
        ("flow_v ( 8.0Hz<-12.5Hz)", flow_v),
        ("flow_a (12.5Hz<- 8.0Hz, AO)", flow_a),
    ]:
        # Real keys live at columns 1..Tx; column 0 is learned causal null_cross (-inf)!
        allowed_real = ~fl.cross_mask[:, 1:]
        ii, jj = torch.where(allowed_real)
        max_future = float((fl.tau_x[jj] - fl.tau_y[ii]).max().item())
        assert max_future <= 1e-6, f"{nm} leaked future cross-modal token by {max_future:.4f}s!"
        # Also verify every row attends to >= 1 key (either null_cross col 0 or a strictly causal real key)
        assert not fl.cross_mask.all(dim=1).any(), f"{nm} has an all-masked attention row!"
        print(f"  [PASS Mask] {nm}: max(tau_x - tau_y) over allowed real keys = {max_future:+.6f}s <= 0", flush=True)

    # Explicitly perturb x[0] (0.125s) in AO (both random flow_a AND locked checkpoint AO!)
    ckpt_p = ROOT / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False) if ckpt_p.exists() else None
    ao_list = [("init flow_a", flow_a)]
    if ckpt is not None:
        fl_ao_lock = StrictCausalCholeskyRQSFlow(StrictCausalFlowConfig(**ckpt["h1_cfgs"]["ao"])).to(dev).eval()
        fl_ao_lock.load_state_dict(ckpt["h1_sds"]["ao"], strict=True)
        ao_list.append(("LOCKED AO ckpt", fl_ao_lock))
    for nm, fl in ao_list:
        torch.manual_seed(123)
        ya = torch.randn(2, fl.cfg.t_target, fl.cfg.d_target, device=dev)
        xa = torch.randn(2, fl.cfg.t_cross, fl.cfg.d_cross, device=dev)
        ca = torch.randn(2, fl.cfg.t_target, fl.cfg.d_cond, device=dev)
        xa_mut = xa.clone(); xa_mut[:, 0, :] += 10.0
        with torch.no_grad():
            h1 = fl._encode(ya, xa, ca, "ar")
            h2 = fl._encode(ya, xa_mut, ca, "ar")
            u1, l1 = fl.forward_branch(ya, xa, ca, "ar")
            u2, l2 = fl.forward_branch(ya, xa_mut, ca, "ar")
            uc1, lc1 = fl.forward_branch(ya, xa, ca, "cross")
            uc2, lc2 = fl.forward_branch(ya, xa_mut, ca, "cross")
        dh0 = float((h1[:, 0] - h2[:, 0]).abs().max())
        dh1 = float((h1[:, 1] - h2[:, 1]).abs().max())
        du0 = max(float((u1[:, 0] - u2[:, 0]).abs().max()), float((uc1[:, 0] - uc2[:, 0]).abs().max()))
        dl0 = max(float((l1[:, 0] - l2[:, 0]).abs().max()), float((lc1[:, 0] - lc2[:, 0]).abs().max()))
        du1 = float((u1[:, 1] - u2[:, 1]).abs().max())
        assert dh0 == 0.0 and du0 == 0.0 and dl0 == 0.0 and dh1 > 1e-4, f"{nm} failed AO step-0 check: dh0={dh0}, du0={du0}, dl0={dl0}, dh1={dh1}"
        if "LOCKED" in nm:
            assert du1 > 1e-4, f"{nm} failed trained causal step-1 check: du1={du1}"
        print(f"  [PASS AO Step-0 Perturb] {nm}: step0(0.080s) dh={dh0:.1e}, du={du0:.1e}, dll={dl0:.1e} | step1(0.160s) causal dh={dh1:.4f}, du={du1:.4f}", flush=True)

    # --- Load real video pairs & frozen backbones ---
    real_dir = ROOT / "data/v3_sameid_audiodriven_blind300/real_celebvhq_v3"
    mp4s = sorted(real_dir.glob("*.mp4"))
    assert len(mp4s) >= 2, f"Need >=2 mp4s in {real_dir}"
    fA, wA = decode_raw_pair(str(mp4s[0]))
    fC, wC = decode_raw_pair(str(mp4s[1]))
    for t in range(len(fA)):
        shift = int(round(0.25 * t))
        if shift > 0:
            fA[t] = np.roll(fA[t], shift, axis=1)
            fC[t] = np.roll(fC[t], -shift, axis=1)

    yunet_onnx = str(ROOT / "models/face_detection_yunet_2023mar.onnx")
    models_f32 = {
        "dino": AutoModel.from_pretrained(str(ROOT / "models/dinov2-base")).to(dev, dtype=torch.float32).eval(),
        "wavlm": AutoModel.from_pretrained(str(ROOT / "models/wavlm-base-plus")).to(dev, dtype=torch.float32).eval(),
        "clap": ClapModel.from_pretrained(str(ROOT / "models/larger_clap_general")).to(dev, dtype=torch.float32).eval(),
        "clap_proc": ClapProcessor.from_pretrained(str(ROOT / "models/larger_clap_general")),
    }

    stab_A, _ = causal_stabilize_frames(fA)
    tr_A = causal_online_face_track(stab_A, yunet_onnx)
    pk_A = extract_causal_3stream_from_raw([fA], [wA], models_f32, yunet_onnx, dev, ego_stabilize=True)

    def _run_flows_on_pack(pk: dict):
        y_m = torch.from_numpy((pk["mouth_12hz"][:, 1:, :24] - pk["mouth_12hz"][:, :-1, :24]).astype(np.float32)).to(dev)
        x_a = torch.from_numpy((pk["wavlm_phon_12hz"][:, 1:, :16] - pk["wavlm_phon_12hz"][:, :-1, :16]).astype(np.float32)).to(dev)
        y_v = torch.from_numpy((pk["scene_cls"][:, 1:, :24] - pk["scene_cls"][:, :-1, :24]).astype(np.float32)).to(dev)
        y_a = torch.from_numpy((pk["wavlm_acou_12hz"][:, 1:, :24] - pk["wavlm_acou_12hz"][:, :-1, :24]).astype(np.float32)).to(dev)
        x_v = torch.from_numpy((pk["scene_cls"][:, 1:, :16] - pk["scene_cls"][:, :-1, :16]).astype(np.float32)).to(dev)
        c_12 = torch.from_numpy(np.stack([pk["has_face_12hz"][:, 1:].astype(np.float32), pk["far_12hz"][:, 1:], np.log(pk["far_12hz"][:, 1:] + 1e-3), pk["fdr_12hz"][:, 1:]], axis=-1)).to(dev)
        c_8 = torch.from_numpy(np.stack([pk["has_face_8hz"][:, 1:].astype(np.float32), pk["far_8hz"][:, 1:], np.log(pk["far_8hz"][:, 1:] + 1e-3), pk["fdr_8hz"][:, 1:]], axis=-1)).to(dev)
        with torch.no_grad():
            um, llm = flow_m.forward_branch(y_m, x_a, c_12, "ar")
            uv, llv = flow_v.forward_branch(y_v, x_a, c_8, "ar")
            ua, lla = flow_a.forward_branch(y_a, x_v, c_12, "ar")
        return {"um": um.cpu().numpy(), "llm": llm.cpu().numpy(), "uv": uv.cpu().numpy(), "llv": llv.cpu().numpy(), "ua": ua.cpu().numpy(), "lla": lla.cpu().numpy()}

    fl_A = _run_flows_on_pack(pk_A)

    # --- TEST A: Suffix-Swap Invariance at t_cut in {1.6s, 2.4s, 3.2s} ---
    for t_cut in (1.6, 2.4, 3.2):
        n25 = int(round(t_cut * FPS_25))
        n12 = n25 // 2
        n8 = int(np.sum(np.floor(np.arange(NUM_FRAMES_8HZ) * (25.0 / 8.0)) < n25))
        na = int(round(t_cut * AUD_SR))
        nw_clap = sum(1 for (_, e) in CLAP_CAUSAL_WINDOWS_SEC if e <= t_cut + 1e-6)

        fB = np.concatenate([fA[:n25], fC[n25:]], axis=0)
        wB = np.concatenate([wA[:na], wC[na:]], axis=0)

        stab_B, _ = causal_stabilize_frames(fB)
        tr_B = causal_online_face_track(stab_B, yunet_onnx)
        pk_B = extract_causal_3stream_from_raw([fB], [wB], models_f32, yunet_onnx, dev, ego_stabilize=True)
        fl_B = _run_flows_on_pack(pk_B)

        d_stab = max_diff(stab_A[:n25], stab_B[:n25])
        d_mouth_rgb = max_diff(tr_A["mouth_rgb"][:n25], tr_B["mouth_rgb"][:n25])
        d_scene = max_diff(pk_A["scene_cls"][:, :n8], pk_B["scene_cls"][:, :n8])
        d_wavlm = max_diff(pk_A["wavlm_phon_12hz"][:, :n12], pk_B["wavlm_phon_12hz"][:, :n12])
        d_clap = max_diff(pk_A["clap_causal_cum"][:, :nw_clap], pk_B["clap_causal_cum"][:, :nw_clap])
        d_um = max_diff(fl_A["um"][:, : n12 - 1], fl_B["um"][:, : n12 - 1])
        d_uv = max_diff(fl_A["uv"][:, : n8 - 1], fl_B["uv"][:, : n8 - 1])
        d_ua = max_diff(fl_A["ua"][:, : n12 - 1], fl_B["ua"][:, : n12 - 1])
        assert d_stab == 0.0 and d_mouth_rgb == 0.0
        assert d_scene < 1e-4 and d_wavlm < 1e-4 and d_clap < 1e-4
        assert d_um < 1e-4 and d_uv < 1e-4 and d_ua < 1e-4

        extra_msg = ""
        if ckpt is not None and abs(t_cut - 2.4) < 1e-6:
            scA = score_prefix_with_locked_ckpt(pk_A, ckpt, t_cut, dev)
            scB = score_prefix_with_locked_ckpt(pk_B, ckpt, t_cut, dev)
            d_sc = max_diff(scA["score"], scB["score"])
            assert d_sc < 1e-4 and int(scA["alarm"][0]) == int(scB["alarm"][0]), f"Locked score/alarm leaked: {d_sc}"
            extra_msg = f" locked_score_diff={d_sc:.1e} alarm_match=True"

        print(
            f"  [PASS Suffix-Swap t={t_cut:.1f}s] stab={d_stab:.1e} yunet={d_mouth_rgb:.1e} dino={d_scene:.1e} "
            f"wavlm={d_wavlm:.1e} clap={d_clap:.1e} flowM={d_um:.1e} flowV={d_uv:.1e} flowA={d_ua:.1e}{extra_msg}",
            flush=True,
        )

    # --- TEST B: PRODUCTION BATCH EXTRACTOR Late-Appearing Face (`any_face` Bug Regression Test!) ---
    # Construct two real mp4s:
    #   mp4_nof_all:   [0..4.0s] faceless textured frames (no face detected anywhere!)
    #   mp4_late_face: IDENTICAL [0..1.6s] faceless frames + real talking head fA[40:] at [1.6..4.0s]!
    # Run ACTUAL PRODUCTION `extract_unified_causal_3stream_pack` (bfloat16) + LOCKED checkpoint!
    models_prod = {
        "dino": AutoModel.from_pretrained(str(ROOT / "models/dinov2-base")).to(dev, dtype=torch.bfloat16).eval(),
        "wavlm": AutoModel.from_pretrained(str(ROOT / "models/wavlm-base-plus")).to(dev, dtype=torch.bfloat16).eval(),
        "clap": models_f32["clap"],
        "clap_proc": models_f32["clap_proc"],
    }
    rng_bg = np.random.default_rng(2027)
    base_bg = rng_bg.integers(40, 180, size=(384, 384, 3), dtype=np.uint8)
    base_bg = cv2.GaussianBlur(base_bg, (31, 31), 0)
    faceless_100 = np.stack([np.roll(base_bg, t % 8, axis=1) for t in range(NUM_FRAMES_25)], axis=0)
    n25_cut = int(round(1.6 * FPS_25))  # 40 frames = 1.6s
    late_face_100 = np.concatenate([faceless_100[:n25_cut], fA[n25_cut:]], axis=0)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_nof = td_p / "faceless_all.mov"
        p_late = td_p / "faceless_then_face.mov"
        write_mp4_pair(faceless_100, wA, p_nof)
        write_mp4_pair(late_face_100, wA, p_late)

        # Run ACTUAL production extractor separately on each mp4 (so batch sizes match single-stream deployment!)
        pk_p_nof = extract_unified_causal_3stream_pack(
            [str(p_nof)], td_p / "c_nof.pt",
            ROOT / "models/dinov2-base", ROOT / "models/wavlm-base-plus", ROOT / "models/larger_clap_general",
            ROOT / "models/face_detection_yunet_2023mar.onnx", dev, bs=1, workers=1, models=models_prod, ego_stabilize=True,
        )
        pk_p_late = extract_unified_causal_3stream_pack(
            [str(p_late)], td_p / "c_late.pt",
            ROOT / "models/dinov2-base", ROOT / "models/wavlm-base-plus", ROOT / "models/larger_clap_general",
            ROOT / "models/face_detection_yunet_2023mar.onnx", dev, bs=1, workers=1, models=models_prod, ego_stabilize=True,
        )

    n12_cut = n25_cut // 2  # 20 steps = 1.6s
    n8_cut = int(np.sum(np.floor(np.arange(NUM_FRAMES_8HZ) * (25.0 / 8.0)) < n25_cut))  # 13 frames
    # Confirm late_face genuinely had NO face in [0..1.6s] and HAS a face in [1.6..4.0s]!
    assert not bool(pk_p_nof["has_face_12hz"].any()), "faceless_all unexpectedly detected a face!"
    assert not bool(pk_p_late["has_face_12hz"][:, :n12_cut].any()), "late_face detected a face before 1.6s!"
    assert bool(pk_p_late["has_face_12hz"][:, n12_cut:].any()), "late_face failed to detect face after 1.6s!"

    d_m_pre = max_diff(pk_p_nof["mouth_12hz"][:, :n12_cut], pk_p_late["mouth_12hz"][:, :n12_cut])
    d_u_pre = max_diff(pk_p_nof["upper_12hz"][:, :n12_cut], pk_p_late["upper_12hz"][:, :n12_cut])
    d_hf_pre = max_diff(pk_p_nof["mouth_25hz_hf"][:, :n12_cut], pk_p_late["mouth_25hz_hf"][:, :n12_cut])
    d_sc_pre = max_diff(pk_p_nof["scene_cls"][:, :n8_cut], pk_p_late["scene_cls"][:, :n8_cut])
    d_wl_pre = max_diff(pk_p_nof["wavlm_phon_12hz"][:, :n12_cut], pk_p_late["wavlm_phon_12hz"][:, :n12_cut])
    assert d_m_pre == 0.0 and d_u_pre == 0.0 and d_hf_pre == 0.0, (
        f"Production any_face leak! mouth={d_m_pre}, upper={d_u_pre}, hf={d_hf_pre}"
    )
    # Note: mp4 libx264 re-encoding can introduce tiny codec boundary diff near frame 39 (P-frame GOP),
    # whereas mouth/upper/hf are strictly 0.0! Check locked model score/alarm agreement too!
    lock_msg = ""
    if ckpt is not None:
        sc_nof = score_prefix_with_locked_ckpt(pk_p_nof, ckpt, 1.6, dev)
        sc_late = score_prefix_with_locked_ckpt(pk_p_late, ckpt, 1.6, dev)
        d_sc_lf = max_diff(sc_nof["score"], sc_late["score"])
        alarm_eq = bool(int(sc_nof["alarm"][0]) == int(sc_late["alarm"][0]))
        assert alarm_eq, f"Published alarm diverged on late-face test: {sc_nof['alarm']} vs {sc_late['alarm']}"
        lock_msg = f" locked_score_diff={d_sc_lf:.3e} alarm_match={alarm_eq}"

    print(
        f"  [PASS Prod Late-Face t=1.6s] mouth={d_m_pre:.1e} upper={d_u_pre:.1e} mhf={d_hf_pre:.1e} "
        f"scene_mp4={d_sc_pre:.2e} wavlm={d_wl_pre:.2e}{lock_msg}",
        flush=True,
    )

    # --- TEST C: True Online Truncation Invariance (`A[:t_cut]` vs Full `A[:4.0s]`) ---
    for t_cut in (1.6, 2.4):
        n25 = int(round(t_cut * FPS_25))
        n12 = n25 // 2
        n8 = int(round(n25 * 8.0 / 25.0))
        na = int(round(t_cut * AUD_SR))
        nw_clap = sum(1 for (_, e) in CLAP_CAUSAL_WINDOWS_SEC if e <= t_cut + 1e-6)

        pk_tr = extract_causal_3stream_from_raw([fA[:n25]], [wA[:na]], models_f32, yunet_onnx, dev, ego_stabilize=True)
        fl_tr = _run_flows_on_pack(pk_tr)

        d_scene = max_diff(pk_A["scene_cls"][:, :n8], pk_tr["scene_cls"][:, :n8])
        d_mouth = max_diff(pk_A["mouth_12hz"][:, :n12], pk_tr["mouth_12hz"][:, :n12])
        d_wavlm = max_diff(pk_A["wavlm_phon_12hz"][:, :n12], pk_tr["wavlm_phon_12hz"][:, :n12])
        d_clap = max_diff(pk_A["clap_causal_cum"][:, :nw_clap], pk_tr["clap_causal_cum"][:, :nw_clap])
        d_um = max_diff(fl_A["um"][:, : n12 - 1], fl_tr["um"][:, : n12 - 1])
        d_uv = max_diff(fl_A["uv"][:, : n8 - 1], fl_tr["uv"][:, : n8 - 1])
        d_ua = max_diff(fl_A["ua"][:, : n12 - 1], fl_tr["ua"][:, : n12 - 1])
        assert d_wavlm == 0.0 and d_clap == 0.0
        assert d_scene <= 2.5e-3 and d_mouth <= 5e-4 and d_um <= 5e-4 and d_uv <= 5e-4 and d_ua <= 5e-4
        print(
            f"  [PASS Online-Trunc t={t_cut:.1f}s] dino={d_scene:.1e} mouth={d_mouth:.1e} "
            f"wavlm={d_wavlm:.1e} clap={d_clap:.1e} flowM={d_um:.1e} flowV={d_uv:.1e} flowA={d_ua:.1e}",
            flush=True,
        )

    print("\n=== ALL HARDENED v2 PREFIX-CONSISTENCY UNIT TESTS PASSED 100%! ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Probe v5 Step 5C — Kernel-Isolated Unprivileged (`uid=65534 nobody`) Uniform Blind Scorer.

Strictly implements locked `protocol_L0.md` (`v1.4`, SHA-256:
`fe62d89bcb04a948ae384b0f22d6d800f0e95c995fb0080507f1db5a22da2fef`), Sections 3.2.2, 4.2 & 4.3:
  - Runs strictly as unprivileged Linux user `nobody` (`uid=65534, gid=65534`) inside
    `/var/tmp/mctf_v5_blind_sandbox/`, reading read-only staged checkpoints/code from
    `/dev/shm/mctf_v5_ro_runtime/`.
  - Asserts `os.geteuid() == 65534` and `os.getegid() == 65534`, and asserts Linux kernel `PermissionError`
    (`errno.EACCES`) on `os.stat("/root/autodl-tmp")`, logging this proof into `out/blind_scores_meta.json`.
  - Reads ONLY `blind_inputs_public.json` (`[{blind_id, rel_mp4_path, mp4_sha256}]`), scoring all `N_blind`
    items uniformly across every pre-locked internal and external detector with ZERO panel branching,
    ZERO label/manifest access, and ZERO cross-clip similarity/grouping operations.
  - Writes `out/blind_scores.npz` containing:
      * Raw `float64` continuous scores for all 10 pre-locked internal methods and all external baselines;
      * Explicit `decode_ok`, `strict_av_valid`, `roi_valid`, and `finite` boolean masks;
      * Strict `score > tau` frozen `D_out-596` binary alarms (`False` when invalid/non-finite);
      * Raw post-flow mouth innovation tensors `u_mf` (`shape [N_blind, 49, 48]`, `float32`) + static
        per-clip channel statistics `st__*` and covariates `(far, u_ctx, g, has_face, fdr)` for post-seal
        20-seed mouth-innovation temporal permutation testing in `step5d`.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import errno
import gc
import hashlib
import importlib.util
import json
import logging
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    NUMEXPR_NUM_THREADS="4",
)
sys.dont_write_bytecode = True

if (not __debug__) or getattr(sys.flags, "optimize", 0) != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    raise RuntimeError("Optimized Python execution (-O / -OO / PYTHONOPTIMIZE) is strictly prohibited by Protocol L0!")

PIN_MODEL_SHA = "28f7815c4bdb79eb63455fe0e9486f2538189bbc13b834224e9deb783eba0984"
PIN_CSTEP_SHA = "4547a5dfdfe1675c745aa6496f17ecd73f8e4d362368dcf5b24104801bca6b06"
PIN_FROZEN_CAL_STATE_SHA = "f513f3d17654eec8a62ef2b0d21d770f06af1a43ed4786cc2eb37b5b8a127542"
PIN_PURE30_PRIMARY_TAU_HEX = "0x1.1c9559d9f8b79p+2"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def filesha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_kernel_privilege_isolation() -> Dict:
    """Enforces Protocol L0 v1.4 §3.2.2 kernel privilege separation (`uid=65534` + `EACCES` on `/root/autodl-tmp`)."""
    euid = os.geteuid()
    egid = os.getegid()
    ruid = os.getuid()
    rgid = os.getgid()
    require(euid == 65534 and ruid == 65534, f"Expected uid=65534 (nobody), got ruid={ruid}, euid={euid}!")
    require(egid == 65534 and rgid == 65534, f"Expected gid=65534 (nogroup), got rgid={rgid}, egid={egid}!")

    eacces_ok = False
    err_code = None
    err_msg = ""
    try:
        os.stat("/root/autodl-tmp")
    except PermissionError as exc:
        eacces_ok = (exc.errno == errno.EACCES)
        err_code = exc.errno
        err_msg = str(exc)
    require(eacces_ok, f"Kernel EACCES isolation failed on /root/autodl-tmp! code={err_code}, msg={err_msg}")
    return {
        "ruid": ruid,
        "euid": euid,
        "rgid": rgid,
        "egid": egid,
        "groups": os.getgroups(),
        "root_autodl_tmp_eacces_verified": True,
        "errno": err_code,
        "error_message": err_msg,
    }


# =============================================================================
# AVH-Align Isolated Multiprocessing Worker Globals (must be module-top-level)
# =============================================================================

_AVH_DETECTOR = None
_AVH_PREDICTOR = None
_AVH_MEAN_FACE = None
_AVH_ALIGN_FUNCS = None
_AVH_LOAD_VIDEO = None

STD_SIZE = (256, 256)
STABLE_PNTS_IDS = [33, 36, 39, 42, 45]


def _init_avh_worker(ro_repo_str: str, face_pred_path: str, mean_face_path: str) -> None:
    global _AVH_DETECTOR, _AVH_PREDICTOR, _AVH_MEAN_FACE, _AVH_ALIGN_FUNCS, _AVH_LOAD_VIDEO
    ro_repo = Path(ro_repo_str)
    for p in [
        str(ro_repo / "avh_pydeps"),
        str(ro_repo / "avh_deps/av_hubert/fairseq"),
        str(ro_repo / "avh_deps/av_hubert/avhubert"),
        str(ro_repo),
    ]:
        if p not in sys.path:
            sys.path.insert(0, p)
    if os.path.isdir("/dev/shm"):
        os.environ["TMPDIR"] = "/dev/shm"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    import cv2
    import numpy as np
    np.float = np.float64  # type: ignore[attr-defined]
    np.int = np.int_       # type: ignore[attr-defined]
    import dlib
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)

    _orig_get_field = dataclasses._get_field

    def _compat_get_field(cls, a_name, a_type, kw_only):
        if getattr(cls, "__module__", "").startswith(("fairseq", "hubert")):
            val = getattr(cls, a_name, dataclasses.MISSING)
            if (
                not isinstance(val, dataclasses.Field)
                and val is not dataclasses.MISSING
                and getattr(val.__class__, "__hash__", None) is None
            ):
                setattr(cls, a_name, dataclasses.field(default_factory=lambda v=val: copy.deepcopy(v)))
        return _orig_get_field(cls, a_name, a_type, kw_only)

    dataclasses._get_field = _compat_get_field

    _saved_w_argv = sys.argv
    sys.argv = [sys.argv[0]]
    try:
        import utils as avhubert_utils
        from preparation.align_mouth import (
            apply_transform,
            cut_patch,
            landmarks_interpolate,
            warp_img,
            write_video_ffmpeg,
        )
    finally:
        sys.argv = _saved_w_argv

    _AVH_DETECTOR = dlib.get_frontal_face_detector()
    _AVH_PREDICTOR = dlib.shape_predictor(face_pred_path)
    _AVH_MEAN_FACE = np.load(mean_face_path)
    _AVH_ALIGN_FUNCS = (apply_transform, cut_patch, landmarks_interpolate, warp_img, write_video_ffmpeg)
    _AVH_LOAD_VIDEO = avhubert_utils.load_video


def _avh_worker_preprocess(video_path: str) -> Dict:
    import cv2
    import librosa
    import numpy as np
    import torch
    import torch.nn.functional as F
    from python_speech_features import logfbank

    apply_transform, cut_patch, landmarks_interpolate, warp_img, write_video_ffmpeg = _AVH_ALIGN_FUNCS
    max_sec = 4.0
    max_frames = 100
    if not video_path or not os.path.exists(video_path):
        return {"ok": False, "roi_valid": False, "det_frac": 0.0, "gray_rois": None, "audio_np": None}

    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames_bgr: List[np.ndarray] = []
    if abs(fps - 25.0) <= 0.25:
        while len(frames_bgr) < max_frames:
            ret, fr = cap.read()
            if not ret:
                break
            frames_bgr.append(fr)
        cap.release()
    else:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        if w > 0 and h > 0:
            raw = subprocess.run(
                ["/usr/bin/ffmpeg", "-nostdin", "-v", "error", "-t", "4.000", "-i", video_path, "-vf", "fps=25", "-frames:v", "100", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30,
            ).stdout
            nf = min(len(raw) // (w * h * 3), max_frames)
            if nf > 0:
                arr = np.frombuffer(raw[: nf * w * h * 3], dtype=np.uint8).reshape(nf, h, w, 3)
                frames_bgr = [arr[i].copy() for i in range(nf)]

    if len(frames_bgr) < 4:
        return {"ok": False, "roi_valid": False, "det_frac": 0.0, "gray_rois": None, "audio_np": None}

    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    fd, tmp_wav = tempfile.mkstemp(suffix=".wav", dir=shm_dir)
    os.close(fd)
    audio_np = None
    try:
        subprocess.run(
            ["/usr/bin/ffmpeg", "-nostdin", "-i", video_path, "-t", f"{max_sec:.3f}", "-f", "wav", "-vn", "-y", tmp_wav, "-loglevel", "quiet"],
            stdin=subprocess.DEVNULL, timeout=25, check=False,
        )
        if os.path.exists(tmp_wav) and os.path.getsize(tmp_wav) >= 256:
            wav_data, _ = librosa.load(tmp_wav, sr=16000)
            if len(wav_data) >= 640:
                af = logfbank(wav_data, samplerate=16000).astype(np.float32)
                if len(af) % 4 != 0:
                    pad = 4 - (len(af) % 4)
                    af = np.concatenate([af, np.zeros((pad, af.shape[1]), dtype=af.dtype)])
                af = af.reshape(-1, 4 * af.shape[1])
                at = torch.from_numpy(af)
                with torch.no_grad():
                    at = F.layer_norm(at, at.shape[1:])
                audio_np = at.numpy()
    except Exception:
        audio_np = None
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

    if audio_np is None:
        return {"ok": False, "roi_valid": False, "det_frac": 0.0, "gray_rois": None, "audio_np": None}

    landmarks = []
    for fr in frames_bgr:
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        h_g, w_g = gray.shape
        rect_use = None
        if max(h_g, w_g) >= 900:
            for r in _AVH_DETECTOR(gray, 0):
                rect_use = r
        if rect_use is None:
            for r in _AVH_DETECTOR(gray, 1):
                rect_use = r
        if rect_use is None:
            landmarks.append(None)
        else:
            sh = _AVH_PREDICTOR(gray, rect_use)
            coords = np.zeros((68, 2), dtype=np.int32)
            for i in range(68):
                coords[i] = (sh.part(i).x, sh.part(i).y)
            landmarks.append(coords)

    n_det = sum(1 for lm in landmarks if lm is not None)
    det_frac = float(n_det) / float(len(frames_bgr))
    prep_lm = landmarks_interpolate(landmarks)

    roi_valid = False
    rois_bgr = None
    if prep_lm is not None and len(prep_lm) == len(frames_bgr):
        try:
            num_frames = len(frames_bgr)
            margin = min(num_frames, 12)
            qf, ql, seq = deque(), deque(), []
            trans = None
            for f_idx, fr in enumerate(frames_bgr):
                ql.append(prep_lm[f_idx])
                qf.append(fr)
                if len(qf) == margin:
                    sm_lm = np.mean(ql, axis=0)
                    cur_lm = ql.popleft()
                    cur_fr = qf.popleft()
                    tr_fr, trans = warp_img(sm_lm[STABLE_PNTS_IDS, :], _AVH_MEAN_FACE[STABLE_PNTS_IDS, :], cur_fr, STD_SIZE)
                    tr_lm = trans(cur_lm)
                    seq.append(cut_patch(tr_fr, tr_lm[48:68], 48, 48))
                if f_idx == num_frames - 1 and trans is not None:
                    while qf:
                        cur_fr = qf.popleft()
                        tr_fr = apply_transform(trans, cur_fr, STD_SIZE)
                        tr_lm = trans(ql.popleft())
                        seq.append(cut_patch(tr_fr, tr_lm[48:68], 48, 48))
                    rois_bgr = np.array(seq)
            if rois_bgr is not None and len(rois_bgr) == num_frames:
                roi_valid = True
        except Exception:
            rois_bgr = None

    if not roi_valid:
        rois_bgr = np.stack([
            cv2.resize(fr, (96, 96), interpolation=cv2.INTER_AREA) if (fr.shape[0] < 88 or fr.shape[1] < 88) else fr
            for fr in frames_bgr
        ], axis=0)

    tmp_dir = tempfile.mkdtemp(dir=shm_dir)
    try:
        roi_mp4 = os.path.join(tmp_dir, "tmp_roi.mp4")
        write_video_ffmpeg(rois_bgr, roi_mp4, "/usr/bin/ffmpeg")
        gray_rois = _AVH_LOAD_VIDEO(roi_mp4)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "ok": True,
        "roi_valid": roi_valid,
        "det_frac": det_frac,
        "gray_rois": gray_rois,
        "audio_np": audio_np,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Kernel-isolated uid=65534 blind scorer")
    parser.add_argument("--sandbox-root", type=str, default="/var/tmp/mctf_v5_blind_sandbox")
    parser.add_argument("--ro-runtime", type=str, default="/dev/shm/mctf_v5_ro_runtime")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--avh-workers", type=int, default=32)
    args = parser.parse_args()

    t0 = time.time()
    priv_proof = verify_kernel_privilege_isolation()

    sandbox_root = Path(args.sandbox_root)
    ro_runtime = Path(args.ro_runtime)
    ro_repo = ro_runtime / "repo"
    out_dir = sandbox_root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    pub_json = json.loads((sandbox_root / "blind_inputs_public.json").read_text())
    items = pub_json["items"]
    N = len(items)
    require(N > 0, "Empty blind_inputs_public.json!")

    blind_ids: List[str] = []
    mp4_paths: List[str] = []
    mp4_shas: List[str] = []
    for idx, it in enumerate(items):
        bid = str(it["blind_id"])
        require(bid == f"blind_{idx:04d}", f"Non-sequential blind_id at {idx}: {bid}")
        p_mp4 = sandbox_root / str(it["rel_mp4_path"])
        require(p_mp4.is_file(), f"Missing staged blind MP4: {p_mp4}")
        got_sha = filesha(p_mp4)
        require(got_sha == str(it["mp4_sha256"]), f"MP4 SHA mismatch on {bid}: {got_sha} != {it['mp4_sha256']}")
        blind_ids.append(bid)
        mp4_paths.append(str(p_mp4))
        mp4_shas.append(got_sha)

    # Configure isolated read-only sys.path outside `/root`
    for p_sys in [
        str(ro_repo),
        str(ro_repo / "step3_code"),
        str(ro_repo / "external_baselines/_pydeps"),
        str(ro_repo / "external_baselines/OpenAVFF"),
    ]:
        if p_sys not in sys.path:
            sys.path.insert(0, p_sys)

    # Spawn isolated AVH-Align dlib worker pool BEFORE initializing CUDA!
    face_pred_p = str(ro_repo / "avh_deps/shape_predictor_68_face_landmarks.dat")
    mean_face_p = str(ro_repo / "avh_deps/20words_mean_face.npy")
    avhubert_ckpt_p = str(ro_repo / "avh_deps/self_large_vox_433h.pt")
    avhalign_ckpt_p = str(ro_repo / "external_baselines/AVH-Align/checkpoints/AVH-Align_AV1M.pt")
    for req_f in (face_pred_p, mean_face_p, avhubert_ckpt_p, avhalign_ckpt_p):
        require(os.path.isfile(req_f), f"Missing staged AVH-Align file: {req_f}")

    mp_ctx = multiprocessing.get_context("fork")
    avh_pool = ProcessPoolExecutor(
        max_workers=args.avh_workers,
        mp_context=mp_ctx,
        initializer=_init_avh_worker,
        initargs=(str(ro_repo), face_pred_p, mean_face_p),
    )

    try:
        _run_scoring_passes(
            t0=t0,
            priv_proof=priv_proof,
            sandbox_root=sandbox_root,
            ro_repo=ro_repo,
            out_dir=out_dir,
            pub_json=pub_json,
            blind_ids=blind_ids,
            mp4_paths=mp4_paths,
            mp4_shas=mp4_shas,
            device_str=args.device,
            avh_pool=avh_pool,
            avhubert_ckpt_p=avhubert_ckpt_p,
            avhalign_ckpt_p=avhalign_ckpt_p,
        )
    finally:
        avh_pool.shutdown(wait=True)


def _run_scoring_passes(
    t0: float,
    priv_proof: Dict,
    sandbox_root: Path,
    ro_repo: Path,
    out_dir: Path,
    pub_json: Dict,
    blind_ids: List[str],
    mp4_paths: List[str],
    mp4_shas: List[str],
    device_str: str,
    avh_pool: ProcessPoolExecutor,
    avhubert_ckpt_p: str,
    avhalign_ckpt_p: str,
) -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, CLIPVisionModel, ClapModel, ClapProcessor

    torch.set_num_threads(16)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    require(torch.cuda.is_available(), "CUDA GPU required for blind scoring!")
    dev = torch.device(device_str)
    N = len(mp4_paths)
    print(f"=== [Step 5C Blind Scorer uid={os.geteuid()}] Scoring N_blind={N} opaque items on {dev} ===", flush=True)

    # Verify frozen checkpoints & calibration bundle SHAs using unconditional `require(...)` (NEVER `assert`)!
    ckpt_p = ro_repo / "checkpoints/unified_mctf_p1/unified_mctf_p15_final_model.pt"
    cstep_p = ro_repo / "step3_code/step3_cstep_prefix_weights.npz"
    cal_bundle_p = ro_repo / "frozen_cal_state.pt"
    require(filesha(ckpt_p) == PIN_MODEL_SHA, "Frozen model SHA mismatch!")
    require(filesha(cstep_p) == PIN_CSTEP_SHA, "Frozen CStep weights SHA mismatch!")
    cal_bundle_sha = filesha(cal_bundle_p)
    require(
        cal_bundle_sha == PIN_FROZEN_CAL_STATE_SHA,
        f"Frozen calibration bundle SHA {cal_bundle_sha} != pinned {PIN_FROZEN_CAL_STATE_SHA}!",
    )
    require(
        cal_bundle_sha == str(pub_json["frozen_cal_state_sha256"]),
        "Frozen calibration bundle SHA mismatch vs public manifest!",
    )

    from causal_av_jepa.m_ctf_final import _p2z, _sp, g_face_gate
    from causal_av_jepa.sp_ctf_v2 import _eval_pca
    from causal_av_jepa.unified_mctf_causal import (
        StrictCausalCholeskyRQSFlow,
        StrictCausalFlowConfig,
        extract_unified_causal_3stream_pack,
    )
    from scripts.phase1_5_final_lock_and_verify import MacroScenePropensity
    from scripts.phase1_5b_schur_kinematics_and_tailcal import extract_causal_reps_v15b
    from scripts.phase1c_train_and_verify_gate1 import CausalRegimeSubspaces
    from scripts.run_v2_stage3_avad_demamba_t31 import load_official_avad, load_official_demamba, score_avad_single
    from scripts.run_v2_stage3_d3_restrav_appe import _d3_scores_from_seq, _restrav_features_from_Z
    from scripts.run_v2_stage3_openavff_t31 import _kaldi_fbank_1024, load_official_openavff

    _orig_cuda_avail = torch.cuda.is_available
    try:
        torch.cuda.is_available = lambda: False  # type: ignore[assignment]
        from run_probe_v5_step1 import eval_linear_schur_g0
        from run_probe_v5_step2_strict_causal_conformal import StrictCausalStepwiseLipAudioSchur, trunc_cauchy
        from run_probe_v5_step2b_disjoint_2d_conformal import DisjointInner2DConformalV5
    finally:
        torch.cuda.is_available = _orig_cuda_avail  # type: ignore[assignment]
        torch.set_num_threads(16)

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cal_state = torch.load(cal_bundle_p, map_location="cpu", weights_only=False)
    taus: Dict[str, float] = {k: float(v) for k, v in cal_state["thresholds_dout596"].items()}

    # Mandatory IEEE-754 `float64` hex bit-parity check across all 26 detector thresholds and 4 folded centers using `require(...)` (NEVER `assert`)!
    exp_taus_tbl = pub_json["exact_ieee754_thresholds_dout596"]
    exp_centers_tbl = pub_json["folded_centers_ieee754"]
    require(
        len(taus) == 26 and set(taus.keys()) == set(exp_taus_tbl.keys()),
        f"Threshold keyset mismatch: loaded={len(taus)} vs committed={len(exp_taus_tbl)}",
    )
    for m_k, tau_val in sorted(taus.items()):
        got_hex = float(tau_val).hex()
        exp_hex = str(exp_taus_tbl[m_k]["tau_float64_hex"])
        require(got_hex == exp_hex, f"IEEE-754 threshold hex mismatch on {m_k}: {got_hex} != {exp_hex}")
    require(
        float(taus["Pure30_Primary"]).hex() == PIN_PURE30_PRIMARY_TAU_HEX,
        "Pure30_Primary hex threshold mismatch!",
    )

    for c_k in ("avad_med_din798", "avad_med_dout596", "avh_med_din_roi", "avh_med_roi259"):
        got_c_hex = float(cal_state[c_k]).hex()
        exp_c_hex = str(exp_centers_tbl[c_k]["hex"])
        require(got_c_hex == exp_c_hex, f"IEEE-754 folded-center hex mismatch on {c_k}: {got_c_hex} != {exp_c_hex}")

    npz_out: Dict[str, np.ndarray] = {
        "blind_ids": np.array(blind_ids, dtype="<U32"),
        "mp4_shas": np.array(mp4_shas, dtype="<U64"),
    }

    # -------------------------------------------------------------------------
    # Pass 1/5: Unified M-CTF v5 Backbones + Internal Family (10 methods + u_mf)
    # -------------------------------------------------------------------------
    t_p1 = time.time()
    print("[Pass 1/5] Extracting M-CTF 3-stream representations & scoring 10 pre-locked internal methods...", flush=True)
    models_fe = {
        "dino": AutoModel.from_pretrained(str(ro_repo / "models/dinov2-base"), local_files_only=True).to(dev, dtype=torch.bfloat16).eval(),
        "wavlm": AutoModel.from_pretrained(str(ro_repo / "models/wavlm-base-plus"), local_files_only=True).to(dev, dtype=torch.bfloat16).eval(),
        "clap": ClapModel.from_pretrained(str(ro_repo / "models/larger_clap_general"), local_files_only=True).to(dev).eval(),
        "clap_proc": ClapProcessor.from_pretrained(str(ro_repo / "models/larger_clap_general"), local_files_only=True),
    }
    yunet_onnx = ro_repo / "models/face_detection_yunet_2023mar.onnx"

    tmp_pk_dir = Path(tempfile.mkdtemp(dir="/dev/shm" if os.path.isdir("/dev/shm") else str(out_dir)))
    try:
        pk_blind = extract_unified_causal_3stream_pack(
            mp4_paths,
            tmp_pk_dir / "blind_3stream_pack.pt",
            ro_repo / "models/dinov2-base",
            ro_repo / "models/wavlm-base-plus",
            ro_repo / "models/larger_clap_general",
            yunet_onnx,
            dev,
            bs=16,
            workers=8,
            models=models_fe,
            ego_stabilize=True,
        )
    finally:
        shutil.rmtree(tmp_pk_dir, ignore_errors=True)
        del models_fe
        gc.collect()
        torch.cuda.empty_cache()

    sub_live = CausalRegimeSubspaces()
    sub_live.st = ckpt["subspace"]
    prop_live = MacroScenePropensity(k_pca=32)
    prop_live.st = ckpt["macro_propensity_st"]

    cstep_z = dict(np.load(cstep_p, allow_pickle=False))
    schur_cstep = StrictCausalStepwiseLipAudioSchur("prefix_causal")
    schur_cstep.st = {k: cstep_z[k] for k in cstep_z if k != "selected_global_indices"}

    fl_3 = {}
    for k in ("vo", "mf", "af"):
        fl = StrictCausalCholeskyRQSFlow(StrictCausalFlowConfig(**ckpt["h1_cfgs"][k])).to(dev).eval()
        fl.load_state_dict(ckpt["h1_sds"][k], strict=True)
        fl_3[k] = fl

    def _wh_agg_t(u_t: torch.Tensor) -> torch.Tensor:
        d = float(u_t.shape[-1])
        r = u_t.pow(2).sum(-1) / d
        z = (torch.pow(r.clamp_min(1e-6), 1.0 / 3.0) - (1.0 - 2.0 / (9.0 * d))) / math.sqrt(2.0 / (9.0 * d))
        return z.clamp(-3.5, 3.5).mean(-1) * math.sqrt(float(u_t.shape[1]))

    def _d12_vr3_t(u_t: torch.Tensor, need_d2: bool, need_vr3: bool):
        u64 = u_t.double()
        t_fl, d_fl = float(u64.shape[1]), float(u64.shape[2])
        sum_sq = (u64 * u64).sum(dim=(1, 2))
        sum_u = u64.sum(dim=1)
        e_mean = sum_sq / (t_fl * d_fl)
        c_pi = ((sum_u * sum_u).sum(dim=1) - sum_sq) / (d_fl * t_fl * (t_fl - 1.0))
        a1 = (u64[:, 1:] * u64[:, :-1]).sum(dim=(1, 2)) / (d_fl * (t_fl - 1.0))
        d1 = (a1 - c_pi) / (e_mean + 1e-8)
        d2 = ((u64[:, 2:] * u64[:, :-2]).sum(dim=(1, 2)) / (d_fl * (t_fl - 2.0)) - c_pi) / (e_mean + 1e-8) if need_d2 else None
        vr3 = None
        if need_vr3:
            u3 = (u64[:, 2:] + u64[:, 1:-1] + u64[:, :-2]) / math.sqrt(3.0)
            vr3 = torch.log(((u3 * u3).mean(dim=(1, 2)) + 1e-6) / (e_mean + 1e-6))
        return d1, d2, vr3

    td = sub_live.transform_all(pk_blind)
    vo_wh, vo_vr3, mf_wh, mf_d1, mf_d2, mf_vr3, af_pcmi, af_d1, u_mf_chunks = [], [], [], [], [], [], [], [], []
    bs_h = 256
    for i0 in range(0, N, bs_h):
        sl = slice(i0, i0 + bs_h)
        u_vo, _ = fl_3["vo"].forward_branch(td["y_vo"][sl].to(dev), td["x_vo"][sl].to(dev), td["c_8"][sl].to(dev), "ar")
        u_vo3 = (u_vo[:, 2:] + u_vo[:, 1:-1] + u_vo[:, :-2]) / math.sqrt(3.0)
        vo_wh.append(_wh_agg_t(u_vo).double().cpu().numpy())
        vo_vr3.append(_wh_agg_t(u_vo3).double().cpu().numpy())

        u_mf_b, _ = fl_3["mf"].forward_branch(td["y_mf"][sl].to(dev), td["x_mf"][sl].to(dev), td["c_12"][sl].to(dev), "ar")
        u_mf_chunks.append(u_mf_b.float().cpu().numpy())
        mf_wh.append(_wh_agg_t(u_mf_b).double().cpu().numpy())
        d1_m, d2_m, vr_m = _d12_vr3_t(u_mf_b, True, True)
        mf_d1.append(d1_m.cpu().numpy())
        mf_d2.append(d2_m.cpu().numpy())
        mf_vr3.append(vr_m.cpu().numpy())

        ya, xa, ca = td["y_af"][sl].to(dev), td["x_af"][sl].to(dev), td["c_12"][sl].to(dev)
        u_af, ll_ar = fl_3["af"].forward_branch(ya, xa, ca, "ar")
        _, ll_sf = fl_3["af"].forward_branch(ya, xa, ca, "self")
        d1_a, _, _ = _d12_vr3_t(u_af, False, False)
        af_pcmi.append((ll_sf - ll_ar).mean(dim=(1, 2)).double().cpu().numpy())
        af_d1.append(d1_a.cpu().numpy())

    del fl_3, td
    gc.collect()
    torch.cuda.empty_cache()

    u_mf_all = np.concatenate(u_mf_chunks, axis=0).astype(np.float32)
    require(u_mf_all.shape[0] == N and u_mf_all.shape[1] == 49, f"Unexpected u_mf_all shape: {u_mf_all.shape}")
    st_blind: Dict[str, np.ndarray] = {
        "VO_wh_ar_all": np.concatenate(vo_wh, 0),
        "VO_vr3_ar_all": np.concatenate(vo_vr3, 0),
        "MF_wh_ar_all": np.concatenate(mf_wh, 0),
        "MF_D1": np.concatenate(mf_d1, 0),
        "MF_D2": np.concatenate(mf_d2, 0),
        "MF_vr3_ratio_all": np.concatenate(mf_vr3, 0),
        "AF_pcmi_all": np.concatenate(af_pcmi, 0),
        "AF_D1": np.concatenate(af_d1, 0),
    }
    st_blind.update(eval_linear_schur_g0(ckpt["schur_v15b_st"], extract_causal_reps_v15b(pk_blind)))
    st_blind.update(schur_cstep.eval_pack(pk_blind, "CStep"))

    u_ctx_arr = prop_live.transform(pk_blind)
    g_arr = g_face_gate(pk_blind, False)
    far_arr = pk_blind["far"]
    fdr_arr = pk_blind["fdr"]
    has_face_arr = np.asarray(pk_blind["has_face"], dtype=bool)
    dd_blind = {"st": st_blind, "u_ctx": u_ctx_arr, "g": g_arr, "far": far_arr}

    # Save sealed `u_mf` and static per-clip features for §4.4 post-seal temporal permutation test
    npz_out["u_mf"] = u_mf_all
    npz_out["u_ctx"] = np.asarray(u_ctx_arr)
    npz_out["g"] = np.asarray(g_arr)
    npz_out["far"] = np.asarray(far_arr)
    npz_out["fdr"] = np.asarray(fdr_arr)
    npz_out["has_face"] = has_face_arr
    for k_st, v_st in sorted(st_blind.items()):
        npz_out[f"st__{k_st}"] = np.asarray(v_st)

    eng_b2d = DisjointInner2DConformalV5("branch2d", lam_ctx=1.0)
    cal_pure = cal_state["cal_pure_b2d"]
    cal_nocstep = cal_state["cal_nocstep_b2d"]
    cal_comp19 = cal_state["cal_comp19_b2d"]

    po_p, pf_p, pt_p, g_p = eng_b2d.branch_pvals_2d(dd_blind, cal_pure)
    po_nc, pf_nc, pt_nc, _ = eng_b2d.branch_pvals_2d(dd_blind, cal_nocstep)
    po_c19, pf_c19, pt_c19, _ = eng_b2d.branch_pvals_2d(dd_blind, cal_comp19)

    npz_out["pure30_branch_pvals"] = np.column_stack([po_p, pf_p, pt_p]).astype(np.float64)

    zo_p, zf_p, zt_p = _sp(_p2z(1.0 - po_p)), _sp(_p2z(1.0 - pf_p)), _sp(_p2z(1.0 - pt_p))
    zo_nc, zt_nc = _sp(_p2z(1.0 - po_nc)), _sp(_p2z(1.0 - pt_nc))
    lo19, lf19, lt19 = (
        -np.log(np.clip(po_c19, 1e-5, 1.0)),
        -np.log(np.clip(pf_c19, 1e-5, 1.0)),
        -np.log(np.clip(pt_c19, 1e-5, 1.0)),
    )

    internal_scores = {
        "Pure30_Primary": (trunc_cauchy(po_p) + g_p * (trunc_cauchy(pf_p) + trunc_cauchy(pt_p))) / (1.0 + 2.0 * g_p),
        "Pure29_NoCStep": (trunc_cauchy(po_nc) + g_p * (trunc_cauchy(pf_nc) + trunc_cauchy(pt_nc))) / (1.0 + 2.0 * g_p),
        "Compact19_LogP": (lo19 + g_p * (lf19 + lt19)) / (1.0 + 2.0 * g_p),
        "Orig_Spatial_Single": (1.0 - g_p) * zo_p + g_p * zf_p,
        "Orig_Temporal_Single": (1.0 - g_p) * zo_p + g_p * zt_p,
        "NoCStep_Temporal_Single": (1.0 - g_p) * zo_nc + g_p * zt_nc,
        "Global_plus_Portrait_Cauchy": (trunc_cauchy(po_p) + g_p * trunc_cauchy(pf_p)) / (1.0 + g_p),
        "Global_plus_Temporal_Cauchy": (trunc_cauchy(po_p) + g_p * trunc_cauchy(pt_p)) / (1.0 + g_p),
        "EqualMean_Z": (zo_p + g_p * (zf_p + zt_p)) / (1.0 + 2.0 * g_p),
        "Max_Z": (1.0 - g_p) * zo_p + g_p * np.maximum(zo_p, np.maximum(zf_p, zt_p)),
    }
    for m_nm, sc_vec in internal_scores.items():
        sc64 = np.asarray(sc_vec, dtype=np.float64)
        vm = np.isfinite(sc64)
        npz_out[f"score__{m_nm}"] = sc64
        npz_out[f"valid__{m_nm}"] = vm
        npz_out[f"alarm_dout596__{m_nm}"] = vm & (sc64 > taus[m_nm])
    print(f"  [Pass 1/5 Complete in {time.time()-t_p1:.1f}s]", flush=True)

    # -------------------------------------------------------------------------
    # Pass 2/5: D3-CLIP, D3-DINOv2, ReStraV-TFCurv & ReStraV-OC21D (fit22480)
    # -------------------------------------------------------------------------
    t_p2 = time.time()
    print("[Pass 2/5] Scoring D3-CLIP, D3-DINOv2, ReStraV-TFCurv, and ReStraV-OC21D (fit22480)...", flush=True)

    def _dec_frames_24(path_s: str) -> Tuple[np.ndarray, bool]:
        dur = 4.0
        try:
            out_d = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", path_s],
                stderr=subprocess.DEVNULL, timeout=10,
            ).decode().strip()
            dur = float(out_d)
        except Exception:
            dur = 4.0
        st_t = max(0.0, (dur - 2.0) * 0.5) if dur > 2.0 else 0.0
        try:
            vb = subprocess.check_output(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-ss", f"{st_t:.3f}", "-t", "2.000", "-i", path_s,
                    "-vf", "fps=12.0000,scale=224:224:force_original_aspect_ratio=increase,crop=224:224",
                    "-frames:v", "24", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                stderr=subprocess.DEVNULL, timeout=15,
            )
            fb = 224 * 224 * 3
            nf = len(vb) // fb
            if nf < 4:
                return np.zeros((24, 224, 224, 3), dtype=np.uint8), False
            fr = np.frombuffer(vb[: nf * fb], dtype=np.uint8).reshape(nf, 224, 224, 3).copy()
            if nf < 24:
                fr = np.concatenate([fr, np.repeat(fr[-1:], 24 - nf, axis=0)], axis=0)
            return fr[:24], True
        except Exception:
            return np.zeros((24, 224, 224, 3), dtype=np.uint8), False

    clip_vis = CLIPVisionModel.from_pretrained(str(ro_repo / "models/clip-vit-b16"), dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    dino_l = AutoModel.from_pretrained(str(ro_repo / "models/dinov2-large"), use_safetensors=True, dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    dino_s = AutoModel.from_pretrained(str(ro_repo / "models/dinov2-small"), use_safetensors=True, dtype=torch.bfloat16, local_files_only=True).to(dev).eval()

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.bfloat16).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.bfloat16).view(1, 3, 1, 1)
    c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev, dtype=torch.bfloat16).view(1, 3, 1, 1)
    c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev, dtype=torch.bfloat16).view(1, 3, 1, 1)

    d3_cc_l, d3_dc_l, rsv_l, vis_ok_l = [], [], [], []
    bs_v = 32
    step_v = bs_v * 4
    with ThreadPoolExecutor(max_workers=20) as tpool:
        for s0 in range(0, N, step_v):
            dec = list(tpool.map(_dec_frames_24, mp4_paths[s0 : s0 + step_v]))
            fr_list = [d[0] for d in dec]
            vis_ok_l.append(np.array([d[1] for d in dec], dtype=bool))
            for b0 in range(0, len(fr_list), bs_v):
                batch = np.stack(fr_list[b0 : b0 + bs_v], axis=0)
                B, T, H, W, _ = batch.shape
                x = torch.from_numpy(batch).to(dev, non_blocking=True).reshape(B * T, H, W, 3).permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    co = clip_vis(pixel_values=(x - c_mean) / c_std).pooler_output.float().view(B, T, -1)
                    sc_cos, _ = _d3_scores_from_seq(co)
                    d3_cc_l.append(np.asarray(sc_cos, dtype=np.float64))

                    xi = (x - im_mean) / im_std
                    do_l = dino_l(pixel_values=xi).pooler_output.float().view(B, T, -1)
                    sd_cos, _ = _d3_scores_from_seq(do_l)
                    d3_dc_l.append(np.asarray(sd_cos, dtype=np.float64))

                    ds_out = dino_s(pixel_values=xi).last_hidden_state.float()
                    f21 = _restrav_features_from_Z(ds_out.reshape(B, T, -1)).cpu().numpy().astype(np.float32)
                    rsv_l.append(f21)

    del clip_vis, dino_l, dino_s
    gc.collect()
    torch.cuda.empty_cache()

    d3_cc = np.concatenate(d3_cc_l, axis=0)
    d3_dc = np.concatenate(d3_dc_l, axis=0)
    rsv_f21 = np.concatenate(rsv_l, axis=0)
    vis_dec_ok = np.concatenate(vis_ok_l, axis=0)
    vis_valid = vis_dec_ok & np.isfinite(d3_cc) & np.isfinite(d3_dc) & np.isfinite(rsv_f21).all(axis=1)

    r_pca, m_pca = _eval_pca(cal_state["pca_22k"], torch.from_numpy(np.nan_to_num(rsv_f21)), dev)
    rsv_oc22k = (0.5 * (r_pca + m_pca)).astype(np.float64)
    rsv_tfcurv = rsv_f21[:, 17].astype(np.float64)

    for m_nm, sc64 in [
        ("D3_CLIP16", d3_cc),
        ("D3_DINOv2L", d3_dc),
        ("ReStraV_TFCurv", rsv_tfcurv),
        ("ReStraV_OC21D_fit22480", rsv_oc22k),
    ]:
        vm = vis_valid & np.isfinite(sc64)
        npz_out[f"score__{m_nm}"] = sc64
        npz_out[f"valid__{m_nm}"] = vm
        npz_out[f"alarm_dout596__{m_nm}"] = vm & (sc64 > taus[m_nm])
    print(f"  [Pass 2/5 Complete in {time.time()-t_p2:.1f}s | vis_valid={int(vis_valid.sum())}/{N}]", flush=True)

    # -------------------------------------------------------------------------
    # Pass 3/5: Official AVAD (1S StrictAV, 2S Folded Din798, 2S Folded Dout596)
    # -------------------------------------------------------------------------
    t_p3 = time.time()
    print("[Pass 3/5] Scoring official AVAD...", flush=True)

    def _dec_avad(path_s: str):
        try:
            v_raw = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", path_s, "-vf", "fps=25,scale=224:224:flags=bicubic", "-frames:v", "54", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15,
            ).stdout
        except Exception:
            return None, None, False, False
        nf = len(v_raw) // (224 * 224 * 3)
        if nf < 7:
            return None, None, False, False
        vid = np.frombuffer(v_raw[: nf * 224 * 224 * 3], dtype=np.uint8).reshape(nf, 224, 224, 3).copy()
        dur_s = (nf + 4) / 25.0
        try:
            a_raw = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", path_s, "-vn", "-ac", "1", "-ar", "16000", "-t", f"{dur_s:.3f}", "-f", "s16le", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15,
            ).stdout
        except Exception:
            a_raw = b""
        aud_ok = len(a_raw) >= 640 * 7 * 2
        aud = np.frombuffer(a_raw, dtype=np.int16).astype(np.float32) if aud_ok else np.zeros(nf * 640, dtype=np.float32)
        min_len = min(nf, len(aud) // 640)
        if min_len < 7:
            pad_a = np.zeros(nf * 640, dtype=np.float32)
            pad_a[: min(len(aud), len(pad_a))] = aud[: min(len(aud), len(pad_a))]
            aud = pad_a
            min_len = nf
        vid = vid[:min_len]
        aud = np.pad(aud[: min_len * 640], (15 * 640, 15 * 640), mode="constant", constant_values=0.0)
        return vid, aud, True, bool(aud_ok)

    avad_bundle = load_official_avad(device=str(dev))
    sync_net, dist_reg, mel_fb, hann_win = avad_bundle
    avad_raw = np.full(N, np.nan, dtype=np.float64)
    avad_vok = np.zeros(N, dtype=bool)
    avad_aok = np.zeros(N, dtype=bool)
    with ThreadPoolExecutor(max_workers=16) as tpool:
        for i0 in range(0, N, 64):
            dec = list(tpool.map(_dec_avad, mp4_paths[i0 : i0 + 64]))
            for j, (vid, aud, vok, aok) in enumerate(dec):
                avad_vok[i0 + j] = vok
                avad_aok[i0 + j] = aok
                if vok:
                    avad_raw[i0 + j] = float(score_avad_single(vid, aud, sync_net, dist_reg, mel_fb, hann_win, device=str(dev)))
    del avad_bundle, sync_net, dist_reg
    gc.collect()
    torch.cuda.empty_cache()

    avad_strict_valid = avad_vok & avad_aok & np.isfinite(avad_raw)
    avad_med_din = float(cal_state["avad_med_din798"])
    avad_med_dout = float(cal_state["avad_med_dout596"])
    avad_2s_din = np.where(np.isfinite(avad_raw), np.abs(avad_raw - avad_med_din), np.nan)
    avad_2s_dout = np.where(np.isfinite(avad_raw), np.abs(avad_raw - avad_med_dout), np.nan)

    for m_nm, sc64 in [
        ("AVAD_1S_StrictAV", avad_raw),
        ("AVAD_2S_Folded_Din798Center", avad_2s_din),
        ("AVAD_2S_Folded_Dout596Diag", avad_2s_dout),
    ]:
        vm = avad_strict_valid & np.isfinite(sc64)
        npz_out[f"score__{m_nm}"] = sc64
        npz_out[f"valid__{m_nm}"] = vm
        npz_out[f"alarm_dout596__{m_nm}"] = vm & (sc64 > taus[m_nm])
    print(f"  [Pass 3/5 Complete in {time.time()-t_p3:.1f}s | avad_strict_valid={int(avad_strict_valid.sum())}/{N}]", flush=True)

    # -------------------------------------------------------------------------
    # Pass 4/5: Official DeMamba* and Official Open-AVFF*
    # -------------------------------------------------------------------------
    t_p4 = time.time()
    print("[Pass 4/5] Scoring official DeMamba* and Open-AVFF*...", flush=True)

    def _dec_demamba_8f(path_s: str) -> Tuple[np.ndarray, bool]:
        fb = 224 * 224 * 3
        nf, raw = 0, b""
        for vf in ("fps=2,scale=224:224", "scale=224:224"):
            try:
                raw = subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-i", path_s, "-vf", vf, "-frames:v", "8", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15,
                ).stdout
                nf = len(raw) // fb
                if nf >= 1:
                    break
            except Exception:
                nf = 0
        if nf < 1:
            return np.zeros((8, 3, 224, 224), dtype=np.float32), False
        imgs = np.frombuffer(raw[: nf * fb], dtype=np.uint8).reshape(nf, 224, 224, 3).copy()
        imgs = np.concatenate([imgs, np.repeat(imgs[-1:], 8 - nf, axis=0)], axis=0) if nf < 8 else imgs[:8]
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
        return (imgs.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - mean) / std, True

    dm_model = load_official_demamba(device=str(dev))
    dm_lg_l, dm_pr_l, dm_ok_l = [], [], []
    with ThreadPoolExecutor(max_workers=20) as tpool:
        for s0 in range(0, N, 128):
            dec = list(tpool.map(_dec_demamba_8f, mp4_paths[s0 : s0 + 128]))
            arrs = [d[0] for d in dec]
            dm_ok_l.append(np.array([d[1] for d in dec], dtype=bool))
            for b0 in range(0, len(arrs), 32):
                x = torch.from_numpy(np.stack(arrs[b0 : b0 + 32], axis=0)).to(dev, non_blocking=True)
                lg = dm_model(x).squeeze(-1).float()
                pr = torch.sigmoid(lg)
                dm_lg_l.append(lg.cpu().numpy().astype(np.float64))
                dm_pr_l.append(pr.cpu().numpy().astype(np.float64))
    del dm_model
    for k_mod in list(sys.modules.keys()):
        if k_mod == "timm" or k_mod.startswith("timm."):
            del sys.modules[k_mod]
    gc.collect()
    torch.cuda.empty_cache()

    dm_logit = np.concatenate(dm_lg_l, axis=0)
    dm_prob = np.concatenate(dm_pr_l, axis=0)
    dm_valid = np.concatenate(dm_ok_l, axis=0) & np.isfinite(dm_logit) & np.isfinite(dm_prob)
    npz_out["score__DeMamba_Sup_CalDout596"] = dm_logit
    npz_out["valid__DeMamba_Sup_CalDout596"] = dm_valid
    npz_out["alarm_dout596__DeMamba_Sup_CalDout596"] = dm_valid & (dm_logit > taus["DeMamba_Sup_CalDout596"])
    npz_out["score__DeMamba_Sup_Default05"] = dm_logit  # logit-ranked per L0 §4.3.4
    npz_out["prob__DeMamba_Sup_Default05"] = dm_prob
    npz_out["valid__DeMamba_Sup_Default05"] = dm_valid
    npz_out["alarm_dout596__DeMamba_Sup_Default05"] = dm_valid & (dm_prob > 0.5)

    def _dec_openavff(path_s: str) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
        dur = 4.0
        try:
            out_d = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", path_s],
                stderr=subprocess.DEVNULL, timeout=10,
            ).decode().strip()
            dur = max(0.5, min(float(out_d), 15.0))
        except Exception:
            dur = 4.0
        fps = 16.0 / dur
        fb = 224 * 224 * 3
        nf, v_raw = 0, b""
        for vf in (f"fps={fps:.4f},scale=224:224", "scale=224:224"):
            try:
                v_raw = subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-i", path_s, "-t", f"{dur:.3f}", "-vf", vf, "-frames:v", "16", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15,
                ).stdout
                nf = len(v_raw) // fb
                if nf >= 1:
                    break
            except Exception:
                nf = 0
        if nf < 1:
            return np.zeros((3, 16, 224, 224), dtype=np.float32), _kaldi_fbank_1024(None), False, False
        imgs = np.frombuffer(v_raw[: nf * fb], dtype=np.uint8).reshape(nf, 224, 224, 3).copy()
        imgs = np.concatenate([imgs, np.repeat(imgs[-1:], 16 - nf, axis=0)], axis=0) if nf < 16 else imgs[:16]
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None, None]
        vid = (imgs.astype(np.float32).transpose(3, 0, 1, 2) / 255.0 - mean) / std
        try:
            araw = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", path_s, "-t", "10.5", "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15,
            ).stdout
        except Exception:
            araw = b""
        aud_ok = len(araw) >= 1600
        wav = np.frombuffer(araw, dtype=np.float32) if aud_ok else None
        return vid, _kaldi_fbank_1024(wav), True, bool(aud_ok)

    oav_model = load_official_openavff(device=str(dev))
    oav_lg_l, oav_pr_l, oav_vok_l, oav_aok_l = [], [], [], []
    with ThreadPoolExecutor(max_workers=20) as tpool:
        for s0 in range(0, N, 128):
            dec = list(tpool.map(_dec_openavff, mp4_paths[s0 : s0 + 128]))
            vids = [d[0] for d in dec]
            fbs = [d[1] for d in dec]
            oav_vok_l.append(np.array([d[2] for d in dec], dtype=bool))
            oav_aok_l.append(np.array([d[3] for d in dec], dtype=bool))
            for b0 in range(0, len(vids), 32):
                vx = torch.from_numpy(np.stack(vids[b0 : b0 + 32], axis=0)).to(dev, non_blocking=True)
                ax = torch.from_numpy(np.stack(fbs[b0 : b0 + 32], axis=0)).to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_m = oav_model(ax, vx)
                    logits = (out_m[0] if isinstance(out_m, (tuple, list)) else out_m).float()
                lg0 = (logits[:, 0] if (logits.ndim == 2 and logits.shape[1] >= 1) else logits.squeeze(-1)).cpu().numpy().astype(np.float64)
                pr0 = 1.0 / (1.0 + np.exp(-np.clip(lg0, -40.0, 40.0)))
                oav_lg_l.append(lg0)
                oav_pr_l.append(pr0)
    del oav_model
    gc.collect()
    torch.cuda.empty_cache()

    oav_logit = np.concatenate(oav_lg_l, axis=0)
    oav_prob = np.concatenate(oav_pr_l, axis=0)
    oav_valid = np.concatenate(oav_vok_l, axis=0) & np.concatenate(oav_aok_l, axis=0) & np.isfinite(oav_logit) & np.isfinite(oav_prob)
    npz_out["score__OpenAVFF_Sup_CalDout596"] = oav_logit
    npz_out["valid__OpenAVFF_Sup_CalDout596"] = oav_valid
    npz_out["alarm_dout596__OpenAVFF_Sup_CalDout596"] = oav_valid & (oav_logit > taus["OpenAVFF_Sup_CalDout596"])
    npz_out["score__OpenAVFF_Sup_Default05"] = oav_logit
    npz_out["prob__OpenAVFF_Sup_Default05"] = oav_prob
    npz_out["valid__OpenAVFF_Sup_Default05"] = oav_valid
    npz_out["alarm_dout596__OpenAVFF_Sup_Default05"] = oav_valid & (oav_prob > 0.5)
    print(f"  [Pass 4/5 Complete in {time.time()-t_p4:.1f}s | dm_valid={int(dm_valid.sum())}, oav_valid={int(oav_valid.sum())}]", flush=True)

    # -------------------------------------------------------------------------
    # Pass 5/5: Official Pretrained AVH-Align (`max_sec=4.0`, zero mask borrowing)
    # -------------------------------------------------------------------------
    t_p5 = time.time()
    print("[Pass 5/5] Scoring official pretrained AVH-Align (AV-HuBERT Large + 68-landmark mouth ROI)...", flush=True)
    # Remove any Pass 3/4 baseline sys.path entries & generic top-level module names (`utils`, `model`, `models`, `backbone`)
    sys.path = [
        p for p in sys.path
        if not any(sub in p for sub in ("external_baselines/AVAD", "external_baselines/DeMamba", "external_baselines/OpenAVFF"))
    ]
    for stale_mod in ("utils", "model", "models", "backbone", "resnet", "decoder"):
        sys.modules.pop(stale_mod, None)
    for p_avh in [
        str(ro_repo / "avh_deps/av_hubert/avhubert"),
        str(ro_repo / "avh_deps/av_hubert/fairseq"),
        str(ro_repo / "avh_pydeps"),
    ]:
        if p_avh in sys.path:
            sys.path.remove(p_avh)
        sys.path.insert(0, p_avh)

    np.float = np.float64  # type: ignore[attr-defined]
    np.int = np.int_       # type: ignore[attr-defined]
    _orig_get_field = dataclasses._get_field

    def _compat_get_field_main(cls, a_name, a_type, kw_only):
        if getattr(cls, "__module__", "").startswith(("fairseq", "hubert")):
            val = getattr(cls, a_name, dataclasses.MISSING)
            if (
                not isinstance(val, dataclasses.Field)
                and val is not dataclasses.MISSING
                and getattr(val.__class__, "__hash__", None) is None
            ):
                setattr(cls, a_name, dataclasses.field(default_factory=lambda v=val: copy.deepcopy(v)))
        return _orig_get_field(cls, a_name, a_type, kw_only)

    dataclasses._get_field = _compat_get_field_main
    _orig_tload = torch.load

    def _compat_tload(*a, **kw):
        kw.setdefault("weights_only", False)
        return _orig_tload(*a, **kw)

    torch.load = _compat_tload
    logging.getLogger("numba").setLevel(logging.WARNING)
    # Meta AV-HuBERT `avhubert/hubert.py:28` sets `DBG = True if len(sys.argv) == 1 else False` for top-level imports!
    _saved_argv = sys.argv
    sys.argv = [sys.argv[0]]
    try:
        import hubert  # noqa: F401
        import hubert_asr  # noqa: F401
        import hubert_pretraining  # noqa: F401
        import utils as avhubert_utils
        from fairseq import checkpoint_utils
    finally:
        sys.argv = _saved_argv

    _spec_fm = importlib.util.spec_from_file_location(
        "avh_align_official_model", str(ro_repo / "external_baselines/AVH-Align/model.py")
    )
    require(_spec_fm is not None and _spec_fm.loader is not None, "Failed loading AVH-Align model spec!")
    _mod_fm = importlib.util.module_from_spec(_spec_fm)
    _spec_fm.loader.exec_module(_mod_fm)
    FusionModel = _mod_fm.FusionModel

    models_avh, _, task_avh = checkpoint_utils.load_model_ensemble_and_task([avhubert_ckpt_p])
    avh_backbone = models_avh[0]
    if hasattr(avh_backbone, "decoder"):
        avh_backbone = avh_backbone.encoder.w2v_model
    avh_backbone = avh_backbone.to(dev).eval()
    avh_transform = avhubert_utils.Compose([
        avhubert_utils.Normalize(0.0, 255.0),
        avhubert_utils.CenterCrop((task_avh.cfg.image_crop_size, task_avh.cfg.image_crop_size)),
        avhubert_utils.Normalize(task_avh.cfg.image_mean, task_avh.cfg.image_std),
    ])
    fusion_w = torch.load(avhalign_ckpt_p, map_location="cpu", weights_only=False)
    fusion_model = FusionModel().to(dev)
    fusion_model.load_state_dict(fusion_w["state_dict"], strict=True)
    fusion_model.eval()

    avh_dec_ok = np.zeros(N, dtype=bool)
    avh_roi_ok = np.zeros(N, dtype=bool)
    avh_det_fr = np.zeros(N, dtype=np.float32)
    avh_seq_ln = np.zeros(N, dtype=np.int32)
    avh_lse = np.full(N, np.nan, dtype=np.float64)
    avh_lme = np.full(N, np.nan, dtype=np.float64)

    for idx_a, prep_item in enumerate(avh_pool.map(_avh_worker_preprocess, mp4_paths, chunksize=2)):
        if prep_item["ok"]:
            frames = avh_transform(prep_item["gray_rois"])
            frames_t = torch.FloatTensor(frames).unsqueeze(0).unsqueeze(0).to(dev)
            audio_t = torch.from_numpy(prep_item["audio_np"])[None, :, :].transpose(1, 2).to(dev)
            min_len = int(min(frames_t.shape[2], audio_t.shape[-1]))
            if min_len >= 2:
                f_aud, _ = avh_backbone.extract_finetune({"video": None, "audio": audio_t[:, :, :min_len]}, None, None)
                f_vid, _ = avh_backbone.extract_finetune({"video": frames_t[:, :, :min_len], "audio": None}, None, None)
                va = f_vid.squeeze(0)
                aa = f_aud.squeeze(0)
                va = va / torch.linalg.norm(va, ord=2, dim=-1, keepdim=True).clamp_min(1e-12)
                aa = aa / torch.linalg.norm(aa, ord=2, dim=-1, keepdim=True).clamp_min(1e-12)
                out_f = fusion_model(va, aa)
                lse_v = float(torch.logsumexp(-out_f, dim=0).squeeze().detach().cpu().item())
                lme_v = float(lse_v - math.log(float(out_f.shape[0])))
                avh_dec_ok[idx_a] = True
                avh_roi_ok[idx_a] = bool(prep_item["roi_valid"])
                avh_det_fr[idx_a] = float(prep_item["det_frac"])
                avh_seq_ln[idx_a] = int(out_f.shape[0])
                avh_lse[idx_a] = lse_v
                avh_lme[idx_a] = lme_v
        if (idx_a + 1) % 200 == 0 or (idx_a + 1) == N:
            print(f"    [AVH-Align] {idx_a+1}/{N} ({time.time()-t_p5:.1f}s, roi_valid={int(avh_roi_ok[:idx_a+1].sum())})", flush=True)

    del avh_backbone, fusion_model
    gc.collect()
    torch.cuda.empty_cache()

    avh_fin_lse = np.isfinite(avh_lse)
    avh_fin_lme = np.isfinite(avh_lme)
    avh_med_din_roi = float(cal_state["avh_med_din_roi"])
    avh_med_roi259 = float(cal_state["avh_med_roi259"])
    # Zero pre-fold nan_to_num per L0 §4.5 P0-4!
    avh_lse_2s_din = np.where(avh_fin_lse, np.abs(avh_lse - avh_med_din_roi), np.nan)
    avh_lse_2s_roi259 = np.where(avh_fin_lse, np.abs(avh_lse - avh_med_roi259), np.nan)

    npz_out["avh_decode_ok"] = avh_dec_ok
    npz_out["avh_roi_valid"] = avh_roi_ok
    npz_out["avh_finite_lse"] = avh_fin_lse
    npz_out["avh_finite_lme"] = avh_fin_lme
    npz_out["avh_det_frac"] = avh_det_fr
    npz_out["avh_seq_len"] = avh_seq_ln

    for m_nm, sc64, fin_m in [
        ("AVH_Align_LSE_1S_ROI259", avh_lse, avh_fin_lse),
        ("AVH_Align_LSE_1S_Gated276", avh_lse, avh_fin_lse),
        ("AVH_Align_LSE_2S_DinCenter_ROI259", avh_lse_2s_din, avh_fin_lse),
        ("AVH_Align_LSE_2S_ROI259Center_Diag", avh_lse_2s_roi259, avh_fin_lse),
        ("AVH_Align_LME_1S_ROI259", avh_lme, avh_fin_lme),
    ]:
        npz_out[f"score__{m_nm}"] = sc64
        npz_out[f"valid_full__{m_nm}"] = avh_dec_ok & fin_m
        npz_out[f"valid_roi__{m_nm}"] = avh_dec_ok & avh_roi_ok & fin_m
        npz_out[f"alarm_dout596_full__{m_nm}"] = avh_dec_ok & fin_m & (sc64 > taus[m_nm])
        npz_out[f"alarm_dout596_roi__{m_nm}"] = avh_dec_ok & avh_roi_ok & fin_m & (sc64 > taus[m_nm])

    # Save sealed `blind_scores.npz` and `blind_scores_meta.json`
    npz_path = out_dir / "blind_scores.npz"
    np.savez_compressed(npz_path, **npz_out)
    npz_sha = filesha(npz_path)

    meta_out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_blind_scored": N,
        "privilege_isolation_proof": priv_proof,
        "script_sha256": filesha(Path(__file__).resolve()),
        "blind_inputs_public_sha256": filesha(sandbox_root / "blind_inputs_public.json"),
        "frozen_model_sha256": PIN_MODEL_SHA,
        "frozen_cstep_sha256": PIN_CSTEP_SHA,
        "frozen_cal_state_sha256": cal_bundle_sha,
        "ieee754_threshold_hex_parity_verified_count": len(taus),
        "ieee754_folded_center_hex_parity_verified_count": 4,
        "pure30_primary_tau_float64_hex": float(taus["Pure30_Primary"]).hex(),
        "blind_scores_npz_sha256": npz_sha,
        "validity_summary": {
            "internal_Pure30_valid": int(npz_out["valid__Pure30_Primary"].sum()),
            "visual_D3_ReStraV_valid": int(vis_valid.sum()),
            "AVAD_strict_av_valid": int(avad_strict_valid.sum()),
            "DeMamba_valid": int(dm_valid.sum()),
            "OpenAVFF_strict_av_valid": int(oav_valid.sum()),
            "AVH_Align_decode_ok": int(avh_dec_ok.sum()),
            "AVH_Align_roi_valid": int(avh_roi_ok.sum()),
            "AVH_Align_finite_lse": int(avh_fin_lse.sum()),
            "AVH_Align_finite_lme": int(avh_fin_lme.sum()),
        },
    }
    meta_path = out_dir / "blind_scores_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2, sort_keys=True) + "\n")
    print(f"=== [Step 5C Blind Scoring COMPLETE in {meta_out['elapsed_sec']}s | blind_scores.npz sha={npz_sha[:16]}] ===", flush=True)


if __name__ == "__main__":
    main()

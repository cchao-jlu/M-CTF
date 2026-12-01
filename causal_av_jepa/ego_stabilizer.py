# -*- coding: utf-8 -*-
"""Deterministic Classical Ego-Motion Stabilization for Pan & 3D Ken Burns Invariance.

Estimates frame-to-frame global 2D similarity ego-motion (translation + gentle dolly zoom,
zero trainable parameters, zero synthetic data) via sparse Lucas-Kanade optical flow + RANSAC
with Hanning-windowed phase-correlation fallback, and warps each clip to its temporal-median
camera pose with shot-cut reset and sub-pixel static dead-band.
"""

from __future__ import annotations
from typing import Tuple

import cv2
import numpy as np


def _estimate_step_motion(
    g0: np.ndarray,
    g1: np.ndarray,
    max_shift: float = 36.0,
) -> Tuple[float, float, float, bool]:
    """Estimate global 2D `(dx, dy, scale_ratio)` mapping `g1 -> g0` (i.e. camera motion to cancel).

    Returns `(dx, dy, scale, ok)`. `ok=False` signals a shot cut / failed track.
    """
    h, w = g0.shape
    pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=160, qualityLevel=0.01, minDistance=8, blockSize=5)
    if pts0 is not None and len(pts0) >= 14:
        pts1, st, _ = cv2.calcOpticalFlowPyrLK(
            g0, g1, pts0, None,
            winSize=(15, 15), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        if pts1 is not None and st is not None:
            m = st.reshape(-1) == 1
            p0, p1 = pts0[m].reshape(-1, 2), pts1[m].reshape(-1, 2)
            if len(p0) >= 12:
                M, inl = cv2.estimateAffinePartial2D(
                    p1, p0, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=200, confidence=0.99
                )
                if M is not None and inl is not None and float(inl.mean()) >= 0.30:
                    scale = float(np.hypot(M[0, 0], M[0, 1]))
                    dx = float(M[0, 2] + (M[0, 0] - 1.0) * (w * 0.5) + M[0, 1] * (h * 0.5))
                    dy = float(M[1, 2] + M[1, 0] * (w * 0.5) + (M[1, 1] - 1.0) * (h * 0.5))
                    if abs(dx) <= max_shift and abs(dy) <= max_shift and 0.92 <= scale <= 1.08:
                        return dx, dy, scale, True

    # Fallback: Hanning-windowed phase correlation (pure 2D translation)
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(g1.astype(np.float32), g0.astype(np.float32), win)
    if resp >= 0.08 and abs(sx) <= max_shift and abs(sy) <= max_shift:
        return float(sx), float(sy), 1.0, True
    return 0.0, 0.0, 1.0, False


def stabilize_clip_frames(
    frames: np.ndarray,
    static_deadband_px: float = 1.25,
    max_cum_shift_frac: float = 0.14,
    allow_scale: bool = False,
    border_crop_px: int = 20,
) -> Tuple[np.ndarray, float]:
    """Cancel global 2D camera pan across RGB uint8 clip `[T, H, W, 3]`.

    Static/tripod clips whose mean per-step camera motion stays below `static_deadband_px`
    (px/frame at 16 fps) are returned bit-exact unmodified (zero resampling blur). When
    stabilization triggers, `border_crop_px` is trimmed from all sides after warping and
    smoothly resized back to `(W, H)` so sliding border-reflection artifacts never corrupt
    frozen ViT/Depth backbones. Shot cuts reset the cumulative anchor.

    Returns:
        `(stabilized_frames [T, H, W, 3] uint8, mean_cancelled_shift_px float)`
    """
    T, H, W, _ = frames.shape
    if T <= 1:
        return frames, 0.0

    # Downsample to ~140px for fast, noise-robust global ego-motion tracking
    ds = 2 if min(H, W) >= 220 else 1
    hs, ws = H // ds, W // ds
    grays = [
        cv2.resize(cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY), (ws, hs), interpolation=cv2.INTER_AREA)
        if ds > 1 else cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY)
        for t in range(T)
    ]

    # Accumulate per-segment cumulative transforms `(cx, cy, log_s)` relative to segment start
    cx = np.zeros(T, dtype=np.float32)
    cy = np.zeros(T, dtype=np.float32)
    ls = np.zeros(T, dtype=np.float32)
    seg_id = np.zeros(T, dtype=np.int32)
    cur_seg = 0
    step_mags = []
    for t in range(1, T):
        dx, dy, sc, ok = _estimate_step_motion(grays[t - 1], grays[t], max_shift=max(18.0, 0.16 * ws))
        if not ok:
            cur_seg += 1
            seg_id[t] = cur_seg
            continue
        seg_id[t] = cur_seg
        dx_f, dy_f = dx * ds, dy * ds
        step_mags.append(float(np.hypot(dx_f, dy_f)))
        cx[t] = cx[t - 1] + dx_f
        cy[t] = cy[t - 1] + dy_f
        ls[t] = ls[t - 1] + (np.log(sc) if allow_scale else 0.0)

    mean_mag = float(np.mean(step_mags)) if step_mags else 0.0
    # Static dead-band on per-step motion: leave tripod/static portraits bit-exact untouched!
    if mean_mag < static_deadband_px:
        return frames, 0.0

    # Center each shot segment at its temporal median pose to minimize max border excursion
    for s in range(cur_seg + 1):
        m = seg_id == s
        if m.sum() > 0:
            cx[m] -= np.median(cx[m])
            cy[m] -= np.median(cy[m])
            ls[m] -= np.median(ls[m])

    max_px = max_cum_shift_frac * min(H, W)
    cx = np.clip(cx, -max_px, max_px)
    cy = np.clip(cy, -max_px, max_px)
    sc_arr = np.exp(np.clip(ls, -0.08, 0.08))

    c = int(min(max(border_crop_px, 0), min(H, W) // 6))
    out = np.empty_like(frames)
    hw, hh = W * 0.5, H * 0.5
    for t in range(T):
        s = float(sc_arr[t])
        tx = float(cx[t])
        ty = float(cy[t])
        if abs(tx) < 0.25 and abs(ty) < 0.25 and abs(s - 1.0) < 0.002:
            warped = frames[t]
        else:
            M = np.array([
                [s, 0.0, tx + (1.0 - s) * hw],
                [0.0, s, ty + (1.0 - s) * hh],
            ], dtype=np.float32)
            warped = cv2.warpAffine(
                frames[t], M, (W, H),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        if c > 0:
            out[t] = cv2.resize(warped[c : H - c, c : W - c], (W, H), interpolation=cv2.INTER_LINEAR)
        else:
            out[t] = warped
    return out, mean_mag

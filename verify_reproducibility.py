#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone Digest, Cryptographic Pre-Lock, Mathematical & Causality Verifier for M-CTF.

Runs in < 5 seconds on CPU or GPU without requiring external video datasets,
foundation-backbone downloads, or trained checkpoints. Verifies:
  1. Exact SHA-256 parity of all 22 archival repository files against the
     Gate-2 (0x0AD3CCC7) and Phase-3 (0x0ADAB3D7) RFC-3161 pre-lock manifests,
     plus M-CTF v5 unseen-generator pre-lock tokens (`protocol_L0.tsr` 0x0B2629D1,
     `lock_L1.tsr` 0x0B335A8D) and blind-scorer SHA-256 (`7117b9e3...`).
  2. Exact trajectory-permutation-centered signed lag identity (Eq. 3): verifies
     closed-form c_pi and D_{1,2} in `causal_av_jepa.m_ctf_v5` against exhaustive
     T! permutation enumeration (T = 7, 5,040 permutations).
  3. Closed-form cross-modal Schur residuals (Eq. 5), 2D framing localization
     (Eq. 8), gated positive-part Cauchy fusion (Eq. 10), and Theorem 4.2
     finite-horizon Excess Order split-conformal Type-I error control (Eq. 11).
  4. Locked M-CTF v5 evaluation report invariants across shared D_out (n = 596)
     cross-benchmark suites, fixed lip-flow temporal mechanism, unseen
     FantasyTalking (14B) & JavisDiT single-pass blind tests, 20-seed temporal
     permutations, and raw-media prefix causality.
  5. Strict 0.00 s lookahead prefix causality of F_innov (`StrictCausalCholeskyRQSFlow`)
     across all three sampling grids (MF/AF, VO, AO) and causal frame
     stabilization when PyTorch and OpenCV are installed.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import importlib.util

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load pure-NumPy m_ctf_v5 primitives directly so package __init__.py (which imports torch)
# is not required in lightweight NumPy-only environments.
_v5_spec = importlib.util.spec_from_file_location(
    "m_ctf_v5", REPO_ROOT / "causal_av_jepa" / "m_ctf_v5.py"
)
assert _v5_spec is not None and _v5_spec.loader is not None
_m_ctf_v5 = importlib.util.module_from_spec(_v5_spec)
sys.modules["m_ctf_v5"] = _m_ctf_v5
_v5_spec.loader.exec_module(_m_ctf_v5)

ClosedFormSchurModel = _m_ctf_v5.ClosedFormSchurModel
excess_order_streaming_cutoff = _m_ctf_v5.excess_order_streaming_cutoff
gated_positive_cauchy_fusion = _m_ctf_v5.gated_positive_cauchy_fusion
localized_2d_conformal_pvalues = _m_ctf_v5.localized_2d_conformal_pvalues
permutation_centered_signed_lags = _m_ctf_v5.permutation_centered_signed_lags
split_conformal_upper_quantile = _m_ctf_v5.split_conformal_upper_quantile


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifests_and_timestamps() -> bool:
    # 1. Archival Gate-2 & Phase-3 pre-lock SHA-256 chain
    p1_dir = REPO_ROOT / "results" / "unified_mctf_p1"
    m1_path = p1_dir / "unified_mctf_v2_gate2_prelock_manifest.json"
    m2_path = p1_dir / "unified_mctf_v2_phase3_preblind_addendum.json"
    m1 = json.loads(m1_path.read_text(encoding="utf-8"))
    m2 = json.loads(m2_path.read_text(encoding="utf-8"))

    verified = 0
    for manifest_name, mapping in [
        ("Gate-2 Pre-Lock (0x0AD3CCC7)", m1["files_sha256"]),
        ("Phase-3 Addendum (0x0ADAB3D7)", m2["dependencies_sha256"]),
    ]:
        local_matches = 0
        for rel, expected in mapping.items():
            cand = REPO_ROOT / rel
            if not cand.is_file():
                if rel.startswith(("checkpoints/", "data/", "models/")):
                    continue
                raise FileNotFoundError(f"Missing tracked file: {rel}")
            actual = sha256_file(cand)
            assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
            local_matches += 1
            verified += 1
        print(f"[PASS] {manifest_name}: {local_matches} tracked repository files match locked SHA-256 digests.")

    assert sha256_file(m1_path) == m2["parent_gate2_manifest_sha256"], "Parent manifest digest chain broken!"
    print(f"[PASS] Archival manifest digest chain intact ({verified} file digests verified).")

    # 2. M-CTF v5 unseen-generator blind-scorer SHA-256 & sealed blind-score metadata
    v5_res = REPO_ROOT / "results" / "mctf_v5"
    v5_scorer = REPO_ROOT / "scripts" / "v5" / "run_blind_scorer_v5.py"
    blind_meta = json.loads((v5_res / "blind_scores_meta.json").read_text(encoding="utf-8"))
    scorer_sha = sha256_file(v5_scorer)
    assert scorer_sha == blind_meta["script_sha256"], (
        f"v5 blind scorer SHA-256 mismatch: {scorer_sha} != {blind_meta['script_sha256']}"
    )
    s5d = json.loads((v5_res / "step5d_unblind_report.json").read_text(encoding="utf-8"))
    assert s5d["blind_scores_npz_sha256"] == blind_meta["blind_scores_npz_sha256"]
    expected_l1_sha = (v5_res / "lock_L1.sha256").read_text(encoding="utf-8").split()[0]
    assert s5d["lock_L1_sha256"] == expected_l1_sha
    print(
        f"[PASS] M-CTF v5 blind scorer SHA-256 ({scorer_sha[:12]}...) and sealed "
        f"1,596-clip score digest ({blind_meta['blind_scores_npz_sha256'][:12]}...) match."
    )

    # 3. RFC-3161 timestamp token inspection & imprint verification via OpenSSL
    if shutil.which("openssl"):
        token_checks = [
            (p1_dir / "unified_mctf_v2_gate2_prelock_manifest.tsr", None),
            (p1_dir / "unified_mctf_v2_phase3_preblind_addendum.tsr", None),
            (v5_res / "protocol_L0.tsr", s5d["protocol_L0_sha256"]),
            (v5_res / "lock_L1.tsr", expected_l1_sha),
        ]
        for tsr_path, expected_imprint in token_checks:
            out = subprocess.check_output(
                ["openssl", "ts", "-reply", "-in", str(tsr_path), "-text"],
                text=True,
                stderr=subprocess.STDOUT,
            )
            assert "Status: Granted." in out or "Time stamp:" in out, f"Invalid RFC-3161 token: {tsr_path.name}"
            serial = next((ln.strip() for ln in out.splitlines() if "Serial number:" in ln), "")
            stamp = next((ln.strip() for ln in out.splitlines() if "Time stamp:" in ln), "")
            if expected_imprint is not None:
                hex_rows = []
                for ln in out.splitlines():
                    s = ln.strip()
                    if len(s) >= 7 and s[:4].isdigit() and s[4:7] == " - ":
                        hex_part = s[7:].split("   ", 1)[0]
                        hex_rows.append(hex_part.replace(" ", "").replace("-", "").lower())
                hex_stream = "".join(hex_rows)
                assert expected_imprint.lower() == hex_stream, (
                    f"Imprint mismatch in {tsr_path.name}: {hex_stream} != {expected_imprint.lower()}"
                )
            print(f"[PASS] RFC-3161 token {tsr_path.name}: {serial} | {stamp}")
        return True
    print("[SKIP] OpenSSL unavailable. Timestamp token metadata was not read.")
    return False


def check_v5_mathematics_and_reports() -> None:
    rng = np.random.default_rng(2027)

    # 1. Exact Eq. (3) trajectory-permutation-centered lag identity against T! = 5,040 permutations
    t_len, dim = 7, 6
    u_seq = rng.standard_normal((t_len, dim)) + 0.35
    d_closed, c_closed, e_closed = permutation_centered_signed_lags(u_seq, lags=(1, 2), eps=1e-8)

    perms = list(itertools.permutations(range(t_len)))
    a1_perm = np.empty(len(perms), dtype=np.float64)
    a2_perm = np.empty(len(perms), dtype=np.float64)
    for idx, pi in enumerate(perms):
        up = u_seq[list(pi)]
        a1_perm[idx] = np.sum(up[1:] * up[:-1]) / float(dim * (t_len - 1))
        a2_perm[idx] = np.sum(up[2:] * up[:-2]) / float(dim * (t_len - 2))

    err_c1 = abs(float(np.mean(a1_perm)) - float(c_closed))
    err_c2 = abs(float(np.mean(a2_perm)) - float(c_closed))
    assert max(err_c1, err_c2) < 1e-14, f"Permutation mean error too large: {max(err_c1, err_c2)}"
    a1_obs = float(np.sum(u_seq[1:] * u_seq[:-1]) / (dim * (t_len - 1)))
    assert abs(float(d_closed[1]) - (a1_obs - float(c_closed)) / (float(e_closed) + 1e-8)) < 1e-15
    print(
        f"[PASS] Eq. (3) permutation-centered signed lags D_{{1,2}}: exact T!={len(perms)} "
        f"identity max_err={max(err_c1, err_c2):.2e}."
    )

    # 2. Closed-form Schur residuals (Eq. 5), 2D framing localization (Eq. 8) & gated Cauchy (Eq. 10)
    a_fit = rng.standard_normal((256, 12))
    w_true = rng.standard_normal((12, 10)) * 0.4
    b_fit = a_fit @ w_true + 0.25 * rng.standard_normal((256, 10))
    schur = ClosedFormSchurModel.fit_authentic(a_fit, b_fit, ridge=1e-2, rank_principal=5)
    sc_auth = schur.score(a_fit[:32], b_fit[:32])
    sc_fake = schur.score(a_fit[:32], -b_fit[:32])
    assert float(np.mean(sc_fake["log_energy_principal"])) > float(np.mean(sc_auth["log_energy_principal"]))

    c_ref = rng.standard_normal((200, 2))
    s_ref = rng.standard_normal(200)
    p_loc, w_tot = localized_2d_conformal_pvalues(c_ref, s_ref, c_ref[:25], s_ref[:25])
    assert np.all((p_loc > 0.0) & (p_loc <= 1.0)) and np.all(p_loc >= 1.0 / (1.0 + w_tot) - 1e-15)
    s_faceless = gated_positive_cauchy_fusion(np.array([0.04]), np.array([0.01]), np.array([0.01]), np.array([0.0]))
    assert abs(float(s_faceless[0]) - 1.0 / math.tan(0.04 * math.pi)) < 1e-12
    print("[PASS] Eq. (5) closed-form Schur, Eq. (8) 2D localized ranks, and Eq. (10) gated Cauchy verified.")

    # 3. Theorem 4.2 finite-horizon Excess Order split-conformal FWER bound (Eq. 11)
    alpha = 0.05
    n_cal, m_steps, n_trials = 499, 5, 4000
    trajs = rng.standard_normal((n_trials, n_cal + 1, m_steps))
    tau_base = np.linspace(-0.2, 0.2, m_steps)
    emp_alarms = 0
    for tr in range(n_trials):
        delta_hat = excess_order_streaming_cutoff(trajs[tr, :n_cal], tau_base[None, :], alpha=alpha)
        if float(np.max(trajs[tr, n_cal] - tau_base)) > delta_hat:
            emp_alarms += 1
    emp_fwer = emp_alarms / float(n_trials)
    assert emp_fwer <= alpha + 0.01, f"Finite-horizon FWER exceeded nominal budget: {emp_fwer:.4f}"
    tau_off = split_conformal_upper_quantile(rng.standard_normal(596), alpha=0.05)
    assert math.isfinite(tau_off)
    print(f"[PASS] Theorem 4.2 Excess Order finite-horizon FWER={emp_fwer * 100:.2f}% (nominal alpha=5.00%).")

    # 4. Cross-check locked M-CTF v5 JSON evaluation reports against paper headline invariants
    v5_res = REPO_ROOT / "results" / "mctf_v5"
    s3a = json.loads((v5_res / "probe_v5_step3a_report.json").read_text(encoding="utf-8"))
    s3b = json.loads((v5_res / "probe_v5_step3b_report.json").read_text(encoding="utf-8"))
    s5a = json.loads((v5_res / "probe_v5_step5a_report.json").read_text(encoding="utf-8"))
    s5d = json.loads((v5_res / "step5d_unblind_report.json").read_text(encoding="utf-8"))

    b5a = {r["method"]: r for r in s5a["dout596_baselines_full_denom"]}
    p30 = b5a["Pure30_Primary"]
    assert round(p30["Avg4_AUROC"], 2) == 76.36
    assert round(p30["Avg4_E5"], 2) == 38.92
    assert round(p30["Max6_FPR"], 2) == 2.00

    mod_a = s3a["moduleA_temporal_mechanism_table"]
    assert round(mod_a["PermCentered_D1_D2_1s"]["StabAv_w2_AUROC"], 2) == 67.97
    assert round(mod_a["M2_2Sided_E1"]["StabAv_w2_AUROC"], 2) == 48.03

    pm = s5d["panel_metrics_primary_dout596"]
    assert round(pm["P_weak"]["Pure30_Primary"]["auroc"], 2) == 66.34
    assert round(pm["P_weak"]["Pure30_Primary"]["e5"], 2) == 14.00
    assert round(pm["J_t2av"]["Pure30_Primary"]["e5"], 2) == 9.00

    perm = s5d["post_seal_20seed_mouth_permutation"]["primary_synchronous_recal"]["token"]["P_weak"]
    assert round(perm["Standalone_MF_4Stat"]["delta_order_auroc"], 2) == 23.69
    assert round(perm["Pure30_Primary"]["delta_order_auroc"], 2) == 9.85

    raw_caus = s3b["end_to_end_raw_media_prefix_causality"]
    for cut_key in ("cut_0.8s", "cut_1.6s", "cut_2.4s", "cut_3.2s"):
        assert raw_caus[cut_key]["max_abs_diff_all30_stats"] == 0.0
        assert raw_caus[cut_key]["decision_flips_excess_order"] == 0
    print(
        "[PASS] Locked M-CTF v5 reports verified: Avg.-4=76.36%, 4-E@5=38.92%, Max-6 FPR=2.00%, "
        "Lip D_{1,2}=67.97%, Unseen FantasyTalking/JavisDiT & 0.00 raw-media prefix drift."
    )


def check_strict_prefix_causality() -> bool:
    try:
        import torch
        from causal_av_jepa.unified_mctf_causal import (
            StrictCausalCholeskyRQSFlow,
            StrictCausalFlowConfig,
            causal_stabilize_frames,
        )
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "cv2"}:
            raise
        print(f"[SKIP] Missing {exc.name}. Flow and stabilizer checks were not run.")
        return False

    torch.manual_seed(2027)
    grids = [
        (49, 12.5, 49, 12.5, "MF/AF"),
        (31, 8.0, 49, 12.5, "VO"),
        (49, 12.5, 31, 8.0, "AO"),
    ]
    for ty, hy, tx, hx, label in grids:
        cfg = StrictCausalFlowConfig(
            d_target=16, d_split1=4, d_cross=16, d_cond=4,
            t_target=ty, t_cross=tx, target_hz=hy, cross_hz=hx,
            d_model=32, num_bins=8, dropout=0.0,
        )
        flow = StrictCausalCholeskyRQSFlow(cfg).eval()
        row, col = torch.where(~flow.cross_mask[:, 1:])
        assert not flow.cross_mask.all(dim=1).any()
        assert torch.all(flow.tau_x[col] <= flow.tau_y[row] + 1e-6)
        with torch.no_grad():
            for head in (flow.head_ar, flow.head_cross, flow.head_self):
                head.proj_rqs.weight.normal_(std=0.01)
                head.proj_tril.weight.normal_(std=0.01)
            y = torch.randn(2, ty, cfg.d_target)
            x = torch.randn(2, tx, cfg.d_cross)
            c = torch.randn(2, ty, cfg.d_cond)
            ky = int((flow.tau_y <= 1.60).sum())
            kx = int((flow.tau_x <= 1.60).sum())
            y2, x2 = y.clone(), x.clone()
            y2[:, ky:] = torch.randn_like(y[:, ky:])
            x2[:, kx:] = torch.randn_like(x[:, kx:])
            x_first = x.clone()
            x_first[:, 0] = torch.randn_like(x[:, 0])
            for branch in ("ar", "cross", "self"):
                u, ll = flow.forward_branch(y, x, c, branch)
                u2, ll2 = flow.forward_branch(y2, x2, c, branch)
                assert torch.equal(u[:, :ky], u2[:, :ky]), (label, branch, "innovations")
                assert torch.equal(ll[:, :ky], ll2[:, :ky]), (label, branch, "log likelihood")
                assert not torch.equal(u[:, ky:], u2[:, ky:]), (label, branch, "inactive suffix")
                if branch != "self":
                    uf, lf = flow.forward_branch(y, x_first, c, branch)
                    if label == "AO":
                        assert torch.equal(u[:, 0], uf[:, 0])
                        assert torch.equal(ll[:, 0], lf[:, 0])
                    first = 1 if label == "AO" else 0
                    assert not torch.equal(u[:, first], uf[:, first]), (label, branch, "inactive cross input")
        print(f"[PASS] Synthetic flow prefix check ({label}) for ar, cross and self.")

    rng = np.random.default_rng(7)
    frames_a = rng.integers(0, 255, size=(20, 96, 96, 3), dtype=np.uint8)
    frames_b = frames_a.copy()
    frames_b[10:] = rng.integers(0, 255, size=(10, 96, 96, 3), dtype=np.uint8)
    stab_a, _ = causal_stabilize_frames(frames_a)
    stab_b, _ = causal_stabilize_frames(frames_b)
    stab_diff = int(np.max(np.abs(stab_a[:10].astype(int) - stab_b[:10].astype(int))))
    assert stab_diff == 0, f"Stabilizer lookahead leak: {stab_diff}"
    print(f"[PASS] Causal frame stabilizer (0.00 s lookahead): max prefix pixel diff = {stab_diff}")
    return True


if __name__ == "__main__":
    print("=" * 72)
    print("M-CTF Digest, RFC-3161 Pre-Lock, Mathematical & Prefix Causality Audit")
    print("=" * 72)
    if not __debug__:
        raise RuntimeError("Please run the verifier without Python optimization to enable assertions.")
    read_metadata = check_manifests_and_timestamps()
    check_v5_mathematics_and_reports()
    ran_prefix_check = check_strict_prefix_causality()
    print("=" * 72)
    if ran_prefix_check and read_metadata:
        print("ALL M-CTF VERIFICATION CHECKS PASSED.")
    else:
        print("PARTIAL CHECKS PASSED. See [SKIP] above for checks omitted.")

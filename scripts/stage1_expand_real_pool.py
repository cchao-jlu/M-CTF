#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M-CTF Stage 1 Step 1 (`stage1_expand_real_pool.py`):
Builds the verified, byte-hash & YouTube-ID deduplicated `MCTF-Real-25k` pure-real
multi-source training/calibration corpus (`0` synthetic clips, ZERO overlap with ANY
dev, test, or pre-locked blind suite!):

  1. Builds Forbidden Exclusion Registry from ALL 14 held-out test & blind suites
     (exact filenames, 11-char YouTube IDs, and `(size, sha256_64k)` byte fingerprints).
  2. Collects verified existing non-test local real clips (~11,200 clips across
     VGGSound [excl. vgg400], HarmonySet, TalkVid1-4 [excl. tv_test300],
     TightCrop-MultiCRF, LAV-DF-exp [excl. lavdf_videos], GreatestHits).
  3. Pulls fresh disjoint clips IN PARALLEL from:
     - ModelScope `MengxueBoBo/MVAD` (`~100 MB/s` via `RemoteRangeZipIO`):
         +4,300 VGGSound, +3,000 HarmonySet, +1,500 TalkVid3, +1,500 TalkVid4
     - HF-Mirror `saeed-5959/celebv_hq_head_talking` (32 workers, 1 clip per unique YT-ID!):
         +4,500 wild multilingual handheld YouTube CelebV-HQ talking heads
  4. Saves `data/mctf_stage1_real_pool/real_pool_manifest.json` (~25,500 unique real clips)
     and `exclusion_audit.json`, with deterministic YT-ID/source-disjoint splits:
     `N_fit (76%) / N_val (8%) / N_std (8%) / N_conf (8%)` + nested `5k / 10k / full` scaling tags.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import h5py
import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_and_prepare_mvp import RemoteRangeZipIO, make_session
from scripts.run_r2_step2_complete_suite import make_direct_fast_session

MS_API = "https://www.modelscope.cn/api/v1/datasets/MengxueBoBo/MVAD/repo?Revision=master&FilePath="
OUT_ROOT = ROOT / "data/mctf_stage1_real_pool"
YTID_RE = re.compile(r"([A-Za-z0-9_-]{11})")


def fast_fingerprint(path: Path) -> Tuple[int, str]:
    """Deterministic `(file_size, sha256_first_64k)` byte fingerprint (<0.1ms/file)."""
    st = path.stat()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(65536))
    return (int(st.st_size), h.hexdigest()[:24])


def extract_ytid(name: str) -> Optional[str]:
    """Extract canonical 11-char YouTube ID from CelebV-HQ / MAVOS / VGGSound style names."""
    stem = Path(name).stem
    # MAVOS style: `arabic__real__8tD-YwT4oAg_86_1`
    if "__" in stem:
        tail = stem.split("__")[-1]
        if len(tail) >= 11:
            cand = tail[:11]
            if re.fullmatch(r"[A-Za-z0-9_-]{11}", cand):
                return cand
    # CelebV-HQ / VGGSound style: `-8ajIeIeJpY_0` or `abcDEF12345_000030`
    if "_" in stem:
        head = stem.split("_")[0]
        if len(head) == 11 and re.fullmatch(r"[A-Za-z0-9_-]{11}", head):
            return head
    if len(stem) == 11 and re.fullmatch(r"[A-Za-z0-9_-]{11}", stem):
        return stem
    return None


def probe_valid_av(path: str, min_dur: float = 1.5) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) < 16_000:
        return False
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json", path],
            stderr=subprocess.DEVNULL, timeout=8,
        ).decode()
        info = json.loads(out)
        streams = {s.get("codec_type") for s in info.get("streams", [])}
        dur = float((info.get("format") or {}).get("duration", 0.0) or 0.0)
        return ("video" in streams) and ("audio" in streams) and (dur >= min_dur)
    except Exception:
        return False


def build_forbidden_registry() -> Dict[str, Set]:
    """Scan ALL 14 held-out dev/test/blind suites + locked `tv_test300` + `vgg400`."""
    forb_paths: Set[str] = set()
    forb_names: Set[str] = set()
    forb_ytids: Set[str] = set()
    forb_fps: Set[Tuple[int, str]] = set()

    def _add_file(p: Path):
        if not p.exists() or not p.is_file():
            return
        forb_paths.add(str(p.resolve()))
        if not re.match(r"^(clip_|exp_|spk_)\d+", p.name):
            forb_names.add(p.name)
        yt = extract_ytid(p.name)
        if yt:
            forb_ytids.add(yt)
        try:
            forb_fps.add(fast_fingerprint(p))
        except Exception:
            pass

    # 1. Exact locked `tv_test300` and `vgg400` (`vg_dev + vg_cal`)
    feat_dir = ROOT / "features"
    dc = torch.load(feat_dir / "p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    splits = dc["splits"]
    with h5py.File(feat_dir / "train_real.h5", "r") as f:
        r1_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        n_r1 = len(r1_paths)
    vg_hold = np.concatenate([splits["vg_dev"], splits["vg_cal"]])
    for i in vg_hold:
        _add_file(Path(r1_paths[int(i)]))

    with h5py.File(feat_dir / "train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        p2_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        n_hm = int((sp2 == "HarmonySet").sum())
        tv_all = [p2_paths[i] for i in np.where(sp2 == "TalkVid")[0]]
    for off in splits["tv_test_locked_offset"]:
        _add_file(Path(tv_all[int(off) - (n_r1 + n_hm)]))

    # 2. All held-out test, cross-bench, CFG-sweep, and pre-locked blind directories!
    forb_dirs = [
        "data/test_mvad",
        "data/cross_unseen2026",
        "data/lavdf_videos",
        "data/untouched_fakeavceleb",
        "data/mavos_dd_1000",
        "data/lipsynca_blind_700",
        "data/dfdc_blind_600",
        "data/homol_avatar_blind_600",
        "data/homol_avatar_blind_600_codec_matched",
        "data/open_t2av_blind_600",
        "data/v3_sameid_audiodriven_blind300",
        "data/v3_unseen_t2av2026_blind300",
        "data/v3_stage2b_ditto_cfg_sweep",
        "data/v3_stage2b_sonic_cfg_sweep",
        "data/probe_v3_stage0_wan22_cfg",
    ]
    for rel in forb_dirs:
        d = ROOT / rel
        if not d.exists():
            continue
        for p in d.rglob("*.mp4"):
            _add_file(p)
        # Also parse manifests for original source YT IDs
        for mj in d.glob("*.json"):
            try:
                txt = mj.read_text(encoding="utf-8", errors="ignore")
                for m in re.findall(r"([A-Za-z0-9_-]{11})_\d+", txt):
                    forb_ytids.add(m)
            except Exception:
                pass

    print(
        f"[Forbidden Registry] paths={len(forb_paths)}, names={len(forb_names)}, "
        f"ytids={len(forb_ytids)}, byte_fps={len(forb_fps)}",
        flush=True,
    )
    return {"paths": forb_paths, "names": forb_names, "ytids": forb_ytids, "fps": forb_fps}


def pull_mvad_zip_disjoint(
    rel_zip: str,
    source_tag: str,
    out_dir: Path,
    target_n: int,
    forb: Dict[str, Set],
    seen_fps: Set[Tuple[int, str]],
    seed: int,
    conns: int = 20,
) -> List[Dict]:
    """Pull `target_n` fresh disjoint real mp4 clips from ModelScope MVAD zip at ~100 MB/s."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reuse already-pulled valid clips in out_dir
    existing = sorted(p for p in out_dir.glob("*.mp4") if p.stat().st_size > 16_000)
    kept: List[Dict] = []
    for p in existing:
        fp = fast_fingerprint(p)
        yt = extract_ytid(p.name)
        if fp in forb["fps"] or (yt and yt in forb["ytids"]):
            continue
        seen_fps.add(fp)
        kept.append({"path": str(p), "source": source_tag, "ytid": yt or p.stem})
    if len(kept) >= target_n:
        print(f"  [MVAD CacheHit] {source_tag}: {len(kept)} clips ready in {out_dir.name}", flush=True)
        return kept[:target_n]

    need = target_n - len(kept)
    t0 = time.time()
    sess = make_session(use_turbo=False)
    rio = RemoteRangeZipIO(sess, MS_API + rel_zip, tail_cache_mb=24)
    final_url = rio.final_url
    zf = zipfile.ZipFile(io.BufferedReader(rio, buffer_size=256 * 1024))

    # Filter zip candidates by name & YT-ID before fetching a single byte
    existing_names = {p.name for p in existing}
    cands = []
    for info in zf.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".mp4") or info.filename.startswith("__MACOSX"):
            continue
        if info.file_size < 20_000 or info.file_size > 40_000_000:
            continue
        bn = Path(info.filename).name
        yt = extract_ytid(bn)
        if bn in forb["names"] or (yt and yt in forb["ytids"]):
            continue
        safe_fn = f"{source_tag}__{bn}"
        if safe_fn in existing_names:
            continue
        cands.append((info, safe_fn, yt))

    rng = random.Random(seed)
    rng.shuffle(cands)
    # Oversample by 1.35x to absorb any byte-hash collisions with renamed legacy clips
    picks = cands[: int(need * 1.35) + 100]
    print(f"  [MVAD Pull] {source_tag} ({rel_zip}): candidates={len(cands)}, fetching up to {need}...", flush=True)

    # Read local header + compressed payload via parallel HTTP Range requests
    def _fetch_one(item):
        info, safe_fn, yt = item
        dst = out_dir / safe_fn
        try:
            # Read 30-byte local header + filename/extra + compressed payload in ONE Range request!
            # Local header overhead <= 512 bytes typically
            hdr_end = min(rio.size - 1, info.header_offset + 512 + info.compress_size)
            r = sess.get(final_url, headers={"Range": f"bytes={info.header_offset}-{hdr_end}"}, timeout=25)
            r.raise_for_status()
            buf = r.content
            if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
                return None
            fn_len = int.from_bytes(buf[26:28], "little")
            ex_len = int.from_bytes(buf[28:30], "little")
            data_off = 30 + fn_len + ex_len
            comp = buf[data_off : data_off + info.compress_size]
            if len(comp) < info.compress_size:
                # Re-fetch exact range if extra field was unusually large
                r2 = sess.get(
                    final_url,
                    headers={"Range": f"bytes={info.header_offset + data_off}-{info.header_offset + data_off + info.compress_size - 1}"},
                    timeout=25,
                )
                r2.raise_for_status()
                comp = r2.content
            if info.compress_type == zipfile.ZIP_STORED:
                raw = comp
            elif info.compress_type == zipfile.ZIP_DEFLATED:
                import zlib
                raw = zlib.decompress(comp, -zlib.MAX_WBITS)
            else:
                return None
            if len(raw) < 16_000:
                return None
            fp = (len(raw), hashlib.sha256(raw[:65536]).hexdigest()[:24])
            if fp in forb["fps"] or fp in seen_fps:
                return None
            dst.write_bytes(raw)
            return {"path": str(dst), "source": source_tag, "ytid": yt or dst.stem, "fp": fp, "bytes": len(raw)}
        except Exception:
            return None

    tot_bytes = 0
    with ThreadPoolExecutor(max_workers=conns) as pool:
        # Submit in chunks so we stop immediately once we reach `target_n`
        chunk_sz = 200
        for s0 in range(0, len(picks), chunk_sz):
            if len(kept) >= target_n:
                break
            futs = [pool.submit(_fetch_one, it) for it in picks[s0 : s0 + chunk_sz]]
            for fut in as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                fp = res.pop("fp")
                b = res.pop("bytes")
                if fp in seen_fps or fp in forb["fps"]:
                    try:
                        os.remove(res["path"])
                    except Exception:
                        pass
                    continue
                seen_fps.add(fp)
                kept.append(res)
                tot_bytes += b
                if len(kept) >= target_n:
                    break
            if len(kept) % 1000 < chunk_sz or len(kept) >= target_n:
                dt = max(time.time() - t0, 0.1)
                print(f"    [{source_tag}] {len(kept)}/{target_n} ({tot_bytes/1e6:.0f} MB @ {tot_bytes/1e6/dt:.1f} MB/s)", flush=True)

    dt = max(time.time() - t0, 0.1)
    print(f"  [MVAD Done] {source_tag}: {len(kept)}/{target_n} clips ({tot_bytes/1e6:.1f} MB in {dt:.1f}s)", flush=True)
    return kept[:target_n]


def pull_celebvhq_disjoint(
    out_dir: Path,
    target_n: int,
    forb: Dict[str, Set],
    seen_fps: Set[Tuple[int, str]],
    seed: int = 202799,
    conns: int = 28,
) -> List[Dict]:
    """Pull `target_n` wild multilingual handheld YouTube CelebV-HQ talking clips
    (STRICTLY 1 clip per unique 11-char YouTube ID, ZERO overlap with any blind/eval suite!).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in out_dir.glob("*.mp4") if p.stat().st_size > 16_000)
    kept: List[Dict] = []
    used_ytids: Set[str] = set()
    for p in existing:
        yt = extract_ytid(p.name)
        fp = fast_fingerprint(p)
        if fp in forb["fps"] or (yt and yt in forb["ytids"]):
            continue
        if yt and yt in used_ytids:
            continue
        if yt:
            used_ytids.add(yt)
        seen_fps.add(fp)
        kept.append({"path": str(p), "source": "CelebVHQ_Wild", "ytid": yt or p.stem})

    if len(kept) >= target_n:
        print(f"  [CelebV-HQ CacheHit] {len(kept)} unique-YT-ID clips ready!", flush=True)
        return kept[:target_n]

    sess = make_direct_fast_session(conns=conns)
    d = None
    for att in range(5):
        try:
            r_api = sess.get("https://hf-mirror.com/api/datasets/saeed-5959/celebv_hq_head_talking", timeout=60)
            r_api.raise_for_status()
            d = r_api.json()
            break
        except Exception as e:
            print(f"  [CelebV-HQ API retry {att+1}/5] {e}", flush=True)
            time.sleep(3)
    assert d is not None, "Failed to list saeed-5959/celebv_hq_head_talking"
    all_mp4s = [s["rfilename"] for s in d.get("siblings", []) if s["rfilename"].endswith(".mp4")]

    # Group by unique 11-char YouTube ID, exclude ALL forbidden YT IDs, pick 1 clip per YT ID!
    rng = random.Random(seed)
    rng.shuffle(all_mp4s)
    cands = []
    seen_cand_yt = set(used_ytids)
    for rel in all_mp4s:
        bn = Path(rel).name
        yt = extract_ytid(bn)
        if not yt or yt in forb["ytids"] or yt in seen_cand_yt:
            continue
        seen_cand_yt.add(yt)
        cands.append((rel, bn, yt))

    print(f"  [CelebV-HQ Pull] unique disjoint YT-IDs available={len(cands)}, fetching {target_n - len(kept)} more...", flush=True)
    t0 = time.time()
    tot_bytes = 0

    def _dl_one(item):
        rel, bn, yt = item
        dst = out_dir / bn
        u = f"https://hf-mirror.com/datasets/saeed-5959/celebv_hq_head_talking/resolve/main/{rel}"
        for attempt in range(2):
            try:
                r = sess.get(u, timeout=25)
                if r.status_code != 200 or len(r.content) < 20_000:
                    continue
                raw = r.content
                fp = (len(raw), hashlib.sha256(raw[:65536]).hexdigest()[:24])
                if fp in forb["fps"] or fp in seen_fps:
                    return None
                dst.write_bytes(raw)
                if not probe_valid_av(str(dst), min_dur=1.5):
                    dst.unlink(missing_ok=True)
                    return None
                return {"path": str(dst), "source": "CelebVHQ_Wild", "ytid": yt, "fp": fp, "bytes": len(raw)}
            except Exception:
                continue
        return None

    with ThreadPoolExecutor(max_workers=conns) as pool:
        chunk_sz = 120
        for s0 in range(0, len(cands), chunk_sz):
            if len(kept) >= target_n:
                break
            futs = [pool.submit(_dl_one, it) for it in cands[s0 : s0 + chunk_sz]]
            for fut in as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                fp = res.pop("fp")
                b = res.pop("bytes")
                if fp in seen_fps or res["ytid"] in used_ytids:
                    try:
                        os.remove(res["path"])
                    except Exception:
                        pass
                    continue
                seen_fps.add(fp)
                used_ytids.add(res["ytid"])
                kept.append(res)
                tot_bytes += b
                if len(kept) >= target_n:
                    break
            dt = max(time.time() - t0, 0.1)
            if (len(kept) % 500 < chunk_sz) or len(kept) >= target_n:
                print(f"    [CelebVHQ_Wild] {len(kept)}/{target_n} ({tot_bytes/1e6:.0f} MB, {len(kept)/dt:.1f} clips/s)", flush=True)

    print(f"  [CelebV-HQ Done] {len(kept)}/{target_n} unique-YT-ID clips in {time.time() - t0:.1f}s", flush=True)
    return kept[:target_n]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--assemble-only", action="store_true", help="Assemble verified manifest from all downloaded + local real pools without new downloads")
    args = ap.parse_args()

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=== [Stage 1 Data Expansion] Step 1: Building Zero-Leakage Forbidden Registry ===", flush=True)
    forb = build_forbidden_registry()

    print("\n=== Step 2: Auditing Existing Non-Test Local Real Pools ===", flush=True)
    seen_fps: Set[Tuple[int, str]] = set()
    items: List[Dict] = []

    local_specs = [
        ("VGGSound", ROOT / "data/train_real/vggsound"),
        ("VGGSound", ROOT / "data/exp_vggsound_1500"),
        ("HarmonySet", ROOT / "data/train_real_phase2/HarmonySet"),
        ("HarmonySet", ROOT / "data/exp_harmonyset_1500"),
        ("TalkVid", ROOT / "data/train_real_phase2/TalkVid1"),
        ("TalkVid", ROOT / "data/train_real_phase2/TalkVid2"),
        ("TalkVid", ROOT / "data/exp_talkvid3_750"),
        ("TalkVid", ROOT / "data/exp_talkvid4_750"),
        ("TalkVid", ROOT / "data/v2_tv3_r1_extra_230"),
        ("TalkVid", ROOT / "data/v2_tv4_r1_extra_230"),
        ("TalkVid_TightCrop", ROOT / "data/v2_tv_tightcrop_multicrf"),
        ("LAVDF_Real", ROOT / "data/exp_lavdf_371"),
        ("GreatestHits", ROOT / "data/train_real/greatest_hits"),
    ]
    if args.assemble_only:
        local_specs.extend([
            ("VGGSound", OUT_ROOT / "mvad_vggsound_extra"),
            ("HarmonySet", OUT_ROOT / "mvad_harmonyset_extra"),
            ("TalkVid", OUT_ROOT / "mvad_talkvid1_extra"),
            ("TalkVid", OUT_ROOT / "mvad_talkvid2_extra"),
            ("TalkVid", OUT_ROOT / "mvad_talkvid3_extra"),
            ("TalkVid", OUT_ROOT / "mvad_talkvid4_extra"),
            ("CelebVHQ_Wild", OUT_ROOT / "celebvhq_wild_4500"),
        ])
    for src, d in local_specs:
        if not d.exists():
            continue
        cnt = 0
        for p in sorted(d.glob("*.mp4")):
            rp = str(p.resolve())
            yt = extract_ytid(p.name)
            if rp in forb["paths"] or p.name in forb["names"] or (yt and yt in forb["ytids"]):
                continue
            try:
                if p.stat().st_size < 16_000:
                    continue
                fp = fast_fingerprint(p)
            except Exception:
                continue
            if fp in forb["fps"] or fp in seen_fps:
                continue
            seen_fps.add(fp)
            items.append({"path": str(p), "source": src, "ytid": yt or f"{src}_{p.stem}"})
            cnt += 1
        print(f"  [Local] {src:18s} ({d.name:28s}): +{cnt:4d} clean disjoint clips", flush=True)

    print(f"Total clean local real clips: {len(items)}", flush=True)

    # Step 3 & 4: Pull MVAD (~100 MB/s) AND CelebV-HQ (~3-4 clips/s) CONCURRENTLY (unless --assemble-only)
    added = 0
    if not args.assemble_only:
        print("\n=== Step 3: Parallel High-Speed Expansion (MVAD +10,300 & Wild CelebV-HQ +2,500) ===", flush=True)
        mvad_specs = [
            ("train/real_real/VGGSound/VGGSound.zip", "VGGSound", OUT_ROOT / "mvad_vggsound_extra", 4300, 202791),
            ("train/real_real/HarmonySet/HarmonySet.zip", "HarmonySet", OUT_ROOT / "mvad_harmonyset_extra", 3000, 202792),
            ("train/real_real/talkvid/talkvid3.zip", "TalkVid", OUT_ROOT / "mvad_talkvid3_extra", 2000, 202793),
            ("train/real_real/talkvid/talkvid4.zip", "TalkVid", OUT_ROOT / "mvad_talkvid4_extra", 2000, 202794),
        ]

        def _run_mvad_all():
            out_m = []
            local_fps = set(seen_fps)
            for rel_z, stag, odir, tn, sd in mvad_specs:
                out_m.extend(pull_mvad_zip_disjoint(rel_z, stag, odir, tn, forb, local_fps, seed=sd, conns=20))
            return out_m

        def _run_celebv():
            return pull_celebvhq_disjoint(OUT_ROOT / "celebvhq_wild_4500", 2500, forb, set(seen_fps), seed=202799, conns=24)

        with ThreadPoolExecutor(max_workers=2) as top_pool:
            fut_mvad = top_pool.submit(_run_mvad_all)
            fut_celebv = top_pool.submit(_run_celebv)
            mvad_new = fut_mvad.result()
            celebv_new = fut_celebv.result()

        for rec in mvad_new + celebv_new:
            p = Path(rec["path"])
            if not p.exists():
                continue
            fp = fast_fingerprint(p)
            if fp in forb["fps"] or fp in seen_fps:
                continue
            seen_fps.add(fp)
            items.append(rec)
            added += 1

    # Deterministic group-disjoint split per source (`76% fit / 8% val / 8% std / 8% conf`)
    by_src: Dict[str, List[Dict]] = {}
    for it in items:
        by_src.setdefault(it["source"], []).append(it)

    rng = np.random.default_rng(2027100)
    final_items: List[Dict] = []
    counts_summary: Dict[str, Dict[str, int]] = {}
    for src, lst in sorted(by_src.items()):
        # Group by ytid so identical YouTube video never spans fit & val/std/conf!
        groups: Dict[str, List[Dict]] = {}
        for it in lst:
            groups.setdefault(it["ytid"], []).append(it)
        gkeys = sorted(groups.keys())
        perm = rng.permutation(len(gkeys))
        n_g = len(gkeys)
        n_val = max(15, int(round(0.08 * n_g)))
        n_std = max(15, int(round(0.08 * n_g)))
        n_cnf = max(15, int(round(0.08 * n_g)))
        c_sp = {"fit": 0, "val": 0, "std": 0, "conf": 0}
        for rank, gi in enumerate(perm):
            if rank < n_val:
                sp = "val"
            elif rank < n_val + n_std:
                sp = "std"
            elif rank < n_val + n_std + n_cnf:
                sp = "conf"
            else:
                sp = "fit"
            for it in groups[gkeys[gi]]:
                rec = dict(it)
                rec["split"] = sp
                final_items.append(rec)
                c_sp[sp] += 1
        counts_summary[src] = c_sp

    # Assign nested scaling-law ranks strictly inside `fit` (`5k`, `10k`, `full`) stratified across sources
    fit_idx = [i for i, x in enumerate(final_items) if x["split"] == "fit"]
    fit_perm = rng.permutation(fit_idx)
    for rank, idx in enumerate(fit_perm):
        final_items[idx]["fit_scale_rank"] = int(rank)

    manifest_p = OUT_ROOT / "real_pool_manifest.json"
    audit_p = OUT_ROOT / "exclusion_audit.json"
    manifest_p.write_text(json.dumps(final_items, indent=2), encoding="utf-8")
    audit_p.write_text(json.dumps({
        "total_real_clips": len(final_items),
        "new_clips_added": added,
        "counts_by_source_and_split": counts_summary,
        "forbidden_paths_checked": len(forb["paths"]),
        "forbidden_ytids_checked": len(forb["ytids"]),
        "forbidden_byte_fps_checked": len(forb["fps"]),
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")

    print("\n" + "=" * 90, flush=True)
    print(f"MCTF-Real-25k READY! Total={len(final_items)} pure real clips (+{added} fresh) in {time.time() - t0:.1f}s", flush=True)
    for src, c_sp in counts_summary.items():
        print(f"  {src:20s}: total={sum(c_sp.values()):5d} | fit={c_sp['fit']:5d} val={c_sp['val']:4d} std={c_sp['std']:4d} conf={c_sp['conf']:4d}", flush=True)
    print(f"[SAVED] {manifest_p}", flush=True)


if __name__ == "__main__":
    main()

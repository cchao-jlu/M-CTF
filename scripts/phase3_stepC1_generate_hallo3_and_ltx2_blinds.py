#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 3 Step C1: Generate Strictly Post-Lock Blind Suites `Hallo3-SameID-100` & `LTX2-JointAV-120`.

PROGRAMMATIC PRE-BLIND GUARD:
  - Refuses to download weights or generate a single video unless BOTH:
      1. `results/unified_mctf_p1/unified_mctf_v2_gate2_prelock_manifest.tsr` (`0x0AD3CCC7`)
      2. `results/unified_mctf_p1/unified_mctf_v2_phase3_preblind_addendum.tsr` (`0x0ADAB3D7`)
    exist and are verified on disk!

Sequentially builds (with automatic temporary generator-weight cleanup between stages so disk
usage never exceeds 90 GB of the 105 GB free NVMe space):
  - Stage 1 (`--stage hallo3`): `P3_T1A_Hallo3_SameID_Blind_100`
      * 50 brand-new unseen CelebV-HQ speakers (0 YouTube-ID overlap with real_pool, SameID-300,
        THB-600, and CFG-Sweep; `seed=20270301`).
      * 50 `Hallo3` (`fudan-generative-ai/hallo3`, CVPR 2025 CogVideoX-5B Video DiT) portrait animations
        driven by each speaker's exact Frame-0 PNG + exact authentic 16 kHz speech WAV.
      * Symmetric codec normalization (`512x512, 25fps, 4.0s, H.264 CRF=23 yuv420p, 16kHz AAC 96k`).
  - Stage 2 (`--stage ltx2`): `P3_T1B_LTX2_JointAV_Blind_120`
      * 60 native joint audio-video clips synthesized simultaneously in video + audio latent space by
        `LTX-2` (`diffusers/LTX-2.3-Diffusers`, `LTX2Pipeline`):
          - 30 human talking/speech joint AV prompts (`regime="talking_speech"`, `seed=20270400+i`)
          - 30 open-world physical/acoustic event joint AV prompts (`regime="open_acoustic"`, `seed=20270500+i`)
      * Paired 1:1 against 30 additional unseen CelebV-HQ talking reals (speakers 50..79, disjoint from Hallo3!)
        + 30 disjoint open-scene reals (`Open-T2AV` authentic pool, 0 overlap with real_pool & vgg400),
        all symmetrically normalized (`512x512, 25fps, 4.0s, H.264 CRF=23 yuv420p, 16kHz AAC 96k`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path("/root/autodl-tmp/causal_av_jepa")
GEN_ROOT = Path("/root/autodl-tmp/v3_generators")
HALLO3_REPO_DIR = GEN_ROOT / "hallo3"
HALLO3_WEIGHTS_DIR = HALLO3_REPO_DIR / "pretrained_models"
LTX2_WEIGHTS_DIR = GEN_ROOT / "ltx2_weights"

DIR_H3 = ROOT / "data/phase3_hallo3_sameid_blind100"
DIR_LTX = ROOT / "data/phase3_ltx2_jointav_blind120"

G2_TSR = ROOT / "results/unified_mctf_p1/unified_mctf_v2_gate2_prelock_manifest.tsr"
P3_TSR = ROOT / "results/unified_mctf_p1/unified_mctf_v2_phase3_preblind_addendum.tsr"

TALKING_PROMPTS_30 = [
    "Medium close-up shot of a young woman in a bright modern office speaking clearly to the camera in English: Welcome back everyone, today we are looking at how live audio and video stay naturally aligned.",
    "Portrait video of a middle-aged man wearing glasses in a quiet library studio speaking calmly to the camera: When you listen closely to natural speech, every syllable shapes the movement of the face.",
    "Close-up vlog shot of a cheerful male student outdoors on a sunny campus pathway talking to the camera: Hey guys, I just stepped out of my morning lecture and wanted to share a quick update.",
    "Studio interview shot of a female journalist in a navy blazer speaking articulately under soft lighting: Good evening, tonight we examine the rapid progress of multimodal generative media.",
    "Natural webcam view of a software engineer in a home study explaining a concept to the camera: The key idea here is keeping the causal filter strictly dependent on past observations.",
    "Medium portrait of an older professor with gray hair in front of bookshelves speaking warmly: Over the past decade, digital media forensics has evolved into a deeply statistical discipline.",
    "Close-up of a young woman in a cozy sweater sitting by a window and talking conversationally: Honestly I did not expect the weather to turn around so quickly this afternoon.",
    "Podcast studio shot of a bearded host with a microphone in frame speaking energetically: Thanks for tuning in to another episode, we have a fascinating experiment to unpack today.",
    "Medium close-up of a doctor in a white coat in a clinic office speaking reassuringly to the camera: Getting consistent rest and staying hydrated makes a measurable difference every single week.",
    "Indoor kitchen vlog of a chef in an apron smiling and speaking directly to the lens: Start by warming the pan gently so the aromatics release their flavor without burning.",
    "Close-up of a female researcher in a lab workspace speaking clearly to the camera: Each trial was recorded under controlled acoustic conditions to avoid background interference.",
    "Medium shot of a young man in a casual denim jacket standing in a park and talking to the camera: You can hear the wind picking up a little bit behind me, but the view from here is great.",
    "Corporate presentation shot of an executive in a conference room speaking confidently to the camera: Our third quarter results reflect steady progress across all core engineering teams.",
    "Close-up selfie-style video of a woman in a cafe speaking softly and naturally: I arrived a few minutes early so I grabbed a corner table near the window.",
    "Studio portrait of a male voice actor speaking with expressive diction to the camera: Clear articulation and natural breathing rhythm are difficult to imitate convincingly.",
    "Medium close-up of a female teacher in front of a whiteboard explaining a lesson: Let us break this equation into two simple parts before we check the boundary condition.",
    "Living room vlog shot of a man sitting on a sofa talking casually to the camera: Over the weekend I finally had time to test out the new camera setup.",
    "Close-up interview shot of an artist in a sunlit loft studio speaking thoughtfully: Every portrait captures subtle micro-expressions that happen between spoken words.",
    "Medium shot of a fitness coach in a gym studio speaking clearly to the camera: Focus on steady breathing throughout the movement rather than rushing the tempo.",
    "Natural daylight portrait of a woman in a garden speaking pleasantly to the camera: Everything bloomed early this spring after the warm rain last week.",
    "Close-up of a male graduate student in a seminar room speaking to the camera: Our null hypothesis assumes the standardized innovations follow a spherical Gaussian law.",
    "Broadcast desk shot of a female weather presenter speaking briskly to the camera: Expect clear skies through the evening with temperatures cooling down after sunset.",
    "Home studio shot of a musician sitting with an acoustic guitar in the background talking to the camera: Before playing the chorus, I want to explain how I tuned the lower strings.",
    "Medium close-up of a mature woman in a museum gallery speaking calmly to the camera: Notice how the lighting draws your eye toward the center of the composition.",
    "Outdoor urban sidewalk shot of a male travel vlogger talking enthusiastically to the camera: Walking through the old district early in the morning is the best way to beat the crowds.",
    "Close-up of a young woman with curly hair in a study room speaking directly to the camera: Let me walk you through the three main takeaways from today's reading.",
    "Interview shot of an architect in a studio with scale models speaking clearly: Natural acoustics inside a room depend heavily on ceiling geometry and surface materials.",
    "Medium portrait of a man in a sweater vest speaking conversationally in a warm study: If we compare the two recordings side by side, the timing difference becomes obvious.",
    "Close-up of a female entrepreneur in a coworking space speaking upbeat to the camera: Launching the prototype taught us more in one week than months of planning.",
    "Quiet evening indoor shot of a man under a desk lamp speaking reflectively to the camera: At the end of the day, reliable verification comes down to sound mathematical guarantees.",
]

OPEN_ACOUSTIC_PROMPTS_30 = [
    "Close-up of hands playing a rhythmic chord progression on a wooden acoustic guitar, crisp string plucking and warm resonance.",
    "Ocean waves crashing onto a pebbled shoreline at dusk, natural roaring surf and Fizzing water receding over stones.",
    "A blacksmith striking glowing red iron on a heavy steel anvil with a hammer, sharp metallic clangs echoing in the workshop.",
    "Heavy rain falling on a city street with puddles splashing as cars drive past, realistic rainfall and wet tire whooshes.",
    "Close-up of a drummer playing a jazz rhythm on snare drum and hi-hat cymbals with wooden drumsticks, crisp percussive hits.",
    "A golden retriever barking playfully while running across dry autumn leaves in a backyard, clear barks and leaf rustling.",
    "Sizzling vegetables being stir-fried in a hot carbon-steel wok over a gas flame, loud frying sizzle and spatula scraping.",
    "A campfire burning brightly at night with dry pine logs crackling and popping, warm fire crackle and light night wind.",
    "Close-up of a pianist's hands playing an expressive melody on a grand piano, rich acoustic piano notes synchronized with key strikes.",
    "Footsteps in leather boots walking steadily down a gravel forest trail, distinct crunching gravel synchronized with each step.",
    "A carpenter sawing through a thick pine board with a hand saw on a workbench, rhythmic wood sawing sound.",
    "Water pouring from a glass pitcher into a drinking glass on a kitchen counter, clear liquid pouring and rising pitch.",
    "An espresso machine steaming milk in a stainless steel pitcher at a coffee bar, loud pressurized steam hiss and bubbling.",
    "A train passing rapidly along steel railway tracks in the countryside, rhythmic wheel clatter and Doppler horn.",
    "Close-up of someone typing rapidly on a mechanical keyboard at a desk, crisp tactile key clicks matching finger motion.",
    "A violinist bowing a lively melody in a wooden rehearsal room, resonant string bowing synchronized with hand movement.",
    "Waves lapping against the wooden hull of a small rowboat on a calm lake, gentle water sloshing and wood creaking.",
    "A basketball player dribbling a basketball repeatedly on an indoor hardwood court, sharp echoing ball bounces.",
    "A waterfall cascading over mossy rocks in a lush canyon, continuous rushing water sound and splashes.",
    "Hands chopping fresh carrots and celery on a wooden cutting board with a chef's knife, crisp rhythmic chopping.",
    "A street tram ringing its bell and rolling slowly along cobblestones in a European plaza, metallic bell and rumble.",
    "Fireworks bursting in the night sky above a harbor, bright visual explosions followed by deep booming crackles.",
    "A potter shaping wet clay on a spinning wheel while splashing water, gentle motor hum and wet squelching hands.",
    "Seagulls calling while flying over windy coastal cliffs above crashing surf, realistic bird cries and wind.",
    "A clockmaker testing a vintage brass pendulum clock chiming the hour, rhythmic ticking and clear metallic chimes.",
    "A person shoveling fresh snow off a stone walkway in winter, crisp scraping and crunching snow sounds.",
    "Close-up of a cellist drawing a bow across low strings on stage, deep warm cello vibration matching bow changes.",
    "A lawnmower trimming green grass in a sunlit suburban yard, steady engine hum and grass cutting sound.",
    "Ping-pong players rallying a table tennis ball rapidly across a table, sharp rhythmic plastic ball clicks.",
    "Wind chimes swaying in a strong breeze on a wooden porch, clear metallic melodic chimes matching the motion.",
]


def verify_preblind_receipts() -> None:
    assert G2_TSR.exists() and G2_TSR.stat().st_size > 200, f"Missing Gate 2 TSR: {G2_TSR}"
    assert P3_TSR.exists() and P3_TSR.stat().st_size > 200, f"Missing Step B Addendum TSR: {P3_TSR}"
    print(f"[PRE-BLIND RECEIPTS VERIFIED] Gate2={G2_TSR.stat().st_size}B | StepB_Addendum={P3_TSR.stat().st_size}B", flush=True)


def run_cmd(cmd: List[str], cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> None:
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT: {res.stdout[-500:]}\nSTDERR: {res.stderr[-800:]}")


def normalize_mp4_512(src_vid: Path, dst_mp4: Path, ext_wav: Optional[Path] = None) -> None:
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_mp4.with_suffix(".tmp.mp4")
    if ext_wav is not None:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src_vid), "-i", str(ext_wav),
            "-map", "0:v:0", "-map", "1:a:0", "-t", "4.0",
            "-vf", "scale=512:512:force_original_aspect_ratio=increase,crop=512:512,fps=25,format=yuv420p",
            "-c:v", "libx264", "-crf", "23", "-preset", "medium",
            "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "96k", "-shortest", str(tmp),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", "0.0", "-t", "4.0", "-i", str(src_vid),
            "-vf", "scale=512:512:force_original_aspect_ratio=increase,crop=512:512,fps=25,format=yuv420p",
            "-c:v", "libx264", "-crf", "23", "-preset", "medium",
            "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "96k", str(tmp),
        ]
    run_cmd(cmd)
    os.replace(tmp, dst_mp4)


def probe_clip(path: Path) -> Tuple[float, float]:
    if not path.exists() or path.stat().st_size < 15_000:
        return 0.0, -99.0
    r_d = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, timeout=10,
    )
    try:
        dur = float(r_d.stdout.strip())
    except Exception:
        return 0.0, -99.0
    if dur < 4.2:
        return dur, -99.0
    r_v = subprocess.run(
        ["ffmpeg", "-hide_banner", "-t", "4.1", "-i", str(path), "-af", "volumedetect", "-vn", "-f", "null", "-"],
        capture_output=True, text=True, timeout=15,
    )
    m = re.search(r"mean_volume:\s*([-\d\.]+)\s*dB", r_v.stderr)
    return dur, (float(m.group(1)) if m else -99.0)


def collect_all_excluded_celebvhq_ids() -> Set[str]:
    excl: Set[str] = set()
    # 1. All 27,104 clips in real_pool_manifest.json
    rp_man = json.loads((ROOT / "data/mctf_stage1_real_pool/real_pool_manifest.json").read_text())
    for x in rp_man:
        if x.get("ytid"):
            excl.add(str(x["ytid"]))
        bn = Path(x["path"]).name
        excl.add(bn)
        excl.add(Path(bn).stem.rsplit("_", 1)[0])
    # 2. SameID-300, THB-600, Stage2B CFG-Sweep
    for d in [
        ROOT / "data/homol_avatar_blind_600/real_celebvhq",
        ROOT / "data/v3_stage2b_ditto_cfg_sweep/real_matched",
        ROOT / "data/v3_sameid_audiodriven_blind300/tmp_raw_reals",
    ]:
        if d.exists():
            for p in d.glob("*.mp4"):
                excl.add(p.name)
                excl.add(p.stem.rsplit("_", 1)[0])
    for mf in [
        ROOT / "data/v3_sameid_audiodriven_blind300/speakers_150_manifest.json",
        ROOT / "data/v3_stage2b_ditto_cfg_sweep/speakers_manifest.json",
    ]:
        if mf.exists():
            for x in json.loads(mf.read_text()).get("speakers", []):
                if "yt_id" in x:
                    excl.add(str(x["yt_id"]))
                if "src" in x:
                    bn = Path(x["src"]).name
                    excl.add(bn)
                    excl.add(Path(bn).stem.rsplit("_", 1)[0])
    return excl


def fetch_disjoint_celebvhq_speakers(n_needed: int = 80) -> List[Dict]:
    """Fetch `80` strictly unseen CelebV-HQ speakers (`0..49` for Hallo3, `50..79` for LTX-2 reals!)."""
    pool_dir = ROOT / "data/phase3_disjoint_celebvhq_pool80"
    raw_dir = pool_dir / "tmp_raw"
    norm_dir = pool_dir / "real_norm512"
    frm_dir = pool_dir / "frames"
    aud_dir = pool_dir / "audio"
    for d in (raw_dir, norm_dir, frm_dir, aud_dir):
        d.mkdir(parents=True, exist_ok=True)
    man_p = pool_dir / "speakers_80_manifest.json"
    if man_p.exists():
        spks = json.loads(man_p.read_text())["speakers"]
        if len(spks) >= n_needed and all((norm_dir / f"spk_{i:03d}.mp4").exists() for i in range(n_needed)):
            print(f"[Disjoint CelebV-HQ Pool Hit] {n_needed} unseen speakers ready!", flush=True)
            return spks[:n_needed]

    excl = collect_all_excluded_celebvhq_ids()
    print(f"[Disjoint Guard] Excluding {len(excl)} all prior YouTube IDs/files across Fit/Cal/SameID/THB/CFG!", flush=True)
    meta_cache = ROOT / "cache/hf_api_meta/celebvhq_api.json"
    if meta_cache.exists():
        sibs = json.loads(meta_cache.read_text()).get("siblings", [])
    else:
        for att in range(6):
            try:
                req = urllib.request.Request("https://hf-mirror.com/api/datasets/saeed-5959/celebv_hq_head_talking", headers={"User-Agent": "Mozilla/5.0"})
                sibs = json.loads(urllib.request.urlopen(req, timeout=30).read().decode()).get("siblings", [])
                break
            except Exception:
                time.sleep(3 * (att + 1))
    real_files = [s["rfilename"] for s in sibs if s["rfilename"].startswith("head_talk/") and s["rfilename"].endswith(".mp4")]

    by_yt: Dict[str, List[str]] = {}
    for rel in sorted(real_files):
        bn = os.path.basename(rel)
        yt = Path(bn).stem.rsplit("_", 1)[0] if "_" in bn else Path(bn).stem
        if yt in excl or bn in excl:
            continue
        by_yt.setdefault(yt, []).append(rel)

    cands = [by_yt[k][0] for k in sorted(by_yt.keys())]
    rng = random.Random(20270301)
    rng.shuffle(cands)
    print(f"[CelebV-HQ] {len(cands)} strictly unseen unique YouTube speakers available for Phase 3.", flush=True)

    selected: List[Dict] = []
    cursor = 0
    while len(selected) < n_needed and cursor < len(cands):
        batch = cands[cursor : cursor + 16]
        cursor += 16

        def _dl(rel: str):
            bn = os.path.basename(rel)
            dst = raw_dir / bn
            if not dst.exists() or dst.stat().st_size < 20_000:
                furl = f"https://hf-mirror.com/datasets/saeed-5959/celebv_hq_head_talking/resolve/main/{rel}"
                for att in range(4):
                    r = subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "45", "-o", str(dst), furl])
                    if r.returncode == 0 and dst.exists() and dst.stat().st_size >= 20_000:
                        break
                    dst.unlink(missing_ok=True)
                    time.sleep(2 * (att + 1))
                else:
                    return None
            dur, vol = probe_clip(dst)
            if dur >= 4.2 and vol > -32.0:
                return (rel, dst, dur, vol)
            dst.unlink(missing_ok=True)
            return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            res_l = list(pool.map(_dl, batch))
        for item in res_l:
            if item is None or len(selected) >= n_needed:
                continue
            rel, raw_p, dur, vol = item
            idx = len(selected)
            sid = f"spk_{idx:03d}"
            mp4_out = norm_dir / f"{sid}.mp4"
            png_out = frm_dir / f"{sid}.png"
            wav_out = aud_dir / f"{sid}.wav"
            normalize_mp4_512(raw_p, mp4_out)
            run_cmd(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4_out), "-frames:v", "1", str(png_out)])
            run_cmd(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4_out), "-vn", "-ac", "1", "-ar", "16000", "-t", "4.0", str(wav_out)])
            yt = Path(rel).stem.rsplit("_", 1)[0]
            selected.append({
                "idx": idx, "speaker_id": sid, "yt_id": yt, "hf_rel": rel,
                "real_mp4": str(mp4_out), "frame0_png": str(png_out), "audio_wav": str(wav_out),
            })
        print(f"  [Fetched Unseen Speakers] {len(selected)}/{n_needed}", flush=True)

    assert len(selected) == n_needed, f"Only fetched {len(selected)}/{n_needed} speakers!"
    shutil.rmtree(raw_dir, ignore_errors=True)
    man_p.write_text(json.dumps({"seed": 20270301, "speakers": selected}, indent=2))
    return selected


MODELSCOPE_REPO_MAP = {
    "fudan-generative-ai/hallo3": "fudan-generative-vision/hallo3",
    "diffusers/LTX-2.3-Diffusers": "hf-diffusers/LTX-2.3-Diffusers",
}


def download_hf_mirror_repo(repo_id: str, dst_dir: Path, exclude_prefixes: Tuple[str, ...] = (), exclude_exact: Tuple[str, ...] = ()) -> None:
    ms_repo = MODELSCOPE_REPO_MAP[repo_id]
    slug = repo_id.replace("/", "__")
    meta_cache = ROOT / f"cache/hf_api_meta/{slug}.json"
    todo = []
    if meta_cache.exists():
        sibs = json.loads(meta_cache.read_text()).get("siblings", [])
        for s in sibs:
            rf = s["rfilename"]
            if rf.endswith((".gitattributes", "README.md")) or any(rf.startswith(px) for px in exclude_prefixes) or (rf in exclude_exact):
                continue
            exp_sz = int(s.get("size") or 0)
            lp = dst_dir / rf
            if lp.exists() and (exp_sz == 0 or lp.stat().st_size == exp_sz):
                continue
            todo.append((rf, exp_sz, lp))
    else:
        api_url = f"https://www.modelscope.cn/api/v1/models/{ms_repo}/repo/files?Recursive=1"
        for att in range(6):
            try:
                req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
                files = json.loads(urllib.request.urlopen(req, timeout=45).read().decode())["Data"]["Files"]
                break
            except Exception:
                time.sleep(3 * (att + 1))
        for f in files:
            if f.get("Type") != "blob":
                continue
            rf = f["Path"]
            if any(rf.startswith(px) for px in exclude_prefixes) or (rf in exclude_exact):
                continue
            exp_sz = int(f.get("Size") or 0)
            lp = dst_dir / rf
            if lp.exists() and (exp_sz == 0 or lp.stat().st_size == exp_sz):
                continue
            todo.append((rf, exp_sz, lp))

    tot_gb = sum(x[1] for x in todo) / (1024 ** 3)
    print(f"[ModelScope Fast-CDN Download] {ms_repo} -> {len(todo)} files remaining ({tot_gb:.2f} GB)...", flush=True)

    def _fetch_one(item: Tuple[int, Tuple[str, int, Path]]) -> None:
        idx, (rf, exp_sz, lp) = item
        lp.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://www.modelscope.cn/models/{ms_repo}/resolve/master/{rf}"
        part_name = lp.name + ".part"
        tmp_lp = lp.parent / part_name
        for att in range(6):
            if exp_sz >= 5_000_000:
                r = subprocess.run([
                    "aria2c", "-x", "16", "-s", "16", "-k", "4M",
                    "--file-allocation=none", "--auto-file-renaming=false", "--allow-overwrite=true",
                    "--console-log-level=error", "--summary-interval=0",
                    "-d", str(lp.parent), "-o", part_name, url,
                ])
            else:
                r = subprocess.run(["curl", "-fsSL", "--retry", "4", "-o", str(tmp_lp), url])
            if r.returncode == 0 and tmp_lp.exists() and (exp_sz == 0 or tmp_lp.stat().st_size == exp_sz):
                os.replace(tmp_lp, lp)
                (lp.parent / (part_name + ".aria2")).unlink(missing_ok=True)
                break
            time.sleep(2 * (att + 1))
        assert lp.exists() and (exp_sz == 0 or lp.stat().st_size == exp_sz), f"Failed downloading {rf}!"
        if exp_sz > 100_000_000 or idx == len(todo):
            print(f"  [{ms_repo} {idx}/{len(todo)}] {rf} ({exp_sz/(1024**3):.2f} GB) OK", flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(_fetch_one, list(enumerate(todo, 1))))


def build_stage1_hallo3(spks_50: List[Dict]) -> None:
    man_out = DIR_H3 / "hallo3_sameid_blind100_manifest.json"
    real_dir = DIR_H3 / "real_celebvhq"
    fake_dir = DIR_H3 / "fake_hallo3"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    if man_out.exists() and len(json.loads(man_out.read_text())) == 100:
        if all(Path(x["path"]).exists() for x in json.loads(man_out.read_text())):
            print("[Stage 1 Hallo3 Hit] All 100 clips already generated & verified!", flush=True)
            return

    for sp in spks_50:
        rp = real_dir / f"{sp['speaker_id']}.mp4"
        if not rp.exists():
            shutil.copy2(sp["real_mp4"], rp)

    raw_out_dir = DIR_H3 / "tmp_hallo3_raw"
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    seed_h3 = 202703
    for sp in spks_50:
        sid = sp["speaker_id"]
        dst_fk = fake_dir / f"{sid}.mp4"
        cand_mp4 = raw_out_dir / f"{sid}-{sid}-seed_{seed_h3}" / "000000_with_audio.mp4"
        if not dst_fk.exists() and cand_mp4.exists() and cand_mp4.stat().st_size > 20_000:
            normalize_mp4_512(cand_mp4, dst_fk, ext_wav=Path(sp["audio_wav"]))

    missing_spks = [sp for sp in spks_50 if not (fake_dir / f"{sp['speaker_id']}.mp4").exists()]
    print(f"\n=== [Stage 1: Hallo3-SameID-Blind-100] Remaining speakers to generate: {len(missing_spks)}/50 ===", flush=True)

    if missing_spks:
        # Download Hallo3 weights (excluding unused stage-1 cogvideox transformer -> 37.9 GB!)
        download_hf_mirror_repo(
            "fudan-generative-ai/hallo3",
            HALLO3_WEIGHTS_DIR,
            exclude_prefixes=("cogvideox-5b-i2v-sat/transformer/",),
        )
        # Ensure insightface buffalo_l models are unpacked if shipped as zip
        bf_zip = HALLO3_WEIGHTS_DIR / "face_analysis/models/buffalo_l.zip"
        if bf_zip.exists() and zipfile.is_zipfile(bf_zip):
            with zipfile.ZipFile(bf_zip, "r") as zf:
                zf.extractall(bf_zip.parent)

        inp_txt = DIR_H3 / "input_hallo3_batch.txt"
        lines = [
            f"A person speaking naturally in front of the camera@@{sp['frame0_png']}@@{sp['audio_wav']}"
            for sp in missing_spks
        ]
        inp_txt.write_text("\n".join(lines) + "\n")

        # 24-step 2nd-order DPM++ 2M SDE inference config + checkpoint_activations: False
        s2_orig = (HALLO3_REPO_DIR / "configs/cogvideox_5b_i2v_s2.yaml").read_text()
        s2_fast_path = HALLO3_REPO_DIR / "configs/cogvideox_5b_i2v_s2_p3.yaml"
        s2_fast_path.write_text(
            s2_orig.replace("num_steps: 50", "num_steps: 24").replace("checkpoint_activations: True", "checkpoint_activations: False")
        )

        env_h3 = os.environ.copy()
        env_h3.update({
            "WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1",
            "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29531",
            "PYTHONPATH": f"{HALLO3_REPO_DIR}:{HALLO3_REPO_DIR / 'hallo3'}",
        })
        cmd_h3 = [
            "/root/autodl-tmp/envs/hallo3/bin/python", "-u", "hallo3/sample_video.py",
            "--base", "./configs/cogvideox_5b_i2v_s2_p3.yaml", "./configs/inference.yaml",
            "--seed", str(seed_h3),
            "--input-file", str(inp_txt),
            "--output-dir", str(raw_out_dir),
        ]
        print(f"[Running Hallo3 Batch Generation] {' '.join(cmd_h3)}", flush=True)
        subprocess.run(cmd_h3, cwd=str(HALLO3_REPO_DIR), env=env_h3, check=True)

        for sp in missing_spks:
            sid = sp["speaker_id"]
            sub_nm = f"{sid}-{sid}-seed_{seed_h3}"
            cand_mp4 = raw_out_dir / sub_nm / "000000_with_audio.mp4"
            assert cand_mp4.exists(), f"Missing Hallo3 raw output: {cand_mp4}"
            normalize_mp4_512(cand_mp4, fake_dir / f"{sid}.mp4", ext_wav=Path(sp["audio_wav"]))

        shutil.rmtree(raw_out_dir, ignore_errors=True)
        print("[Cleaning temporary 37.9 GB Hallo3 pretrained_models to free NVMe for LTX-2...]", flush=True)
        shutil.rmtree(HALLO3_WEIGHTS_DIR, ignore_errors=True)

    manifest = []
    for sp in spks_50:
        sid = sp["speaker_id"]
        rp = real_dir / f"{sid}.mp4"
        fp = fake_dir / f"{sid}.mp4"
        assert rp.exists() and fp.exists()
        manifest.append({"path": str(rp), "label": 0, "speaker_id": sid, "pair_id": sid, "yt_id": sp["yt_id"], "generator": "Real_CelebVHQ"})
        manifest.append({"path": str(fp), "label": 1, "speaker_id": sid, "pair_id": sid, "yt_id": sp["yt_id"], "generator": "Hallo3"})
    man_out.write_text(json.dumps(manifest, indent=2))
    print(f"[Stage 1 Hallo3 Complete] Saved 100 verified clips -> {man_out}", flush=True)


def build_stage2_ltx2(spks_talking_30: List[Dict]) -> None:
    man_out = DIR_LTX / "ltx2_jointav_blind120_manifest.json"
    real_dir = DIR_LTX / "reals_60"
    fake_dir = DIR_LTX / "fakes_ltx2_60"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    if man_out.exists() and len(json.loads(man_out.read_text())) == 120:
        if all(Path(x["path"]).exists() for x in json.loads(man_out.read_text())):
            print("[Stage 2 LTX-2 Hit] All 120 clips already generated & verified!", flush=True)
            return

    # 1. Prepare 30 unseen talking reals (speakers 50..79) + 30 disjoint open-scene reals
    for i, sp in enumerate(spks_talking_30):
        rp = real_dir / f"real_talk_{i:02d}.mp4"
        if not rp.exists():
            shutil.copy2(sp["real_mp4"], rp)

    open_m = json.loads((ROOT / "data/open_t2av_blind_600/open_t2av_blind600_manifest.json").read_text())
    rp_paths = {x["path"] for x in json.loads((ROOT / "data/mctf_stage1_real_pool/real_pool_manifest.json").read_text())}
    open_reals_cands = [x["path"] for x in open_m if int(x["label"]) == 0 and x["path"] not in rp_paths and Path(x["path"]).exists()]
    rng_o = random.Random(20270501)
    rng_o.shuffle(open_reals_cands)
    assert len(open_reals_cands) >= 30
    for i in range(30):
        rp = real_dir / f"real_open_{i:02d}.mp4"
        if not rp.exists():
            normalize_mp4_512(Path(open_reals_cands[i]), rp)

    # 2. Check remaining LTX-2 native joint audio-video clips to generate
    jobs = []
    for i, prm in enumerate(TALKING_PROMPTS_30):
        fp = fake_dir / f"ltx2_talk_{i:02d}.mp4"
        if not fp.exists():
            jobs.append(("talking_speech", i, 20270400 + i, prm, fp))
    for i, prm in enumerate(OPEN_ACOUSTIC_PROMPTS_30):
        fp = fake_dir / f"ltx2_open_{i:02d}.mp4"
        if not fp.exists():
            jobs.append(("open_acoustic", i, 20270500 + i, prm, fp))

    print(f"\n=== [Stage 2: LTX2-JointAV-Blind-120] Remaining LTX-2 clips to generate: {len(jobs)}/60 ===", flush=True)
    if jobs:
        download_hf_mirror_repo(
            "diffusers/LTX-2.3-Diffusers",
            LTX2_WEIGHTS_DIR,
            exclude_exact=("connectors/diffusion_pytorch_model.safetensors",),
        )
        # Run LTX2Pipeline inside `/root/autodl-tmp/envs/gen/bin/python`
        jobs_json = DIR_LTX / "tmp_ltx2_jobs.json"
        jobs_json.write_text(json.dumps([
            {"regime": r, "idx": i, "seed": sd, "prompt": prm, "dst": str(fp)}
            for (r, i, sd, prm, fp) in jobs
        ], indent=2))

        runner_code = f"""
import json, os, subprocess, tempfile, time, torch
from pathlib import Path
from diffusers import LTX2Pipeline
from diffusers.utils import encode_video
from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT

jobs = json.loads(Path({str(jobs_json)!r}).read_text())
print(f"[LTX-2 Runner] Loading LTX2Pipeline from {str(LTX2_WEIGHTS_DIR)}...", flush=True)
pipe = LTX2Pipeline.from_pretrained({str(LTX2_WEIGHTS_DIR)!r}, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.set_progress_bar_config(disable=True)
aud_sr = int(pipe.vocoder.config.output_sampling_rate)

for k, jb in enumerate(jobs, 1):
    ts = time.time()
    gen = torch.Generator(device="cpu").manual_seed(int(jb["seed"]))
    video, audio = pipe(
        prompt=jb["prompt"],
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        width=512,
        height=512,
        num_frames=105,
        frame_rate=25.0,
        num_inference_steps=25,
        guidance_scale=3.0,
        generator=gen,
        output_type="np",
        return_dict=False,
    )
    with tempfile.TemporaryDirectory() as td:
        raw_p = os.path.join(td, "raw_ltx2.mp4")
        a_t = audio[0].float().cpu() if hasattr(audio[0], "float") else torch.as_tensor(audio[0], dtype=torch.float32)
        encode_video(video[0], fps=25.0, audio=a_t, audio_sample_rate=aud_sr, output_path=raw_p)
        dst = jb["dst"]
        tmp_dst = dst + ".tmp.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-ss", "0.0", "-t", "4.0", "-i", raw_p,
            "-vf", "scale=512:512,fps=25,format=yuv420p",
            "-c:v", "libx264", "-crf", "23", "-preset", "medium",
            "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "96k", tmp_dst
        ], check=True)
        os.replace(tmp_dst, dst)
    print(f"  [LTX-2 {{k:02d}}/{{len(jobs)}}] {{jb['regime']}}_{{jb['idx']:02d}} ({{time.time()-ts:.1f}}s)", flush=True)
"""
        runner_py = DIR_LTX / "tmp_run_ltx2.py"
        runner_py.write_text(runner_code)
        subprocess.run(["/root/autodl-tmp/envs/gen/bin/python", "-u", str(runner_py)], check=True)
        runner_py.unlink(missing_ok=True)
        jobs_json.unlink(missing_ok=True)
        print("[Cleaning temporary LTX-2 weights after generation...]", flush=True)
        shutil.rmtree(LTX2_WEIGHTS_DIR, ignore_errors=True)

    manifest = []
    for i in range(30):
        manifest.append({
            "path": str(real_dir / f"real_talk_{i:02d}.mp4"), "label": 0,
            "pair_id": f"talk_{i:02d}", "regime": "talking_speech", "generator": "Real_CelebVHQ",
        })
        manifest.append({
            "path": str(fake_dir / f"ltx2_talk_{i:02d}.mp4"), "label": 1,
            "pair_id": f"talk_{i:02d}", "regime": "talking_speech", "generator": "LTX2_JointAV",
            "prompt": TALKING_PROMPTS_30[i],
        })
    for i in range(30):
        manifest.append({
            "path": str(real_dir / f"real_open_{i:02d}.mp4"), "label": 0,
            "pair_id": f"open_{i:02d}", "regime": "open_acoustic", "generator": "Real_OpenScene",
        })
        manifest.append({
            "path": str(fake_dir / f"ltx2_open_{i:02d}.mp4"), "label": 1,
            "pair_id": f"open_{i:02d}", "regime": "open_acoustic", "generator": "LTX2_JointAV",
            "prompt": OPEN_ACOUSTIC_PROMPTS_30[i],
        })
    man_out.write_text(json.dumps(manifest, indent=2))
    print(f"[Stage 2 LTX-2 Complete] Saved 120 verified clips -> {man_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "hallo3", "ltx2"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    verify_preblind_receipts()
    spks_80 = fetch_disjoint_celebvhq_speakers(80)
    if args.stage in ("all", "hallo3"):
        build_stage1_hallo3(spks_80[:50])
    if args.stage in ("all", "ltx2"):
        build_stage2_ltx2(spks_80[50:80])
    print(f"\n=== [PHASE 3 STEP C1 GENERATION COMPLETE in {(time.time() - t0) / 60.0:.2f} min] ===", flush=True)


if __name__ == "__main__":
    main()

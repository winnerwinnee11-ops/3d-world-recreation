# 3D World Recreation

**Objective:** agent given a real movie → researches plot/scene list
from web sources (Wikipedia, movie sites) → decides which part of the
movie's world to generate (scored world plan) → takes target clips from
the movie → properly aligned, continuous world clip + curated keyframe
set → World Labs Atlas / Tencent HY-World 2.0 → navigable 3D world.
Full design: `docs/MOVIE-AGENT.md`.

> Status: **proven end-to-end on a synthetic disjoint-cut movie**
> (see Proof), pushed to GitHub (see "GitHub" below). Binary proof
> assets (mp4/jpg/png) remain local — connector snapshot is UTF-8 only.
> No copyrighted movie processed; Atlas/HY generation
> not yet run (approval + spend gated).

## The core idea, corrected by research

There is no single end-to-end agent that turns disjointed Hollywood cuts
into one seamless world. The solvable chain is:

```
movie title + file (legally owned copy, private research)
  → 0a. research                Wikipedia + movie-source pages -> plot,
                                locations, scene candidates (research.py)
  → 0b. world plan              scored zones, primary hero + portals,
                                rejected candidates with reasons (planning.py)
  → 0c. clip targeting          zone -> time windows -> target subclips
                                (targeting.py; unconfirmed windows labelled)
  → 1. shot segmentation        PySceneDetect (never mix unrelated angles)
  → 2. environment-shot filter  drop dialogue close-ups / inserts / credits
                                (heuristic default; Qwen2.5-VL-7B /
                                Florence-2 optional VLM adapters)
     + letterbox strip          ffmpeg cropdetect, multi-timestamp
     + focal/aspect grouping    geometry.py buckets before alignment
  → 3. adaptive keyframes       motion/parallax-aware sampling per shot
  → 4. sharpness gate           Laplacian/Tenengrad, drop blur
  → 5. semantic dedup           CLIP embeddings, keep distinct viewpoints
  → 6. dynamic masking          SAM 2 masks actors/vehicles/explosions
  → 7. disjoint-shot alignment  Pi3 / MapAnything / VGGT / MASt3R-SfM /
                                COLMAP overlap graph (NCC fallback)
  → 8. world chunks             connected components = one world each;
                                zero-overlap cuts = separate chunks + portals
  → 9. aligned continuous clip  ordered keyframes, HARD CUTS only
                                (xfade ghost frames corrupt WorldMirror
                                depth/pose estimation; crossfade is
                                review-only, never reconstruction input)
     + discrete frame folder + masks + poses manifest (preferred
       Atlas/HY-World input; Atlas takes images, NOT video uploads)
  → 9b. spatial ordering + gaps order by spatial continuity (not
                                timestamp); detect blind spots
                                (spatial.py, docs/LYRA-FLOW.md)
  → 9c. Lyra 2.0 expansion      optional generative bridge per gap,
                                seed=real anchor, re-anchor+validate;
                                provenance measured_anchor vs
                                generative_continuation forever
  → 10. world generation        Atlas posedImages2Splats / HY WorldMirror 2.0
                                / Lyra 2.0 .ply (research licence only)
  → 11. navigable output        SuperSplat clean -> .sog (~15-20x < PLY)
                                / .spz (~10x) via splat-transform, Spark
                                viewer, phone budget 500–800k splats
```

### Reality checks (do not skip)

- **Overlap is physics, not a setting.** Separate cuts merge into one
  coordinate space only if they share visible landmarks (rule of thumb
  20–30% overlap). Zero-overlap cuts (spaceship exterior → unrelated
  interior) become separate world chunks joined by a door/portal in
  Blender/Unity/Unreal. Any tool claiming otherwise is hallucinating the
  connection — label it generative fill, not reconstruction.
- **Atlas takes images, not video.** Verified Dec 2026: export sharp
  stills first; API tasks `images2PosedRGBD → atlasGenerate →
  posedImages2Splats → splats2Mesh`. The "aligned continuous clip" is
  therefore (a) the human-review artifact, (b) input to HY-World
  WorldMirror (photos or video), and (c) the ordering proof for the
  Atlas keyframe set. Do not design around a video upload to Atlas.
- **Movie sets are spatially impossible.** Repeated corridors, redressing,
  miniature exteriors, lens/exposure changes per shot, shallow focus.
  Expect chunk worlds per location, not one whole-film world.
- **Rights:** legally owned copy, private research only. No public
  redistribution of frames or derived splats without rights. Publishable
  route = public-domain film (e.g. Metropolis, US PD since 2023) or
  own capture.

## Verified tool matrix (checked 2026-12-25)

| Tool | Role | Licence / API | Verdict |
|---|---|---|---|
| [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) v0.7.4 | Shot/cut detection, `detect(video, ContentDetector()/AdaptiveDetector())`, ffmpeg split | BSD-3-Clause | **Use.** Mature, Python API + CLI |
| [adaptive-frame-extractor](https://github.com/morishuz/adaptive-frame-extractor) | Motion-adaptive frame selection for SfM/3DGS, CLI+YAML, HDR | MIT | **Use as reference/optional binary.** C++20 app, not a Python lib; blur-aware selection explicitly *not yet implemented* — pair with sharpness gate |
| sharp-frames-python (Reflct) | Laplacian+Tenengrad sharpness, best-n/batched/outlier selection, `selected_metadata.json` | MIT (PyPI `sharp-frames`) | **Use.** pip-installable |
| ZR12345/Long-Term-MultiShot-Keyframe-Extraction | PySceneDetect + CLIP ViT-B/32 + K-Means dedup | **No licence found; notebook-only project (Jun 2026)** | **Idea only — do not copy code.** Reimplement dedup ourselves (done in `dedup.py`) |
| [VGGT](https://github.com/facebookresearch/vggt) (Meta/Oxford, CVPR 2025) | Feed-forward cameras/depth/point maps/tracks from 1–hundreds views, COLMAP export | Code: VGGT License (commercial excl. military). Weights: original `VGGT-1B` CC-BY-NC-4.0; only gated `VGGT-1B-Commercial` is commercial | **Use with pinned checkpoint + licence record.** Scale is not metric |
| recon3d | Claimed VGGT factor-graph wrapper | **Not found** as a canonical repo in search 2026-12-25 (unrelated Recon3D projects only) | **Do not depend.** Implement overlap-graph alignment ourselves; revisit if URL supplied |
| Splatline (jaskirat1616) | Video/photos → Gaussian splat, backends VGGT/LongSplat/DepthSplat/SHARP/TripoSplat | Repo exists on profile (~167 stars); **licence not verified** | Reference only until licence checked in-repo |
| video_to_world | Claimed VGGT/DepthAnything-3 → splat pipeline | **Not found** as canonical repo (closest: camera-comfyUI `video_to_4d_world.json` workflow) | Do not depend; our pipeline covers this stage |
| [SAM 2](https://github.com/facebookresearch/sam2) | Promptable video segmentation/tracking for actor masking | Apache-2.0 code + checkpoints (SAM 3+ is *not* Apache — stay on SAM 2) | **Use.** Needs GPU; prompt strategy required (see docs) |
| MASt3R / MASt3R-SfM (naver/mast3r) | Dense matching + sparse global alignment, disjoint views | **CC BY-NC-SA 4.0, non-commercial**, checkpoint dataset restrictions | Research fallback only; never in commercial path |
| Qwen2.5-VL-7B / Florence-2 | Environment-shot VLM classifier (wide establishing vs face close-up vs blur) | Qwen2.5-VL: 7B/32B Apache-2.0, **3B Qwen Research non-commercial**; Florence-2 MIT (0.23/0.77B) | **Optional adapter** (`--classifier`), hard gate if not installed |
| Pi3 (π³, yyfz/Pi3) | Permutation-equivariant feed-forward poses + pointmaps, no fixed reference view, unordered disjoint shots | BSD-2-Clause (repo says academic use — recheck before commercial) | **Optional aligner** (`--aligner pi3`), GPU/Kaggle |
| MapAnything (Meta) | Metric feed-forward reconstruction, COLMAP export | Apache-2.0 only via `facebook/map-anything-apache` weights; default weights non-commercial | **Optional aligner** (`--aligner mapanything`); T4: memory_efficient, fp16, 518px, chunk 8–16 |
| Depth Anything 3 / ViewCrafter | Single-view gap filling between partially overlapping cuts | DA3 Apache-2.0 checkpoints (SMALL/BASE/METRIC/MONO), LARGE/GIANT CC BY-NC; ViewCrafter Apache-2.0 code, backbone weights check separately | **Generative only** — labelled fill, never measured overlap |
| SuperSplat + splat-transform | Clean/crop splats, compress PLY -> .sog/.spz for mobile web | MIT (PlayCanvas); SPZ Niantic MIT | **Use** at packaging stage (see ARCHITECTURE) |
| World Labs Atlas | Posed images → novel views / SPZ-PLY splats / GLB+colliders; Viewfinder/Chisel | Paid API, 1,000 credits = $1; draft splat ~$0.50, refined ~$5, mesh ~$0.50 (Dec 2026 reports; verify live rate card). Free-tier outputs non-commercial | **Primary hosted route.** Images in, splat/mesh out |
| NVIDIA Lyra 2.0 | Single image + 81-frame trajectory → consistent walkthrough video → 3DGS .ply/mesh; per-frame geometry memory for information routing | Code Apache-2.0 (reported, verify); **weights NVIDIA Internal Scientific R&D License: research only, no deploy/production/sale**; no hosted API; Wan-14B, H100/GB200 class (~80GB reports), NOT T4 | **Optional expansion adapter** (`--expansion lyra2-plan\|lyra2`), hard-gated; multi-anchor re-anchoring is our orchestration, not a Lyra API. See docs/LYRA-FLOW.md |
| Tencent HY-World 2.0 | WorldMirror 2.0 photos/video → depth/normals/poses/point cloud/3DGS; HY-Pano-2 + WorldNav + WorldStereo-2 panorama → navigable world | Tencent Community License: **excludes EU/UK/South Korea**, >1M MAU needs separate licence, no training other AI. World-gen wants 4+ GPUs; WorldMirror single-GPU | **Primary self-host route** (India is in territory). Not OSI open source |

## Architecture

Typed stages, each emitting inspectable artifacts; hard gates between:

1. `shots.json` — shot list with time ranges, detector scores.
2. `keyframes.json` — per-shot candidates with sharpness, motion, embedding.
3. `selection.json` — deduped keyframes + reasons for every rejection.
4. `masks/` — SAM 2 dynamic masks per keyframe (optional stage).
5. `alignment.json` — pairwise overlap edges, connected components
   (world chunks), pose source per chunk (VGGT/MASt3R/COLMAP/manual).
6. `export/` — `aligned_clip.mp4` plan (ffmpeg concat, HARD CUTS),
   `discrete_frames/<chunk>/` + index (preferred reconstruction input),
   `atlas_payload.json`, `hyworld_payload.json`, `manifest.json`
   with provenance, licences, gates passed/failed.

Gates: shot purity (no mixed angles), sharpness floor, dedup diversity,
alignment overlap ≥ threshold per edge, chunk size ≥ minimum views,
rights check before any upload/spend. A failed gate stops the stage and
reports — it never silently trains/generates on broken input (lesson
from Nanguneri COLMAP 10/64 and 3/32 runs).

## Run it

```bash
cd 3d-world-recreation
# proof: generate synthetic disjoint-cut movie, run full pipeline
PYTHONPATH=src python3 -m world_recreation.cli make-test-movie --out examples/synthetic-movie.mp4
PYTHONPATH=src python3 -m world_recreation.cli run examples/synthetic-movie.mp4 --out examples/proof-run --rights own_capture
# a real (legally owned / public-domain) movie:
PYTHONPATH=src python3 -m world_recreation.cli run <movie.mp4> --out out/<name> --rights private_research_owned_copy
# FULL movie agent: research -> world plan -> target clips -> aligned clip
PYTHONPATH=src python3 -m world_recreation.cli agent "Russian Ark" <movie.mp4> --year 2002 --out out/russian-ark --rights private_research_owned_copy
PYTHONPATH=src python3 -m world_recreation.cli research "Russian Ark" --year 2002 --out research.json
PYTHONPATH=src python3 -m unittest discover -s tests -v   # 14/14 pass
```

Needs: ffmpeg/ffprobe, Python 3.10+, numpy, Pillow. Heavy research
tools are optional adapters behind the same interfaces: PySceneDetect
(shot split), Qwen2.5-VL/Florence-2 (shot classification), CLIP
(dedup embeddings), SAM 2 (masking), Pi3/MapAnything/VGGT/MASt3R/
COLMAP (alignment poses), Depth Anything 3/ViewCrafter (generative
gap fill, labelled). Explicitly requesting an uninstalled adapter
is a hard error, never a silent fallback. When absent, real fallback algorithms run:
histogram+spatial-layout cut detection with blur-transition suppression,
Laplacian sharpness, spatial colour-histogram embeddings, shift-aligned
frame-difference dynamic masks, NCC shift-search measured overlap.
Fallbacks are weaker than the research tools — the manifest records
which method ran (`gates.shot_method`, edge `method`).

## Proof (2026-12-25, inspected)

Synthetic movie (own content, 19s): palace shot A (held pause) → palace
shot B (disjoint cut, overlapping landmarks, blurred stretch) →
dialogue close-up → street A → street B (disjoint, overlap) → credits.
Moving actor throughout. Pipeline result vs ground truth:

- Shots: **6/6 detected** at exact cut times; dialogue + credits
  dropped with reasons; 4 environment shots kept.
- Frames: 38 extracted @2fps → blur frames rejected (sharpness 4 < 60),
  near-duplicates rejected with reasons → **22 keyframes selected**,
  dynamic masks written per frame (actor fraction ~0.04–0.10).
- Alignment: measured NCC overlap edges; palace frames merge across the
  disjoint cut, street frames merge across theirs, palace↔street edges
  all < 0.20 rejected → **2 world chunks (street 13, palace 9),
  portal-joined, 0 orphans**. No fake merge.
- Outputs in `examples/proof-run/`: `aligned_clip.mp4` (hard-cut,
  chunk-ordered; crossfade removed 2026-12-25 — ghost frames corrupt
  WorldMirror pose/depth), `discrete_frames/` per chunk (preferred
  reconstruction input), `contact_sheet.jpg` (visually inspected:
  palace→street, no dialogue/credits/blur), `manifest.json` (with
  letterbox crop, geometry groups, adapter status),
  `aligned_clip_plan.json`, `atlas_payload.json` (images per chunk),
  `hyworld_payload.json` (discrete frames preferred), `frames/`,
  `masks/`.
- Movie agent (2026-12-25): live Wikipedia research on Russian Ark
  (single-take detected, locations + scene candidates), curated fixture
  scoring (galleries route 0.876 > crowded Nicholas Hall ball 0.768),
  full agent chain on synthetic movie in
  `examples/russian-ark/agent-proof/` (research/plan/target clips/
  aligned clip/payloads; windows labelled unconfirmed). No copyrighted
  footage downloaded or processed.
- Tests: **14/14 pass**, including agent end-to-end, synthetic end-to-end, letterbox
  cropdetect strip, hard-cut default, geometry grouping, adapter
  hard gates.

Not yet proven (fragile/unverified, do not claim): real-movie /
GPU-adapter proof — NCC shift-search cannot handle real 3D rotation,
perspective or focal changes; Pi3/MapAnything/VGGT + SAM 2 must run
on real footage (Kaggle/GPU). Atlas/HY generation on a chunk
(spend/approval gated), Spark viewer phone test.
Agent prompts: `docs/AGENT-PROMPTS.md`. All shared research aggregated:
`docs/RESEARCH-AGGREGATE.md`.

## GitHub

Live at https://github.com/winnerwinnee11-ops/3d-world-recreation
(public, main). Text/code/docs/JSON pushed via GitHub connector snapshot
and read-back verified 2026-12-25. Binary proof assets
(examples/*.mp4, proof-run frames/masks/contact sheet) are not in the
snapshot — the connector accepts UTF-8 files only; they remain in the
local workspace and can be added via web upload if wanted.

## First objective checklist

- [x] Research + verified tool/licence matrix
- [x] Repo: stages, gates, export payloads, real fallback adapters
- [x] Proven end-to-end on synthetic disjoint-cut movie (6/6 shots,
      2 chunks, aligned clip + payloads, contact sheet inspected)
- [x] GitHub repo created → text snapshot pushed + read-back verified
- [x] Movie agent stage 0: web research (Wikipedia + source URLs) ->
      scored world plan -> clip targeting -> aligned clip
      (docs/MOVIE-AGENT.md; Russian Ark fixture + synthetic proof)
- [x] ffmpeg keyframes + sharpness + dedup on real video file,
      contact sheet inspected (PySceneDetect/CLIP adapters optional)
- [x] Spatial ordering + gap detection + Lyra 2.0 expansion plan
      with measured_anchor/generative_continuation provenance
      (docs/LYRA-FLOW.md; proof: 2 gaps, 1 Lyra job, plan only)
- [ ] Lyra 2.0 execution on H100-class box, re-anchor validation
      (research licence; not T4)
- [ ] Pi3/MapAnything/VGGT alignment on one location's disjoint shots,
      overlap graph report (real footage, GPU)
- [ ] Repo description/topics set (plan: docs/REPO-METADATA.md;
      connector has no metadata tool, needs web UI / gh CLI)
- [ ] Atlas draft splat ($0.50) or HY WorldMirror run on one chunk,
      inspect renders before any "world" claim
- [ ] Spark viewer mount, phone test

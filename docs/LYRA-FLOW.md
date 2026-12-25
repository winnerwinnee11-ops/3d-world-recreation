# Continuous World Flow — Lyra 2.0 Expansion (verified 2026-12-25)

User-discovered flow, integrated with corrections. This is the
expansion stage after measured alignment; it does not replace it.

```
movie clips
  → PySceneDetect + Qwen2.5-VL/Florence-2 (environment shots only)
  → SAM 2 mask actors/vehicles, sharpness gate
  → Pi3 / VGGT / MapAnything (shared 3D pose skeleton)
  → SPATIAL ORDERING (spatial.py: pose nearest-neighbour, or
    measured-overlap graph traversal labelled as such)
  → GAP DETECTION (weak links, disconnected chunks, single-shot
    coverage, orphans, coverage-unknown without poses)
  → Lyra 2.0 expansion jobs per gap (seed = real anchor,
    re-anchor + validate on next real anchor, reject on mismatch)
  → fuse with provenance: measured_anchor vs
    generative_continuation (forever, in manifest)
  → .ply/.glb → SuperSplat/splat-transform .spz/.sog → Spark
```

## Lyra 2.0 — verified facts

| Claim | Verdict |
|---|---|
| Exists, NVIDIA Spatial Intelligence Lab, "Explorable Generative 3D Worlds", arXiv:2604.13036, 2026-04-14 | **Verified** (paper, project page, HF card) |
| Code + weights + inference public 2026-04-15; GUI + training code 2026-07-15 | **Verified** (project page) |
| Repo `nv-tlabs/lyra` (`Lyra-2/`), weights `nvidia/Lyra-2.0` on HF | **Verified** |
| Input: single image + camera trajectory (+ optional prompt) | **Verified** — 480×832 image, recommended 81 trajectory frames |
| Output: long camera-controlled video → feed-forward 3DGS `.ply` + surface mesh | **Verified** |
| Backbone Wan 2.1 14B | **Verified** (HF card) |
| "3D geometric memory cache / point-cloud reprojection anchor" | **Partly corrected**: per-frame geometry (depth + downsampled point cloud) is used for *information routing* — retrieve history frames by visibility, warp canonical coordinates for dense correspondence. It is **not** one merged global point-cloud cache, and appearance comes from the generative prior, not from rendering reprojected points (paper/HF card) |
| Loop closure / revisiting consistency | **Verified as design goal + paper results**; not independently reproduced here |
| Hosted API | **None** — self-hosted only, no managed endpoint |
| Code licence | Apache-2.0 **reported** by secondary sources; verify in repo before relying |
| Weights licence | **NVIDIA Internal Scientific Research and Development Model License**: research/R&D only; may not distribute, deploy, sublicense, publicly display/perform, use in production, or generate works for sale/distribution (HF card, verbatim substance) |
| Hardware | Linux, NVIDIA Ampere/Hopper/Blackwell; designed/tested H100 + GB200. Secondary reports ~80GB VRAM full model, ~194s/80 frames GB200 full, ~15s distilled 4-step. **Not Kaggle T4 (16GB), not this box** |
| Multi-anchor seeding / blend to next real cut | **Not a documented Lyra feature.** Lyra seeds from one image. Our re-anchoring is orchestration: steer trajectory to target anchor pose, validate generated end view against the real anchor, reject bridge on mismatch |

Sources: https://huggingface.co/nvidia/Lyra-2.0 ·
https://nv-tlabs.github.io/Project-Lyra/ ·
https://arxiv.org/html/2604.13036v1

## What this means for the movie pipeline

1. **Lyra fills blind spots generatively; it does not recover the
   movie's real unseen geometry.** A bridged hallway is plausible
   invention anchored at both ends, labelled
   `generative_continuation`. Only `measured_anchor` frames are
   movie ground truth.
2. **Licence blocks product use.** Research/private experiments
   only under current weights licence; no deployed/public/sold
   worlds from Lyra output. Atlas/HY routes remain the
   publishable paths (their own licences apply).
3. **Hardware blocks casual runs.** H100-class rental/self-host
   needed; budget per 81-frame segment, not per movie.
4. **Static scenes.** Dynamic content is an open problem in Lyra;
   SAM 2 masking upstream is mandatory, actors never reinserted
   as measured geometry.
5. **Gap quality depends on poses.** Without Pi3/VGGT/COLMAP
   poses, gap detection is overlap-graph based and
   viewing-direction coverage is explicitly unknown
   (`coverage_unknown_no_poses` gap). Do not claim "complete map"
   from NCC ordering.

## Implemented here

- `spatial.py`: `order_spatially` (pose NN / overlap traversal),
  `detect_gaps`, `lyra_expansion_plan`, `provenance_map`,
  `enrich_chunks_spatial`.
- Pipeline: chunks carry `spatial_order` + method + step overlaps;
  aligned clip follows spatial continuity; manifest gains
  `coverage_gaps`, `lyra_expansion_plan`, `provenance`;
  `lyra_payload.json` + `spatial_graph.json` written.
- Adapter: `--expansion lyra2-plan` (default, plan only) /
  `lyra2` (execute — hard gate `AdapterUnavailable` unless
  installed on H100-class box; never silent fallback) / `none`.
- Tests: spatial ordering, gap types, provenance separation,
  Lyra hard gate.

## Unverified / next proof

- [ ] Pi3/VGGT poses on real disjoint shots → pose-based ordering
- [ ] One Lyra job on H100 rental: seed anchor → bridge → re-anchor
      validation pass/fail recorded, renders inspected
- [ ] Fused .ply with provenance sidecar → .sog/.spz → Spark phone
- [ ] Code licence verified in-repo (Apache-2.0 claim)

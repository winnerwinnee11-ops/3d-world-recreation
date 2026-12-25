# Architecture

Stage interfaces are typed dataclasses (`models.py`); heavy models are
optional adapters behind guarded imports. Every stage writes JSON
artifacts with rejection reasons — an agent must be able to explain why
every frame/shot/edge was dropped.

## Stage 0: movie research -> world plan -> clip targeting

`research.py` (Wikipedia API + user source URLs, public metadata only)
-> `planning.py` (scored zones: recognizability, camera continuity,
overlap, texture, low-dynamic, presence; primary hero + portal
secondaries + rejected list) -> `targeting.py` (curated window >
shot-location match > proportional-unconfirmed, always labelled;
ffmpeg hard-cut subclips). `pipeline.run_agent` chains stage 0 into
the frame pipeline, filtering extracted frames to target windows.
Design + proof: docs/MOVIE-AGENT.md.

## Adapter wiring (real runs)

1. **Shots:** `shots.detect_shots_pyscenedetect()` (BSD-3). Tune
   ContentDetector threshold per film; AdaptiveDetector for fast camera.
   Environment-vs-dialogue classification: heuristic default
   (skin/edge/brightness majority vote); optional VLM adapters
   `--classifier florence2` (MIT, try first) or `qwen2.5-vl`
   (7B Apache-2.0; 3B is research/non-commercial). Explicit request
   without the model installed = hard error.
   Letterbox: `media.detect_letterbox()` runs ffmpeg cropdetect at 5
   timestamps, strips bars before extraction; crops keeping <50%
   area are rejected as dark scenes. Focal/aspect grouping:
   `geometry.py` buckets post-crop aspect (4:3/16:9/1.85/2.39/...)
   and focal group (wide/normal/tele/unknown until aligner intrinsics)
   before alignment; groups recorded per chunk in the manifest.
2. **Keyframes:** ffmpeg extract per shot (fps adaptive to shot motion)
   or adaptive-frame-extractor binary (MIT); score with sharp-frames
   (MIT) Laplacian+Tenengrad; keep `selected_metadata.json` provenance.
3. **Dedup:** CLIP ViT-B/32 embeddings (own implementation in `dedup.py`;
   LMSKE notebook has no licence — idea only).
4. **Mask:** SAM 2 (Apache-2.0) video predictor, detector-box prompts,
   propagate per shot. Record dynamic_fraction per frame.
5. **Align:** Pi3 (permutation-equivariant, unordered disjoint shots,
   BSD-2-Clause) or MapAnything (`facebook/map-anything-apache`
   weights only; T4 memory_efficient/fp16/518px/chunk 8-16) or VGGT
   (pin checkpoint licence) per chunk candidate; MASt3R-SfM only
   non-commercial research; COLMAP for continuous single shots
   (90% registration gate). NCC shift-search is the no-GPU fallback
   and cannot handle rotation/perspective/focal change — real-movie
   proof requires a GPU aligner. Gap filling between partially
   overlapping cuts: Depth Anything 3 (Apache checkpoints) /
   ViewCrafter, labelled generative, never counted as overlap.
6. **Export:** aligned_clip.mp4 with HARD CUTS only. xfade/crossfade
   ghost frames corrupt WorldMirror depth/pose estimation — banned
   for reconstruction input, review-only behind `--transition
   crossfade`. Preferred input: `discrete_frames/<chunk>/` photos.
7. **Generate:** Atlas API (images only; spend cap; draft first $0.50)
   or HY WorldMirror 2.0 self-host (territory licence; GPU). Inspect
   renders vs source frames before calling anything a world.
8. **View:** SuperSplat clean -> .sog/.spz -> Spark, 500-800k splats
   phone. Packaging (splat-transform, MIT, Node 22+):
   `npm install -g @playcanvas/splat-transform`
   `splat-transform in.ply --filter-nan --filter-harmonics 2 out.sog`
   (~15-20x smaller than PLY, PlayCanvas/SuperSplat/Spark)
   `splat-transform in.ply --filter-nan --filter-harmonics 2 out.spz`
   (~10x, Niantic MIT, widest compatibility; `--spz-version 3` for
   older viewers). Opacity floor 0.05-0.1 — higher erases thin
   foliage/wires. Keep master PLY untouched.

## Gates (hard stops)

Rights -> shot purity -> sharpness -> dynamic area -> dedup diversity ->
overlap >=0.20 per accepted edge -> chunk >=3 views -> render inspection.

## Lyra 2.0 continuous-world expansion

Spatial ordering, gap detection, per-gap Lyra jobs, provenance
(`measured_anchor` vs `generative_continuation`): see
`docs/LYRA-FLOW.md`. Execution hard-gated (`--expansion lyra2`);
default `lyra2-plan` writes `lyra_payload.json` +
`spatial_graph.json` only.

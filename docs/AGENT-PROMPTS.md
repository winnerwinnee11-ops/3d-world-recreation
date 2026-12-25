# Agent prompts — give an agent a movie, get the aligned world clip

## Master prompt (paste to any coding agent with this repo)

```
You have the 3d-world-recreation repo and a legally owned movie file
<movie.mp4> (private research; never upload/redistribute frames or
derived worlds without rights; publishable route = public-domain film).

Objective: produce the properly aligned, continuous world clip +
curated keyframe set that Atlas (images) / HY-World 2.0 (video) can
reconstruct into a navigable 3D world. Run:
  PYTHONPATH=src python3 -m world_recreation.cli run <movie.mp4> \
    --out out/<name> --rights private_research_owned_copy

Hard rules:
1. Never mix unrelated angles: shot-segment first (PySceneDetect if
   installed, else the histogram fallback). Drop dialogue/credits/inserts.
2. Sharpness gate + dedup with a written rejection reason per frame.
3. Mask moving actors/vehicles (SAM 2 if GPU available, else the
   shift-aligned frame-difference mask). Never silently inpaint.
4. Alignment edges must be MEASURED overlap (VGGT/MASt3R/COLMAP, else
   NCC shift search). Merge shots into a world chunk only at overlap
   >= 0.20. Zero-overlap locations stay separate chunks joined by
   labelled door portals. Never fake-merge.
5. COLMAP route: abort splat training unless >=90% frames register in
   one model. Report the number either way.
6. Inspect the contact sheet with your own eyes before claiming
   anything. Report: shots detected/kept/dropped with reasons, frames
   selected/rejected, chunks + sizes, orphans, aligned clip path.
7. Atlas gets the keyframe IMAGES (atlas_payload.json), HY-World gets
   the discrete frame folder (hyworld_payload.json preferred input).
   aligned_clip.mp4 is HARD CUTS only — never feed a crossfaded clip
   to WorldMirror (ghost frames corrupt depth/pose). No spend/upload
   without explicit approval + spend cap; draft first.
8. Strip letterbox bars (cropdetect) and group shots by aspect/focal
   before alignment. VLM classifier (Florence-2/Qwen2.5-VL-7B) and
   Pi3/MapAnything aligner are optional adapters; explicitly
   requesting an uninstalled one must fail loudly.
9. Label honestly: reconstructed (measured overlap) vs generative fill
   (Atlas/HY hallucination, portals, Depth Anything 3/ViewCrafter
   gap views). A hard-cut clip is an ordering proof, not novel-view
   motion.
```

## Stage prompts (one per task, Manhattan job-decomposition style)

1. **Shots:** "Segment <movie> into shots; classify environment vs
   dialogue/credits/insert; output shots.json with time ranges, kind,
   and rejection reasons. Flag any shot <1.5s."
2. **Keyframes:** "Extract fps=2 keyframes from environment shots only;
   score Laplacian sharpness; drop blur with reasons; dedup by embedding
   cosine (ceiling calibrated to the embedder); output contact sheet
   and inspect it."
3. **Mask:** "Mask dynamic actors/vehicles per keyframe; record
   dynamic_fraction; reject frames >60% dynamic."
4. **Align:** "Measure pairwise overlap between selected keyframes
   (VGGT poses if GPU, else NCC); build overlap graph; connected
   components at >=0.20 are world chunks; report edges accepted/
   rejected and orphans. Zero-overlap = portal, never merge."
5. **Export:** "Render aligned_clip.mp4 (HARD CUTS, chunk order — no
   xfade), export discrete_frames/<chunk>/, write atlas_payload.json
   (images per chunk) + hyworld_payload.json (discrete frames
   preferred) + manifest.json with gates and provenance."
6. **Generate (approval-gated):** "Atlas draft splat on chunk 1 only,
   spend cap $1; or HY WorldMirror on Kaggle. Inspect renders vs source
   frames; reject blobs/mush; only then call it a world zone."
7. **View:** "SuperSplat clean -> splat-transform .sog/.spz -> Spark
   viewer, auto-tour, tap takeover, 500-800k splats phone budget,
   screenshot gate."

## Movie-agent prompt (research first, then clips)

```
You are given a real movie <title> (<year>) and a legally owned file
<movie.mp4>. Do NOT start by cutting frames. First research the film:
  PYTHONPATH=src python3 -m world_recreation.cli research "<title>" --year <year> \
    --source-url <movie site / location guide> --out research.json
Read the plot and scene/location list. Decide which part of the
movie's world to generate and why:
  PYTHONPATH=src python3 -m world_recreation.cli plan research.json
Report the primary hero zone, portal secondaries, rejected candidates
and their scores/reasons. Then run the full chain:
  PYTHONPATH=src python3 -m world_recreation.cli agent "<title>" <movie.mp4> \
    --year <year> --out out/<name> --rights private_research_owned_copy
Confirm every target window on the contact sheet (windows labelled
proportional_unconfirmed are NOT confirmed). Inspect the aligned clip
frames before claiming the world. Rights: private research only.
```

# Architecture

Stage interfaces are typed dataclasses (`models.py`); heavy models are
optional adapters behind guarded imports. Every stage writes JSON
artifacts with rejection reasons — an agent must be able to explain why
every frame/shot/edge was dropped.

## Adapter wiring (real runs)

1. **Shots:** `shots.detect_shots_pyscenedetect()` (BSD-3). Tune
   ContentDetector threshold per film; AdaptiveDetector for fast camera.
   Then environment-vs-dialogue classification (CLIP zero-shot or VLM on
   shot thumbnails) — not yet implemented, currently `kind` is supplied.
2. **Keyframes:** ffmpeg extract per shot (fps adaptive to shot motion)
   or adaptive-frame-extractor binary (MIT); score with sharp-frames
   (MIT) Laplacian+Tenengrad; keep `selected_metadata.json` provenance.
3. **Dedup:** CLIP ViT-B/32 embeddings (own implementation in `dedup.py`;
   LMSKE notebook has no licence — idea only).
4. **Mask:** SAM 2 (Apache-2.0) video predictor, detector-box prompts,
   propagate per shot. Record dynamic_fraction per frame.
5. **Align:** VGGT per chunk candidate (pin VGGT-1B-Commercial if
   commercial; original checkpoint CC-BY-NC) exporting COLMAP format;
   MASt3R-SfM only for non-commercial research; COLMAP for continuous
   single shots. Pairwise overlap from matched landmarks/confidence —
   mock_edges() must be replaced by measured overlap.
6. **Generate:** Atlas API (images only; spend cap; draft first $0.50)
   or HY WorldMirror 2.0 self-host (territory licence; GPU). Inspect
   renders vs source frames before calling anything a world.
7. **View:** SuperSplat clean -> SOG/SPZ -> Spark, 500-800k splats phone.

## Gates (hard stops)

Rights -> shot purity -> sharpness -> dynamic area -> dedup diversity ->
overlap >=0.20 per accepted edge -> chunk >=3 views -> render inspection.

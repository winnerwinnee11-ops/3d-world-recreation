# Research aggregate — everything the user shared, verified and aligned

Compiled 2026-12-25 from: the user's hybrid-pipeline dossier, YouTube/
Instagram link list, movie-to-world tool research, and prior verified
reports in the workspace (`real-place-pipeline-creators.md`,
`movie-world-reconstruction-research.md`,
`agent-os/tech/real-3d-hybrid-pipeline.md`, `whole-3d-pipeline.txt`).

## The one rule

No creator pipeline makes a whole real town / movie world photorealistic
from map data or disjoint cuts alone. Working systems are hybrid:
(1) streamed map/town shell = diorama, label it boxes; (2) photographic
Gaussian-splat hero zones = the only "real" layer; (3) isolated hero
assets, gated. For movies: disjoint shots merge only where they share
20–30% visible landmarks; zero-overlap cuts become separate world chunks
joined by authored portals, labelled generative — never fake-merged.

## Movie → world chain (this repo)

PySceneDetect (BSD-3) shot split → environment filter → adaptive
keyframes (ffmpeg; adaptive-frame-extractor MIT is C++, blur selection
not implemented) → sharpness gate (sharp-frames MIT, Laplacian+Tenengrad)
→ CLIP dedup (Long-Term-MultiShot notebook has NO licence — idea only,
reimplemented here) → SAM 2 masking (Apache-2.0; SAM 3 is not) →
alignment (VGGT: code commercial-excl-military, original weights
CC-BY-NC, only gated VGGT-1B-Commercial is commercial, scale non-metric;
MASt3R-SfM CC BY-NC-SA research-only; COLMAP BSD for continuous shots,
90% registration gate) → overlap graph → world chunks + portals →
aligned continuous clip (review + HY-World video input) + keyframe set
(Atlas takes IMAGES: images2PosedRGBD → posedImages2Splats →
splats2Mesh, ~$0.50 draft / ~$5 refined, verify live) → HY-World 2.0
WorldMirror (Tencent Community License excludes EU/UK/South Korea,
>1M MAU separate licence; world-gen 4+ GPUs, WorldMirror single GPU) →
SuperSplat clean → SOG/SPZ → Spark viewer, 500–800k splats phone.

Not found / do not depend: `recon3d`, `video_to_world` (no canonical
repos found 2026-12-25). Splatline exists (~167★) but licence unverified
— reference only.

## Best movie for this workflow

Russian Ark (2002): one unbroken 96-min Steadicam take, 33 Hermitage
rooms — closest film to purpose-shot splat capture. Runners-up: The
Shining (Steadicam corridors, impossible geography), Grand Budapest
(whip pans, miniatures), Parasite (split set), Playtime (static = no
parallax), Metropolis (public domain US since 2023, publishable route).
Private research from legally owned copy only; no redistribution.

## Real-place pipeline (Nanguneri lessons, same gates)

Legal bakeable data: OSM/Overture (ODbL), Google Open Buildings 2.5D
heights, Sentinel-2/DEM, Meta/WRI CHM 1m canopy (unsigned S3 quadkey),
Overture Places, KartaView `api.kartaview.org` CC BY-SA, Panoramax,
Wikimedia CC. Never scrape Google Street View/Maps/Esri into 3D.
Failures that created the gates: Hunyuan on scaffolded gopuram photo →
stick mush (one-object rule + grey silhouette gate); MapAnything T4 OOM
(memory_efficient_inference, fp16, apache weights, 518px, chunk 8–16);
COLMAP 10/64 and 3/32 on sparse highway dashcam (90% gate, abort
training). Capture spec: 4K30 1x, locked AE/AF/WB, ≥1/250s, walk
0.3–0.5 m/s, 60–80% overlap, 3 loops/zone, originals not compressed.

## Creator videos (as supplied; 4 title-verified, rest as-supplied)

Splat/COLMAP/Brush: Nicko16 A1T9uJtq0cI (verified: exhaustive-matcher
fallback, pinned versions), iO48fxcsAys SkySplat; Kilian Eisenegger
xbpYkrBMoUU; Simon Bethke rzJ2O7l3iM0; Trînc Gabriel uC2uzFtWvtc;
STARLING nd084X0n7t4 (verified; RealityScan terms caveat); Laskos
9p8hThvD8_g (Postshot paid). Polyfjord URL uncertain in source — do not
cite. SuperSplat: hayWiaOuddA 3.0 WebGPU (verified), tiKw_VGytq8
Studio. Spark: BpzKZnV0MQc Spark 2.0 LoD (verified), TiLRhSdGsqY,
WiLs9r5PJrI. Blender MCP: MgivPVniyLw, hnpNRoKdneo, fsLkJNEtsTw
(socket localhost:9876, no auth — local only). TRELLIS.2: BVpE-g39SZU,
mOf-fbLx0yI (MIT but 24GB VRAM ≠ Kaggle T4). Blosm/OSM: ym9HtWzTc9o,
y5fEy3nmBgo. Instagram: @mrraoai DhSUG_xTaOI / @nick_saraev
Dg9Xu1vv-ni (5 tools: MapAnything, Blender MCP, Hunyuan3D, UniRig,
Poly Haven — skips cleanup/VRAM/one-object rule); @godofprompt
DhRIWLpHE5c Manhattan bikearoundnyc (shell architecture, no repo);
@blenderhub7 Dg92PmBves0 Teleport/Atlas (AI-fills unseen);
@twentyai.xyz DhPKVtHNrFF Three.js realism keywords; SoVeC
DLpOb3MTJUz temple splat; DTGzr4XDiFj 3DGS capture test.

## Agent tooling

mcp-for-blender (MIT, localhost only), Playwright MCP (mobile screenshot
gate 390×844, movement proof, console errors), threepilot-mcp,
COLMAP 4.2.1+ CLI (`global_mapper` claims from user research,
unverified here; no GPS pose priors in global_mapper), Nerfstudio/
gsplat on Kaggle T4, Brush/LichtFeld locally, SuperSplat +
splat-transform (opacity 0.05–0.1, harmonics 2; 750k SH3 splat
168.9MB PLY → 11.3MB SPZ / 9.9MB SOG), Spark renderer.

## UI rule (user, 2026-12-25)

UI work must use existing creative designs first (@waithowstudio
DhIwKPMp4m1, 10 high-craft transitions: Toggle Squash, Hold to Confirm,
Magnetic Button, Tab Pill Glide, Skeleton Handoff, Button to Progress,
Origin-Aware Menu, Search Expand, Velocity Tilt, Liquid Heart) — filed
in brain `agent-os-docs` wiki/ui-micro-interactions.md.

## Gaps & upgrades applied 2026-12-25 (user research)

Fragile/unverified: (1) zero real-movie/GPU-adapter proof — synthetic
proof used histogram embeddings + 2D NCC shift-search, which cannot
handle real 3D rotation/perspective/focal change; Pi3/MapAnything/
VGGT + SAM 2 on real footage is the next milestone. (2) xfade
crossfades in aligned_clip.mp4 can break HY-World WorldMirror 2.0
(ghost frames corrupt depth/pose) — FIXED: hard cuts default,
discrete frame folder is preferred input, crossfade review-only.
(3) Focal/aspect normalisation — FIXED: ffmpeg cropdetect letterbox
strip (multi-timestamp, <50% area rejected) + geometry.py aspect/
focal grouping before alignment. (4) Repo metadata + unchecked
milestones — plan in docs/REPO-METADATA.md (connector has no
metadata tool); milestones stay unchecked in README/ROADMAP.

Modern upgrades wired as optional adapters (adapters.py, hard gate
if explicitly requested but not installed): environment filter
Qwen2.5-VL-7B (Apache-2.0; 3B research/non-commercial) / Florence-2
(MIT 0.23/0.77B); alignment Pi3/pi-cubed (BSD-2-Clause,
permutation-equivariant, affine-invariant poses) / MapAnything
(apache weights); gap filling Depth Anything 3 (Apache checkpoints
SMALL/BASE/METRIC/MONO, LARGE/GIANT CC BY-NC) / ViewCrafter
(Apache-2.0 code) labelled generative; packaging SuperSplat +
splat-transform .sog (~15-20x < PLY) / .spz (~10x) for Spark mobile.

"""Stage 7b-9b: spatial ordering, coverage-gap detection, and
generative expansion planning (NVIDIA Lyra 2.0 flow, 2026-12-25).

New flow (user-discovered, verified with corrections in
docs/LYRA-FLOW.md):

  clean real anchor frames (PySceneDetect/Qwen2.5-VL + SAM 2)
    -> Pi3/VGGT shared-pose skeleton
    -> order frames by SPATIAL continuity, not movie timestamp
    -> detect coverage gaps (blind spots)
    -> Lyra 2.0 iterative expansion from a real anchor into gaps,
       re-anchoring on the next real cut
    -> fuse: measured_anchor vs generative_continuation provenance
    -> .ply/.glb -> SuperSplat .spz/.sog -> Spark

Honesty rules enforced here:
- Spatial order is only as good as its input. With real poses
  (Pi3/VGGT/COLMAP) it is geometric; with the NCC fallback it is an
  overlap-graph traversal and is labelled as such. It never claims
  metric positions it does not have.
- A gap is a measured absence of coverage, not proof the movie world
  connects there. Generative bridges across gaps are labelled
  generative_continuation forever; they never become measured
  overlap edges or registration evidence.
- Lyra 2.0 seeds from ONE image + camera trajectory (verified:
  HF model card / project page). Multi-anchor re-anchoring is OUR
  orchestration around it (steer trajectory to next anchor pose,
  validate, reject on mismatch), not a documented Lyra API.
"""
import math

MEASURED_ANCHOR = "measured_anchor"
GENERATIVE_CONTINUATION = "generative_continuation"

# Lyra 2.0 verified facts (2026-12-25; see docs/LYRA-FLOW.md)
LYRA2 = {
    "name": "NVIDIA Lyra 2.0 (Explorable Generative 3D Worlds)",
    "repo": "https://github.com/nv-tlabs/lyra/tree/main/Lyra-2",
    "weights": "nvidia/Lyra-2.0 (Hugging Face)",
    "paper": "arXiv:2604.13036 (2026-04-14)",
    "code_licence": "Apache-2.0 (reported; verify in repo)",
    "weights_licence": "NVIDIA Internal Scientific Research and "
                       "Development Model License — research/R&D only, "
                       "NO distribution/deployment/production/sale",
    "api": "none hosted; self-hosted inference code + interactive GUI, "
           "no managed endpoint",
    "input": "single image 480x832 + camera trajectory "
             "(recommended 81 frames) + optional text prompt",
    "output": "camera-controlled video -> feed-forward 3DGS .ply "
              "and surface mesh",
    "backbone": "Wan 2.1 14B video diffusion",
    "hardware": "Linux + NVIDIA Ampere/Hopper/Blackwell; tested "
                "H100/GB200; ~80GB VRAM class for full model "
                "(secondary reports), NOT Kaggle T4 (16GB)",
    "memory_mechanism": "per-frame 3D geometry (depth + downsampled "
                        "point cloud) used for information routing: "
                        "retrieve history frames by visibility, warp "
                        "canonical coordinates for dense correspondence; "
                        "NOT one merged global point-cloud cache, and "
                        "appearance comes from the generative prior, "
                        "not from rendering reprojected points",
}


def _edge_map(edges):
    m = {}
    for e in edges:
        m[(e.a, e.b)] = e.overlap
        m[(e.b, e.a)] = e.overlap
    return m


def order_spatially(frame_ids, edges, poses=None):
    """Order frames by spatial continuity.

    poses: optional {frame_id: {"position": [x,y,z],
    "direction": [x,y,z]}} from Pi3/VGGT/COLMAP. With poses, greedy
    nearest-neighbour on position + viewing-direction change.
    Without poses, greedy traversal of the measured-overlap graph
    (highest overlap = nearest), starting from the best-connected
    frame. Returns (ordered_ids, method, step_overlaps) where
    step_overlaps[i] is overlap between ordered[i] and ordered[i+1]
    (None when unknown / pose-based)."""
    ids = list(frame_ids)
    if len(ids) <= 1:
        return ids, "trivial", []
    em = _edge_map(edges)
    if poses and all(f in poses for f in ids):
        def dist(a, b):
            pa, pb = poses[a]["position"], poses[b]["position"]
            d = math.dist(pa, pb)
            da, db = poses[a].get("direction"), poses[b].get("direction")
            if da and db:
                na = math.sqrt(sum(x * x for x in da)) or 1.0
                nb = math.sqrt(sum(x * x for x in db)) or 1.0
                cos = sum(x * y for x, y in zip(da, db)) / (na * nb)
                d += 0.5 * (1.0 - max(-1.0, min(1.0, cos)))
            return d
        # start at frame closest to centroid (stable, central anchor)
        cen = [sum(poses[f]["position"][i] for f in ids) / len(ids)
               for i in range(3)]
        start = min(ids, key=lambda f: math.dist(poses[f]["position"], cen))
        ordered, rest = [start], set(ids) - {start}
        while rest:
            nxt = min(rest, key=lambda f: dist(ordered[-1], f))
            ordered.append(nxt); rest.remove(nxt)
        return ordered, "pose_nearest_neighbour", \
            [em.get((a, b)) for a, b in zip(ordered, ordered[1:])]
    degree = {f: sum(em.get((f, g), 0.0) for g in ids if g != f)
              for f in ids}
    start = max(ids, key=lambda f: degree[f])
    ordered, rest = [start], set(ids) - {start}
    while rest:
        nxt = max(rest, key=lambda f: em.get((ordered[-1], f), 0.0))
        ordered.append(nxt); rest.remove(nxt)
    return ordered, "overlap_graph_traversal(ncc_or_measured_edges)", \
        [em.get((a, b)) for a, b in zip(ordered, ordered[1:])]


def detect_gaps(chunks, edges, frames_by_id, orphans=(),
                weak_link=0.35, poses=None):
    """Coverage gaps ('blind spots') in the spatial skeleton.

    Gap types:
    - weak_link_bridge: consecutive spatially-ordered anchors with
      overlap in [0.20, weak_link): connected, but thin coverage —
      prime Lyra bridge candidate between two real anchors.
    - disconnected_chunks: zero/low-overlap chunk pair; connection
      is authored/generative, never reconstructed.
    - single_shot_coverage: chunk seen from one shot only (camera
      may never have turned around; back walls unknown).
    - orphan_frames: frames in no chunk (isolated viewpoints).
    - coverage_unknown_no_poses: without poses, viewpoint-direction
      coverage cannot be assessed; stated, not guessed."""
    gaps = []
    for c in chunks:
        order = c.get("spatial_order") or c["frames"]
        steps = c.get("spatial_step_overlaps") or []
        for (a, b), ov in zip(zip(order, order[1:]), steps):
            if ov is None or ov < weak_link:
                gaps.append({
                    "gap_id": f"gap_{len(gaps):02d}",
                    "type": "weak_link_bridge",
                    "chunk_id": c["chunk_id"],
                    "from_anchor": a, "to_anchor": b,
                    "measured_overlap": round(ov, 4) if ov is not None else None,
                    "note": "thin measured coverage between real anchors; "
                            "generative bridge must re-anchor on to_anchor "
                            "and pass validation, else reject"})
        shots = {frames_by_id[f].shot_id for f in c["frames"]
                 if f in frames_by_id}
        if len(shots) <= 1:
            gaps.append({
                "gap_id": f"gap_{len(gaps):02d}",
                "type": "single_shot_coverage",
                "chunk_id": c["chunk_id"],
                "from_anchor": order[0] if order else None,
                "to_anchor": None,
                "note": "one shot only: unseen sides/back walls are "
                        "unknown, expansion there is pure generation"})
    for a, b in zip(chunks, chunks[1:]):
        gaps.append({
            "gap_id": f"gap_{len(gaps):02d}",
            "type": "disconnected_chunks",
            "chunk_id": a["chunk_id"], "to_chunk_id": b["chunk_id"],
            "from_anchor": (a.get("spatial_order") or a["frames"])[-1],
            "to_anchor": (b.get("spatial_order") or b["frames"])[0],
            "note": "zero/low measured overlap: portal or generative "
                    "bridge only; never claim reconstructed connection"})
    for f in orphans:
        gaps.append({"gap_id": f"gap_{len(gaps):02d}",
                     "type": "orphan_frames", "chunk_id": None,
                     "from_anchor": f, "to_anchor": None,
                     "note": "isolated viewpoint, no chunk; usable as "
                             "Lyra seed only, not as measured geometry"})
    if not poses:
        gaps.append({"gap_id": f"gap_{len(gaps):02d}",
                     "type": "coverage_unknown_no_poses",
                     "chunk_id": None, "from_anchor": None,
                     "to_anchor": None,
                     "note": "no Pi3/VGGT/COLMAP poses: viewing-direction "
                             "coverage (which walls were never seen) "
                             "cannot be assessed from overlap alone"})
    return gaps


def lyra_expansion_plan(chunks, gaps, frames_by_id):
    """Per-gap Lyra 2.0 expansion jobs. Plan only — execution is the
    optional adapter (adapters.expand_lyra2, hard-gated). Every job
    seeds from a real measured_anchor and, where a target anchor
    exists, must re-anchor and validate against it."""
    jobs = []
    for g in gaps:
        if g["type"] in ("coverage_unknown_no_poses",):
            continue
        seed = frames_by_id.get(g.get("from_anchor") or "")
        target = frames_by_id.get(g.get("to_anchor") or "")
        jobs.append({
            "job_id": f"lyra_{len(jobs):02d}",
            "gap_id": g["gap_id"], "gap_type": g["type"],
            "seed_anchor": g.get("from_anchor"),
            "seed_path": seed.path if seed else None,
            "seed_provenance": MEASURED_ANCHOR,
            "target_anchor": g.get("to_anchor"),
            "target_path": target.path if target else None,
            "input_spec": "resize/crop seed to 480x832; camera "
                          "trajectory 81 frames toward gap"
                          + (" ending at target anchor pose"
                             if target else " (exploration, no target)"),
            "output_provenance": GENERATIVE_CONTINUATION,
            "reanchor_gate": ("generated final view must match target "
                              "anchor (overlap/pose check) or the bridge "
                              "is rejected and gap stays a portal"
                              if target else
                              "no target anchor: output is exploration "
                              "only, labelled generative, never fused "
                              "as measured geometry"),
            "licence_gate": LYRA2["weights_licence"],
            "hardware_gate": LYRA2["hardware"],
        })
    return {"provider": "nvidia_lyra_2.0", "facts": LYRA2,
            "jobs": jobs,
            "provenance_rule": "real movie keyframes = measured_anchor; "
                               "every Lyra-generated frame/view = "
                               "generative_continuation in manifest, "
                               "forever; generated views never count as "
                               "measured overlap or registration evidence",
            "fusion": "export combined .ply (Lyra feed-forward 3DGS) or "
                      "ordered image+pose set -> Atlas posedImages2Splats; "
                      "compress SuperSplat/splat-transform -> .spz/.sog; "
                      "Spark viewer phone budget 500-800k splats"}


def provenance_map(selected_ids, expansion_plan=None):
    prov = {fid: MEASURED_ANCHOR for fid in selected_ids}
    if expansion_plan:
        for j in expansion_plan.get("jobs", []):
            prov[j["job_id"]] = GENERATIVE_CONTINUATION
    return prov


def enrich_chunks_spatial(chunks, edges, frames_by_id, orphans=(),
                          poses=None):
    """Attach spatial_order + gaps + expansion plan to chunks.
    Returns (gaps, expansion_plan, provenance)."""
    for c in chunks:
        order, method, steps = order_spatially(c["frames"], edges,
                                               poses=poses)
        c["spatial_order"] = order
        c["spatial_order_method"] = method
        c["spatial_step_overlaps"] = steps
        c["provenance"] = {f: MEASURED_ANCHOR for f in c["frames"]}
    gaps = detect_gaps(chunks, edges, frames_by_id, orphans, poses=poses)
    plan = lyra_expansion_plan(chunks, gaps, frames_by_id)
    prov = provenance_map(
        [f for c in chunks for f in c["frames"]], plan)
    return gaps, plan, prov

"""End-to-end orchestration with hard gates and provenance manifest."""
from .models import Shot, Keyframe, to_dict
from .shots import filter_environment_shots
from .keyframes import sharpness_gate
from .dedup import dedup
from .mask import NoOpMasker
from .align import build_chunks, mock_edges
from .export import clip_plan, atlas_payload, hyworld_payload, lyra_payload, write_json
from .spatial import enrich_chunks_spatial
import pathlib

def mock_movie():
    shots = [Shot("palace_0001", 0, 42, kind="environment", location="palace"),
             Shot("palace_0002", 42, 78, kind="environment", location="palace"),
             Shot("dialogue_0003", 78, 95, kind="dialogue", location="palace"),
             Shot("street_0004", 95, 140, kind="environment", location="street"),
             Shot("credits_0005", 140, 160, kind="credits")]
    frames = []
    # Palace: two disjoint shots, overlapping landmarks. Street: separate chunk.
    specs = [("palace_0001", [0.1,0.2,0.1,0.3], 420), ("palace_0001", [0.9,0.1,0.2,0.1], 380),
             ("palace_0002", [0.2,0.9,0.1,0.2], 510), ("palace_0002", [0.15,0.25,0.85,0.2], 40),  # blur -> gated
             ("street_0004", [0.1,0.1,0.9,0.8], 460), ("street_0004", [0.8,0.2,0.7,0.1], 430),
             ("street_0004", [0.2,0.8,0.6,0.3], 400)]
    for i, (sid, emb, sharp) in enumerate(specs):
        frames.append(Keyframe(f"frame_{i:03d}", sid, float(i*7), path=f"frames/frame_{i:03d}.jpg",
                               sharpness=float(sharp), motion=0.6, embedding=emb))
    return shots, frames

def run(shots, frames, out_dir, rights="private_research_owned_copy"):
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    kept_shots, dropped_shots = filter_environment_shots(shots)
    kept_ids = {s.shot_id for s in kept_shots}
    frames = [f for f in frames if f.shot_id in kept_ids]
    frames = NoOpMasker().mask(frames)
    frames = sharpness_gate(frames)
    selected = dedup(frames)
    by_id = {f.frame_id: f for f in selected}
    _edges = mock_edges(selected)
    chunks, orphans, accepted, rejected = build_chunks(list(by_id), _edges)
    gaps, expansion, prov = enrich_chunks_spatial(chunks, _edges, by_id, orphans)
    gates = {"shot_purity": True,
             "sharpness_floor": all(f.sharpness >= 80 for f in selected),
             "alignment_overlap_min": 0.20,
             "chunks_found": len(chunks),
             "rights": rights,
             "upload_allowed": rights in ("public_domain", "own_capture", "licensed")}
    manifest = {"shots_kept": [to_dict(s) for s in kept_shots],
                "shots_dropped": dropped_shots,
                "frames": [to_dict(f) for f in frames],
                "selected_frame_ids": [f.frame_id for f in selected],
                "chunks": chunks, "orphan_frames": orphans,
                "edges_accepted": [to_dict(e) for e in accepted],
                "edges_rejected_low_overlap": [to_dict(e) for e in rejected],
                "coverage_gaps": gaps, "lyra_expansion_plan": expansion,
                "provenance": prov,
                "gates": gates,
                "honesty": "chunks are reconstructed only where overlap edges pass; "
                           "portal connections and any Atlas/HY fill are generative, labelled as such"}
    write_json(out/"manifest.json", manifest)
    write_json(out/"aligned_clip_plan.json", clip_plan(chunks, by_id))
    write_json(out/"atlas_payload.json", atlas_payload(chunks, by_id))
    write_json(out/"hyworld_payload.json", hyworld_payload(chunks))
    write_json(out/"lyra_payload.json", lyra_payload(expansion, gaps))
    return manifest

def run_real(movie_path, out_dir, rights="own_capture", fps=2.0,
             min_sharpness=60.0, similarity_ceiling=0.97, max_frames=64,
             transition="hard_cut", classifier="heuristic",
             aligner="ncc", crop_letterbox=True, target_windows=None,
             expansion="lyra2-plan"):
    """Real end-to-end run on an actual video file.
    Optional adapters (classifier=qwen2.5-vl|florence2,
    aligner=pi3|mapanything|vggt) are hard gates: explicitly
    requesting one that is not installed raises, never silently
    falls back. Default fallbacks in media.py are real algorithms.
    transition defaults to hard_cut; crossfade is review-only and
    must never feed WorldMirror."""
    from . import media, adapters
    from .geometry import aspect_bucket, group_frames
    from .models import AlignmentEdge
    from .render import render_aligned_clip, contact_sheet, export_discrete_frames
    if aligner != "ncc":
        adapters.align_feedforward([], backend=aligner)  # hard gate
    if classifier != "heuristic":
        adapters.require(classifier)  # hard gate before any work
    if expansion == "lyra2":
        adapters.expand_lyra2({})  # hard gate: H100-class, research licence
    elif expansion not in ("none", "lyra2-plan"):
        raise ValueError(f"unknown expansion {expansion!r}")
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    try:
        from .shots import detect_shots_pyscenedetect
        shots = detect_shots_pyscenedetect(movie_path); shot_method = "pyscenedetect"
    except Exception:
        shots = media.detect_shots_histogram(movie_path)
        shot_method = "histogram_fallback(pyscenedetect_not_installed)"
    crop = media.detect_letterbox(movie_path) if crop_letterbox else None
    extracted = media.extract_frames(movie_path, out/"frames", fps=fps, crop=crop)
    if target_windows:  # Stage 0c: keep only planned target-clip windows
        from .targeting import windows_cover
        extracted = [(ts, fp) for ts, fp in extracted
                     if windows_cover(target_windows, ts)]
    # classify shots by middle frame, assign frames to shots
    for s in shots:  # majority vote over shot frames (mid-frame is fragile)
        shot_frames = [f for t, f in extracted if s.start_s <= t < s.end_s]
        if classifier != "heuristic" and shot_frames:
            s.kind = adapters.classify_shot_vlm(
                shot_frames[len(shot_frames)//2], backend=classifier)
        else:
            votes = [media.classify_shot(f) for f in shot_frames]
            s.kind = max(set(votes), key=votes.count) if votes else "unknown"
        if shot_frames:
            from PIL import Image as _Im
            with _Im.open(shot_frames[0]) as _im: w, h = _im.size
            s.aspect_ratio = round(w/h, 4) if h else None
    kept_shots, dropped_shots = filter_environment_shots(shots)
    kept_ids = {s.shot_id for s in kept_shots}
    frames, prev_by_shot = [], {}
    for t, path in extracted:
        shot = next((s for s in shots if s.start_s <= t < s.end_s), shots[-1])
        if shot.shot_id not in kept_ids:
            continue
        fid = f"frame_{len(frames):03d}"
        dyn, mask_path = 0.0, None
        if shot.shot_id in prev_by_shot:
            mask_path = str(out/"masks"/f"{fid}.png")
            dyn = media.dynamic_mask(prev_by_shot[shot.shot_id], path, mask_path)
        prev_by_shot[shot.shot_id] = path
        from PIL import Image as _Im
        with _Im.open(path) as _im: _w, _h = _im.size
        frames.append(Keyframe(fid, shot.shot_id, round(t,3), path=str(path),
                               sharpness=round(media.sharpness(path),1),
                               embedding=media.embedding(path),
                               mask_path=mask_path, dynamic_fraction=round(dyn,4),
                               width=_w, height=_h,
                               aspect_ratio=round(_w/_h,4) if _h else None,
                               focal_group=shot.focal_group))
    frames = sharpness_gate(frames, min_sharpness=min_sharpness,
                            max_dynamic_fraction=0.60)
    selected = dedup(frames, max_frames=max_frames,
                     similarity_ceiling=similarity_ceiling)
    selected.sort(key=lambda f: f.timestamp_s)
    by_id = {f.frame_id: f for f in selected}
    edges = []
    for i, a in enumerate(selected):
        for b in selected[i+1:]:
            edges.append(AlignmentEdge(a.frame_id, b.frame_id,
                                       media.measured_overlap(a.path, b.path),
                                       "ncc_shift_search"))
    chunks, orphans, accepted, rejected = build_chunks(list(by_id), edges)
    gaps, expansion_plan, prov = enrich_chunks_spatial(
        chunks, edges, by_id, orphans)
    for c in chunks:  # clip follows SPATIAL continuity, not timestamp
        c["frames"] = list(c["spatial_order"])
    geometry_groups = group_frames(selected)
    for c in chunks:
        c["geometry_groups"] = sorted({f"{aspect_bucket(by_id[f].width, by_id[f].height)}|{by_id[f].focal_group}" for f in c["frames"]})
    ordered = [by_id[fid] for c in chunks for fid in c["frames"]]
    clip_path = None
    discrete_index = export_discrete_frames(chunks, by_id, out/"discrete_frames") if chunks else []
    if ordered:
        clip_path = render_aligned_clip([f.path for f in ordered],
                                        out/"aligned_clip.mp4",
                                        transition=transition)
    sheet_entries = [(f.path, f"{f.frame_id} {f.shot_id} t={f.timestamp_s}s "
                              f"sharp={f.sharpness:.0f} dyn={f.dynamic_fraction:.2f}")
                     for f in selected]
    sheet_path = contact_sheet(sheet_entries, out/"contact_sheet.jpg") if sheet_entries else None
    gates = {"shot_method": shot_method,
             "shots_detected": len(shots), "shots_kept": len(kept_shots),
             "frames_extracted": len(extracted),
             "frames_after_gates": len(selected),
             "sharpness_floor": min_sharpness,
             "alignment_overlap_min": 0.20,
             "chunks_found": len(chunks), "orphan_frames": orphans,
             "rights": rights,
             "upload_allowed": rights in ("public_domain","own_capture","licensed"),
             "aligned_clip": clip_path, "contact_sheet": sheet_path,
             "transition": transition,
             "letterbox_crop": crop,
             "classifier": classifier, "aligner": aligner,
             "geometry_groups": geometry_groups,
             "discrete_frames": len(discrete_index),
             "target_windows": target_windows,
             "expansion": expansion,
             "coverage_gaps_found": len(gaps),
             "adapter_status": {n: adapters.adapter_status(n)["available"]
                                for n in adapters.ADAPTERS}}
    manifest = {"movie": str(movie_path), "shots_kept": [to_dict(s) for s in kept_shots],
                "shots_dropped": dropped_shots,
                "frames": [{k:v for k,v in to_dict(f).items() if k != "embedding"}
                           for f in frames],
                "selected_frame_ids": [f.frame_id for f in selected],
                "chunks": chunks, "orphan_frames": orphans,
                "edges_accepted": [to_dict(e) for e in accepted],
                "edges_rejected_low_overlap": [to_dict(e) for e in rejected],
                "coverage_gaps": gaps, "lyra_expansion_plan": expansion_plan,
                "provenance": prov,
                "gates": gates,
                "honesty": "overlap measured by NCC shift search (VGGT/MASt3R is the "
                           "research-grade adapter); chunks merge only on measured "
                           "overlap >=0.20; portal joins + Atlas/HY fill are generative"}
    write_json(out/"manifest.json", manifest)
    write_json(out/"aligned_clip_plan.json",
               clip_plan(chunks, by_id, transition=transition))
    write_json(out/"atlas_payload.json", atlas_payload(chunks, by_id))
    write_json(out/"hyworld_payload.json", hyworld_payload(
        chunks, discrete_frames_dir=str(out/"discrete_frames")))
    write_json(out/"discrete_frames_index.json", discrete_index)
    write_json(out/"lyra_payload.json", lyra_payload(expansion_plan, gaps))
    write_json(out/"spatial_graph.json",
               {"chunks": [{"chunk_id": c["chunk_id"],
                            "spatial_order": c["spatial_order"],
                            "method": c["spatial_order_method"],
                            "step_overlaps": c["spatial_step_overlaps"]}
                           for c in chunks],
                "coverage_gaps": gaps, "provenance": prov})
    return manifest


def run_agent(title, movie_path, out_dir, year=None, rights="private_research_owned_copy",
              source_urls=(), fixture=None, max_zones=3, fps=2.0, **run_kw):
    """Full movie-agent chain (user objective):
    real movie -> research plot/scenes from web sources -> decide which
    part of the world to generate (scored world plan) -> target clips
    from the movie -> aligned continuous clip + discrete frames +
    Atlas/HY payloads. Writes research.json, world_plan.json,
    target_clips.json alongside the pipeline manifest."""
    from .research import research_movie
    from .planning import build_world_plan
    from .targeting import match_zone_windows, cut_target_clips
    from . import media
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    dossier = research_movie(title, year=year, source_urls=source_urls,
                             fixture=fixture)
    plan = build_world_plan(dossier, max_zones=max_zones)
    duration = media.probe_duration(movie_path) if movie_path else None
    targets = match_zone_windows(plan, [], duration_s=duration)
    write_json(out/"research.json", dossier)
    write_json(out/"world_plan.json", plan)
    write_json(out/"target_clips.json", targets)
    result = {"research": dossier, "world_plan": plan, "target_clips": targets}
    if movie_path:
        clips = cut_target_clips(movie_path, targets, out/"target_clips")
        write_json(out/"target_clips_cut.json", clips)
        manifest = run_real(movie_path, out, rights=rights, fps=fps,
                            target_windows=targets, **run_kw)
        manifest["world_plan_idea"] = plan["idea"]
        manifest["target_clips"] = targets
        write_json(out/"manifest.json", manifest)
        result["manifest"] = manifest
        result["target_clips_cut"] = clips
    return result

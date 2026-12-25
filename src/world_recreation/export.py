"""Stage 9: aligned continuous clip plan + Atlas/HY payloads + manifest.
Atlas takes IMAGES (posedImages2Splats), not video. HY WorldMirror
takes photos or video. The clip is review artifact + HY input +
ordering proof for the Atlas keyframe set."""
import json, pathlib

def clip_plan(chunks, frames_by_id, fps=24, hold_s=1.0,
              transition="hard_cut", crossfade_s=0.0):
    segments = []
    for chunk in chunks:
        for fid in chunk["frames"]:
            f = frames_by_id[fid]
            segments.append({"frame_id": fid, "chunk_id": chunk["chunk_id"],
                             "source_path": f.path, "timestamp_s": f.timestamp_s,
                             "hold_s": hold_s, "transition": transition,
                             "crossfade_s": crossfade_s if transition == "crossfade" else 0.0,
                             "mask_path": f.mask_path})
    return {"fps": fps, "transition": transition, "segments": segments,
            "ffmpeg_note": "HARD CUTS only for reconstruction input: xfade "
                           "ghost frames corrupt WorldMirror depth/pose "
                           "estimation. Preferred input is the discrete "
                           "frame folder; crossfade is review-only. Smooth "
                           "camera motion comes from Atlas/HY novel-view "
                           "generation, not from transitions."}

def atlas_payload(chunks, frames_by_id):
    return {"provider": "world_labs_atlas",
            "tasks": ["images2PosedRGBD", "posedImages2Splats", "splats2Mesh (optional)"],
            "input": "images_only_not_video",
            "chunks": [{"chunk_id": c["chunk_id"],
                        "images": [frames_by_id[f].path for f in c["frames"]]} for c in chunks],
            "cost_note": "Dec 2026 reports: draft splat ~$0.50, refined ~$5, 1000 credits=$1; verify live rate card, set spend cap, free-tier outputs non-commercial"}

def hyworld_payload(chunks, clip_path="aligned_clip.mp4",
                    discrete_frames_dir="discrete_frames"):
    return {"provider": "tencent_hy_world_2.0",
            "route": "WorldMirror 2.0 (photos/video -> depth/normals/poses/pointcloud/3DGS)",
            "preferred_input": "discrete_frames (photos, no transitions)",
            "input_discrete_frames_dir": discrete_frames_dir,
            "input_clip_hard_cut_only": clip_path,
            "warning": "never feed a crossfaded clip: alpha-blended ghost "
                       "frames corrupt depth and camera-pose estimation",
            "chunks": [c["chunk_id"] for c in chunks],
            "licence_note": "Tencent Community License: excludes EU/UK/South Korea, >1M MAU separate licence, no training other AI; world-gen 4+ GPUs, WorldMirror single GPU"}

def write_json(path, obj):
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2)); return str(p)


def lyra_payload(expansion_plan, gaps):
    """Lyra 2.0 expansion payload: plan + gates, no execution claim."""
    return {"provider": "nvidia_lyra_2.0",
            "execution": "not_run_plan_only",
            "gaps": gaps, "expansion_plan": expansion_plan}

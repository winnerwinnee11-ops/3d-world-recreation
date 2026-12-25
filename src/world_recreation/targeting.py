"""Stage 0c: clip targeting -- plan windows -> target clips from the movie.

Matches each planned zone to time windows in the actual movie file:
curated known_window wins; otherwise shots detected in the file are
matched by location label / search terms; otherwise (single-take films
or unlabelled shots) the zone gets a proportional window spec that the
agent must confirm against the contact sheet -- labelled unconfirmed,
never presented as measured. Selected windows can be cut to subclip
files with ffmpeg (hard cuts, re-encode) for the downstream pipeline.
"""
import pathlib, subprocess


def match_zone_windows(plan, shots, duration_s=None):
    """shots: list of dicts {shot_id,start_s,end_s,kind,location}.
    Returns target_clips list with provenance per window."""
    targets = []
    for zi, zone in enumerate(plan.get("zones", [])):
        windows, method = [], None
        if zone.get("known_window"):
            w = zone["known_window"]
            windows = [{"start_s": w["start_s"], "end_s": w["end_s"]}]
            method = "curated_known_window"
        else:
            terms = [t.lower() for t in zone.get("search_terms", [])]
            for s in shots:
                loc = (s.get("location") or "").lower()
                if s.get("kind") == "environment" and loc and \
                        any(t in loc for t in terms):
                    windows.append({"start_s": s["start_s"],
                                    "end_s": s["end_s"],
                                    "shot_id": s["shot_id"]})
            method = "shot_location_match" if windows else None
        if not windows and duration_s:
            # Unconfirmed proportional spec: primary zone takes the
            # middle of the film (avoid titles/credits), secondaries
            # split the remainder. Agent MUST confirm on contact sheet.
            goal = min(zone["target_clip"]["goal_s"], duration_s * 0.5)
            # stagger unconfirmed windows per zone so zones do not
            # silently target identical footage
            span = max(0.0, duration_s - goal)
            start = span * (zi + 1) / (len(plan.get("zones", [])) + 1)
            windows = [{"start_s": round(start, 2),
                        "end_s": round(start + goal, 2)}]
            method = "proportional_unconfirmed_confirm_on_contact_sheet"
        targets.append({"zone_id": zone["zone_id"], "name": zone["name"],
                        "role": zone["role"], "windows": windows,
                        "method": method,
                        "total_s": round(sum(w["end_s"] - w["start_s"]
                                             for w in windows), 2)})
    return targets


def windows_cover(targets, timestamp_s):
    """Zone id covering a timestamp, or None (frame outside all targets)."""
    for t in targets:
        for w in t["windows"]:
            if w["start_s"] <= timestamp_s < w["end_s"]:
                return t["zone_id"]
    return None


def cut_target_clips(movie_path, targets, out_dir):
    """ffmpeg-cut each target window to its own subclip (hard cuts).
    Returns list of {zone_id, path, start_s, end_s}. Private research
    material: same rights gate as the source movie applies."""
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    clips = []
    for t in targets:
        for i, w in enumerate(t["windows"]):
            path = out / f"{t['zone_id']}_{i:02d}.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", str(w["start_s"]),
                 "-to", str(w["end_s"]), "-i", str(movie_path),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(path)],
                check=True)
            clips.append({"zone_id": t["zone_id"], "path": str(path),
                          "start_s": w["start_s"], "end_s": w["end_s"]})
    return clips

"""Stage 0b: world plan -- decide WHICH part of the movie's world to build.

Input: research dossier (research.py) with plot + scene/location list.
Output: scored world zones, one primary hero zone, portal-joined secondary
zones, and a target-clip specification per zone (what to pull from the
movie file, in what order, with acceptance criteria). Scoring is explicit
and explainable: every zone carries its sub-scores and reasons, so the
agent (and user) can see why a zone won or lost. No zone is invented:
candidates come from the dossier's scene list / scene candidates /
locations, and unknown timestamps stay unknown until clip targeting
matches them against the actual movie file.
"""

WEIGHTS = {
    "recognizability": 0.22,   # is this THE place people picture?
    "camera_continuity": 0.22, # long/continuous move = overlapping frames
    "overlap_potential": 0.18, # revisits / turns / shared landmarks
    "architecture_texture": 0.14,  # columns, paintings, signs = features
    "screen_presence": 0.10,   # mentions / duration proxy
    "low_dynamic": 0.14,       # few actors/crowds/vehicles to mask
}
TEXTURE_WORDS = {"gilded", "paintings", "columns", "marble", "parquet",
                 "ornate", "carved", "tapestry", "signs", "brick",
                 "stone", "wooden", "glass", "mirrors", "statues",
                 "chandelier", "fresco", "mosaic", "tiles", "arches"}
REVISIT_WORDS = {"return", "returns", "back", "again", "revisit",
                 "through", "along", "across", "down", "up", "into",
                 "exit", "enter", "route", "tour", "wander", "walk"}


def _clamp(x):
    return max(0.0, min(1.0, x))


def score_scene(scene, dossier):
    """scene: dict with name/description + optional curated fields
    (recognizability, crowd_level, duration_s, camera, revisits...).
    Curated fields win; otherwise heuristic signals from the text."""
    text = (scene.get("name", "") + " " + scene.get("description", "")).lower()
    mentions = scene.get("mentions", 1)
    camera = scene.get("camera_signal")
    if camera is None:
        camera = 0.9 if dossier.get("single_take") else 0.35
        if "static" in text:
            camera = 0.2
    crowd = scene.get("crowd_level")
    if crowd is None:
        crowd = _clamp(0.25 * len(scene.get("dynamic_words", [])))
    texture = scene.get("texture_signal")
    if texture is None:
        texture = _clamp(0.2 + 0.2 * len(TEXTURE_WORDS & set(text.split())))
    revisit = scene.get("revisit_signal")
    if revisit is None:
        revisit = _clamp(0.15 * len(REVISIT_WORDS & set(text.split())))
    duration = scene.get("duration_s")
    presence = _clamp(duration / 600.0) if duration else _clamp(0.2 + 0.15 * mentions)
    sub = {
        "recognizability": _clamp(scene.get("recognizability", 0.4 + 0.1 * mentions)),
        "camera_continuity": _clamp(camera),
        "overlap_potential": _clamp(0.5 * camera + 0.5 * revisit),
        "architecture_texture": _clamp(texture),
        "screen_presence": presence,
        "low_dynamic": _clamp(1.0 - crowd),
    }
    total = round(sum(WEIGHTS[k] * sub[k] for k in WEIGHTS), 4)
    reasons = []
    if sub["camera_continuity"] >= 0.8:
        reasons.append("continuous camera move -> dense overlapping frames")
    if sub["low_dynamic"] <= 0.4:
        reasons.append("heavy crowd/dynamic content -> masking burden, ghosting risk")
    if sub["recognizability"] >= 0.8:
        reasons.append("iconic/recognizable place")
    if sub["overlap_potential"] < 0.35:
        reasons.append("weak overlap/revisit signal -> may not register >=90%")
    return total, {k: round(v, 3) for k, v in sub.items()}, reasons


def candidate_scenes(dossier):
    """Curated scene list if present, else heuristic scene candidates,
    else top locations. Never fabricate a scene not in the sources."""
    if dossier.get("scenes"):
        return [dict(s) for s in dossier["scenes"]]
    scenes = []
    for i, c in enumerate(dossier.get("scene_candidates", [])):
        scenes.append({"name": " / ".join(c["location_words"][:3]) or f"scene_{i}",
                       "description": c["description"],
                       "camera_signal": c["camera_signal"],
                       "dynamic_words": c["dynamic_words"]})
    if not scenes:
        for loc in dossier.get("locations", [])[:8]:
            scenes.append({"name": loc["name"], "description": "",
                           "mentions": loc["mentions"]})
    return scenes


def build_world_plan(dossier, max_zones=3, min_score=0.35):
    """The idea: primary hero zone + portal secondaries + clip targets."""
    scored = []
    for scene in candidate_scenes(dossier):
        total, sub, reasons = score_scene(scene, dossier)
        scored.append({**scene, "score": total, "sub_scores": sub,
                       "reasons": reasons})
    scored.sort(key=lambda s: -s["score"])
    seen, unique = set(), []
    for s in scored:  # heuristic extraction can repeat a scene; keep best
        key = (s.get("name", ""), s.get("description", "")[:120])
        if key not in seen:
            seen.add(key); unique.append(s)
    scored = unique
    chosen = [s for s in scored if s["score"] >= min_score][:max_zones]
    if not chosen and scored:
        chosen = scored[:1]  # best available, flagged below
    zones = []
    for i, s in enumerate(chosen):
        zones.append({
            "zone_id": f"zone_{i:02d}",
            "role": "primary_hero" if i == 0 else "secondary_portal",
            "name": s.get("name", f"zone_{i}"),
            "description": s.get("description", ""),
            "score": s["score"], "sub_scores": s["sub_scores"],
            "reasons": s["reasons"],
            "known_window": ({"start_s": s["start_s"], "end_s": s["end_s"]}
                             if s.get("start_s") is not None else None),
            "search_terms": s.get("search_terms") or
                            [w for w in s.get("name", "").lower().split()
                             if len(w) > 3],
            "target_clip": {
                "goal_s": s.get("target_duration_s", 240),
                "min_s": 60, "max_s": 420,
                "order": "camera-path order (as filmed); never reorder "
                         "frames across a cut inside one zone",
                "acceptance": [
                    "environment shots only (no dialogue close-ups/credits)",
                    "sharpness gate + dynamic mask fraction <= 0.60",
                    "measured overlap edges >= 0.20 inside the zone",
                    "COLMAP/VGGT registration >= 90% before splat training",
                    "contact sheet inspected before any world claim",
                ],
            },
        })
    rejected = [{"name": s.get("name"), "score": s["score"],
                 "reasons": s["reasons"]} for s in scored[len(chosen):]]
    return {
        "movie": dossier.get("movie"),
        "idea": _idea_text(dossier, zones),
        "zones": zones,
        "rejected_candidates": rejected,
        "portal_rule": "zones with no measured overlap stay separate "
                       "world chunks joined by labelled door portals; "
                       "never fake-merge (generative fill is labelled)",
        "weights": WEIGHTS,
        "sources": dossier.get("sources", []),
    }


def _idea_text(dossier, zones):
    if not zones:
        return "No reconstructable zone found in sources; research more " \
               "sources or pick another movie."
    movie = (dossier.get("movie") or {}).get("title", "the movie")
    primary = zones[0]
    text = (f"Build the world of {movie} as {len(zones)} navigable "
            f"zone(s). Primary hero zone: {primary['name']} "
            f"(score {primary['score']}) -- {primary['description'][:220]}")
    if len(zones) > 1:
        text += (" Secondary portal zone(s): " +
                 ", ".join(z["name"] for z in zones[1:]) + ".")
    if dossier.get("single_take"):
        text += (" Film is a continuous take: target clips are windows "
                 "of one camera path, so overlap is inherent; the job "
                 "is choosing the slowest, least crowded, most "
                 "recognizable window.")
    return text

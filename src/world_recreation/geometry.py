"""Focal-length / aspect-ratio grouping (pre-alignment normalisation).

Hollywood footage mixes anamorphic lenses, zooms and letterbox bars.
Before VGGT / Pi3 / MapAnything / COLMAP, shots are grouped by
(1) post-crop aspect-ratio bucket and (2) approximate focal group.
Focal length is rarely in movie metadata: it is "unknown" until a
feed-forward aligner (Pi3/MapAnything/VGGT) or COLMAP reports
intrinsics, at which point frames are re-bucketed by fx/width.
Grouping never merges or splits world chunks by itself — overlap
edges still decide that — it tells the aligner which shots share
intrinsics and flags anamorphic/zoom outliers for separate handling.
"""

def aspect_bucket(width, height):
    if not width or not height:
        return "unknown"
    ar = width / height
    for name, lo, hi in [("4:3", 1.20, 1.45), ("16:9", 1.65, 1.90),
                         ("1.85:1", 1.80, 1.92), ("2.39:1", 2.25, 2.55),
                         ("vertical", 0.0, 0.85), ("square-ish", 0.85, 1.20)]:
        if lo <= ar < hi:
            # 1.85 and 16:9 overlap; prefer the tighter theatrical label
            if name == "16:9" and ar >= 1.82:
                continue
            return name
    return f"{ar:.2f}:1"

def focal_group(fx_over_width=None, fov_deg=None):
    """Bucket approximate focal length. fx/width ~ 1/(2*tan(fov/2))."""
    if fx_over_width is None and fov_deg:
        import math
        fx_over_width = 1.0 / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    if not fx_over_width:
        return "unknown"
    if fx_over_width < 0.80:
        return "wide"      # roughly <28mm full-frame equivalent
    if fx_over_width <= 1.40:
        return "normal"    # roughly 28-50mm
    return "tele"          # roughly >50mm

def group_key(width, height, fx_over_width=None):
    return f"{aspect_bucket(width, height)}|{focal_group(fx_over_width)}"

def group_frames(frames):
    """frames: Keyframe-like objects with width/height/focal_group.
    Returns {group_key: [frame_id,...]} preserving input order."""
    groups = {}
    for f in frames:
        key = f"{aspect_bucket(getattr(f, 'width', None), getattr(f, 'height', None))}|{getattr(f, 'focal_group', 'unknown')}"
        groups.setdefault(key, []).append(f.frame_id)
    return groups

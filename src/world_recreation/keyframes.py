"""Stages 3-4: adaptive keyframe sampling + sharpness gate.
Real extraction: ffmpeg frames -> sharp-frames (MIT) Laplacian/Tenengrad.
adaptive-frame-extractor (MIT, C++) is an optional external binary;
it has no blur-aware selection yet, hence this gate stays ours."""

def sharpness_gate(frames, min_sharpness=80.0, max_dynamic_fraction=0.45):
    for f in frames:
        if f.sharpness < min_sharpness:
            f.selected, f.reject_reason = False, f"blur sharpness={f.sharpness:.0f}<{min_sharpness:.0f}"
        elif f.dynamic_fraction > max_dynamic_fraction:
            f.selected, f.reject_reason = False, f"dynamic area {f.dynamic_fraction:.0%} too large"
        else:
            f.selected, f.reject_reason = True, None
    return frames

def laplacian_variance(gray_rows):
    """Pure-python Laplacian variance on a small grayscale grid (list of rows)."""
    vals = []
    for y in range(1, len(gray_rows) - 1):
        for x in range(1, len(gray_rows[y]) - 1):
            vals.append(gray_rows[y-1][x] + gray_rows[y+1][x] + gray_rows[y][x-1] + gray_rows[y][x+1] - 4 * gray_rows[y][x])
    if not vals: return 0.0
    mean = sum(vals) / len(vals)
    return sum((v - mean) ** 2 for v in vals) / len(vals)

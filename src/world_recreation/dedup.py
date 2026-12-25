"""Stage 5: semantic dedup. Reimplemented (LMSKE repo has no licence).
Greedy max-diversity selection over CLIP-like embeddings, sharpness-weighted."""
import math

def cosine(a, b):
    if not a or not b or len(a) != len(b): return 0.0
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(y*y for y in b))
    return dot / (na * nb) if na and nb else 0.0

def dedup(frames, max_frames=64, similarity_ceiling=0.92):
    candidates = [f for f in frames if f.selected]
    # Seed with sharpest, then greedily add most-diverse remaining.
    candidates.sort(key=lambda f: f.sharpness, reverse=True)
    chosen = []
    for f in candidates:
        if len(chosen) >= max_frames:
            f.selected, f.reject_reason = False, "over max_frames budget"; continue
        if chosen and f.embedding and max(cosine(f.embedding, c.embedding) for c in chosen) > similarity_ceiling:
            f.selected, f.reject_reason = False, "near-duplicate viewpoint (CLIP cosine)"
            continue
        chosen.append(f)
    return chosen

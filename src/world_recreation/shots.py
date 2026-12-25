"""Stage 1: shot segmentation. Real adapter: PySceneDetect (BSD-3).
Guarded import so the core runs stdlib-only."""
from .models import Shot

def detect_shots_pyscenedetect(video_path, threshold=27.0, adaptive=False):
    try:
        from scenedetect import detect, ContentDetector, AdaptiveDetector
    except ImportError as e:
        raise RuntimeError("pip install scenedetect (BSD-3-Clause) for real shot detection") from e
    detector = AdaptiveDetector() if adaptive else ContentDetector(threshold=threshold)
    scenes = detect(video_path, detector)
    return [Shot(f"shot_{i:04d}", s.get_seconds(), e.get_seconds()) for i, (s, e) in enumerate(scenes)]

def filter_environment_shots(shots, min_duration_s=1.5):
    """Drop credits/inserts/too-short shots; keep environment candidates.
    Dialogue close-up classification is a later VLM/CLIP stage."""
    kept, dropped = [], []
    for s in shots:
        if s.kind in ("credits", "insert", "dialogue") or s.duration_s < min_duration_s:
            dropped.append((s.shot_id, f"kind={s.kind} dur={s.duration_s}"))
        else:
            kept.append(s)
    return kept, dropped

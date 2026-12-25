from dataclasses import dataclass, field, asdict
from typing import Optional

@dataclass
class Shot:
    shot_id: str
    start_s: float
    end_s: float
    detector_score: float = 0.0
    kind: str = "environment"  # environment|dialogue|insert|credits|unknown
    location: Optional[str] = None
    aspect_ratio: Optional[float] = None   # post-crop width/height
    focal_group: str = "unknown"           # wide|normal|tele|unknown (geometry.py)
    @property
    def duration_s(self): return round(self.end_s - self.start_s, 3)

@dataclass
class Keyframe:
    frame_id: str
    shot_id: str
    timestamp_s: float
    path: Optional[str] = None
    sharpness: float = 0.0       # Laplacian variance (higher = sharper)
    motion: float = 0.0          # parallax/motion score 0..1
    embedding: list = field(default_factory=list)  # CLIP-like, optional
    mask_path: Optional[str] = None
    dynamic_fraction: float = 0.0  # masked actor/vehicle area 0..1
    selected: bool = False
    reject_reason: Optional[str] = None
    width: Optional[int] = None            # post-crop pixel size
    height: Optional[int] = None
    aspect_ratio: Optional[float] = None
    focal_group: str = "unknown"

@dataclass
class AlignmentEdge:
    a: str; b: str; overlap: float; method: str = "mock"

def to_dict(obj): return asdict(obj)

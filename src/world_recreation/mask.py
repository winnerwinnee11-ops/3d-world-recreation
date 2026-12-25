"""Stage 6: dynamic masking interface. Real adapter: SAM 2 (Apache-2.0).
Prompt strategy: detector/VLM boxes for person/vehicle on first keyframe
per shot -> SAM2 video predictor propagation -> per-frame mask PNGs.
Masked pixels are excluded from alignment/splat training, never inpainted
silently (inpainting = generative fill, must be labelled)."""

class Masker:
    def mask(self, frames):
        raise NotImplementedError

class NoOpMasker(Masker):
    def mask(self, frames): return frames

class Sam2Masker(Masker):
    def __init__(self, checkpoint, config):
        try:
            import sam2  # noqa
        except ImportError as e:
            raise RuntimeError("Install SAM 2 (Apache-2.0) + checkpoint; GPU required") from e
        self.checkpoint, self.config = checkpoint, config
    def mask(self, frames):
        raise NotImplementedError("Wire SAM2VideoPredictor propagation per shot; see docs/ARCHITECTURE.md")

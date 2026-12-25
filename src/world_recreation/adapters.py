"""Optional modern adapters (2026-2027 upgrades), guarded imports.

Every adapter is optional: the pipeline runs end-to-end on the real
fallback algorithms in media.py. Explicitly requesting an adapter that
is not installed raises AdapterUnavailable (hard gate) instead of
silently falling back — the manifest must never claim a model ran
when it did not.

Stage map:
  environment-shot filter : Qwen2.5-VL-7B (Apache-2.0; 3B is
      Qwen Research = non-commercial) or Florence-2 (MIT, 0.23/0.77B)
  disjoint-shot alignment : Pi3 / pi-cubed (BSD-2-Clause, permutation-
      equivariant, affine-invariant poses, scale-invariant pointmaps),
      MapAnything (use facebook/map-anything-apache weights),
      VGGT (pin checkpoint licence; original weights CC-BY-NC)
  single-view gap filling : Depth Anything 3 (Apache-2.0 checkpoints:
      DA3-SMALL/BASE/METRIC-LARGE/MONO-LARGE; LARGE/GIANT are
      CC BY-NC) or ViewCrafter (Apache-2.0 code; check diffusion
      backbone weights licence separately). Gap-filled views are
      GENERATIVE and must be labelled as such, never as measured.
  splat packing           : SuperSplat + splat-transform -> .sog
      (~15-20x smaller than PLY, PlayCanvas) / .spz (~10x, Niantic
      MIT). See docs/ARCHITECTURE.md for commands.
"""
import importlib.util

class AdapterUnavailable(RuntimeError):
    pass

ADAPTERS = {
    "qwen2.5-vl": {"stage": "classify", "model": "Qwen/Qwen2.5-VL-7B-Instruct",
                   "licence": "Apache-2.0 (7B/32B); 3B is Qwen Research non-commercial — do not use 3B commercially",
                   "needs": ["transformers", "torch"]},
    "florence2": {"stage": "classify", "model": "microsoft/Florence-2-large",
                  "licence": "MIT (base 0.23B / large 0.77B)",
                  "needs": ["transformers", "torch"]},
    "pi3": {"stage": "align", "model": "yyfz/Pi3 (pi-cubed)",
            "licence": "BSD-2-Clause (academic use wording in repo — recheck before commercial)",
            "needs": ["torch", "pi3"]},
    "mapanything": {"stage": "align", "model": "facebook/map-anything-apache",
                    "licence": "Apache-2.0 weights only with --apache; default weights non-commercial",
                    "needs": ["torch", "mapanything"]},
    "vggt": {"stage": "align", "model": "facebook/VGGT-1B",
             "licence": "code commercial excl. military; original weights CC-BY-NC; VGGT-1B-Commercial gated",
             "needs": ["torch", "vggt"]},
    "depth-anything-3": {"stage": "gapfill", "model": "depth-anything/DA3METRIC-LARGE",
                         "licence": "Apache-2.0 for SMALL/BASE/METRIC-LARGE/MONO-LARGE; LARGE/GIANT CC BY-NC",
                         "needs": ["torch"]},
    "lyra2": {"stage": "expansion", "model": "nvidia/Lyra-2.0",
              "licence": "code Apache-2.0 (reported); WEIGHTS NVIDIA Internal Scientific Research and Development License: research/R&D only, no distribution/deployment/production/sale",
              "needs": ["torch", "lyra2"]},
    "viewcrafter": {"stage": "gapfill", "model": "Drexubery/ViewCrafter",
                    "licence": "Apache-2.0 code; diffusion backbone weights licence must be checked separately",
                    "needs": ["torch"]},
}

def adapter_status(name):
    info = ADAPTERS[name]
    missing = [m for m in info["needs"] if importlib.util.find_spec(m) is None]
    return {**info, "available": not missing, "missing": missing}

def require(name):
    st = adapter_status(name)
    if not st["available"]:
        raise AdapterUnavailable(
            f"adapter '{name}' requested but not installed "
            f"(missing: {', '.join(st['missing'])}; model {st['model']}; "
            f"licence: {st['licence']}). Install it on a GPU box/Kaggle "
            f"or use the documented fallback explicitly.")
    return st

CLASSIFY_PROMPT = (
    "Classify this film frame for 3D world reconstruction. Reply with "
    "exactly one label: environment (wide architectural/landscape "
    "establishing shot with parallax), dialogue (face close-up), "
    "insert (object close-up), credits (text/black), action_blur "
    "(motion-blurred action).")

def parse_vlm_label(text):
    t = (text or "").strip().lower()
    for label in ("environment", "dialogue", "insert", "credits", "action_blur"):
        if label in t:
            return "unknown" if label == "action_blur" else label
    return "unknown"

def classify_shot_vlm(frame_path, backend="florence2"):
    """VLM environment-shot classifier. Raises AdapterUnavailable when
    the backend is not installed; never silently falls back."""
    require(backend)
    # Real inference wiring (transformers) is intentionally left to the
    # GPU environment where the checkpoint is pinned; the prompt and
    # label contract above are the stable interface.
    raise AdapterUnavailable(
        f"adapter '{backend}' packages present but checkpoint inference "
        "not wired in this environment; pin the checkpoint and implement "
        "against CLASSIFY_PROMPT/parse_vlm_label, then record model id "
        "in the manifest.")

def align_feedforward(frame_paths, backend="pi3"):
    """Disjoint-shot alignment via Pi3/MapAnything/VGGT.
    Returns poses/pointmaps in the GPU environment; here it is a hard
    gate so overlap is never claimed from an unrun model."""
    require(backend)
    raise AdapterUnavailable(
        f"aligner '{backend}' packages present but inference not wired "
        "in this environment; run on Kaggle/GPU in 8-16 frame chunks, "
        "export poses + overlap edges, and feed them to build_chunks().")

def gapfill_plan(chunk, backend="depth-anything-3"):
    """Plan (not execution) for generative intermediate views between
    partially overlapping cuts. Output views are labelled generative."""
    info = ADAPTERS[backend]
    return {"backend": backend, "model": info["model"],
            "licence": info["licence"], "chunk_id": chunk.get("chunk_id"),
            "label": "generative_fill_not_measured",
            "note": "synthesised viewpoints must never be counted as "
                    "measured overlap edges or registration evidence"}


def expand_lyra2(job):
    """Lyra 2.0 generative expansion for one gap job (spatial.py plan).
    Hard gate: Lyra 2.0 is self-hosted (no API), Wan-14B, H100/GB200
    class (~80GB VRAM reports), Linux/CUDA — it does NOT run on Kaggle
    T4 or this box. Seeds from ONE 480x832 anchor image + 81-frame
    trajectory; output frames are generative_continuation, never
    measured anchors. Re-anchor validation against the target anchor
    is mandatory before fusion (see spatial.lyra_expansion_plan)."""
    require("lyra2")
    raise AdapterUnavailable(
        "lyra2 packages present but inference not wired here; run on "
        "H100-class Linux box, seed job['seed_path'] at 480x832 with "
        "an 81-frame trajectory, export .ply, validate re-anchor, "
        "tag every generated view generative_continuation.")

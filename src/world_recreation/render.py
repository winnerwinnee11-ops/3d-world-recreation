"""Render aligned continuous clip (HARD CUTS by default) + contact sheet.

Crossfades are banned by default: alpha-blended ghost frames corrupt
depth / camera-pose estimation when the clip is fed to HY-World 2.0
WorldMirror. transition="crossfade" exists only for human review
clips and must never be the WorldMirror input. The preferred
WorldMirror/Atlas input is the discrete frame folder
(export_discrete_frames), with the hard-cut clip as ordering proof.
"""
import pathlib, shutil, subprocess
from PIL import Image, ImageDraw

def render_aligned_clip(image_paths, out_path, hold_s=1.0, fps=24,
                        transition="hard_cut", crossfade_s=0.35,
                        canvas=(640, 360)):
    if transition not in ("hard_cut", "crossfade"):
        raise ValueError(f"unknown transition {transition!r}")
    if not image_paths:
        raise ValueError("no frames for aligned clip")
    out = pathlib.Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    W, H = canvas
    inputs, filters = [], []
    seg_t = hold_s + (crossfade_s if transition == "crossfade" else 0)
    for i, p in enumerate(image_paths):
        inputs += ["-loop", "1", "-t", str(seg_t), "-i", str(p)]
        filters.append(
            f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},"
            f"format=yuv420p[v{i}]")
    if len(image_paths) == 1:
        fc, last = ";".join(filters), "[v0]"
    elif transition == "hard_cut":
        labels = "".join(f"[v{i}]" for i in range(len(image_paths)))
        filters.append(f"{labels}concat=n={len(image_paths)}:v=1:a=0[out]")
        fc, last = ";".join(filters), "[out]"
    else:  # crossfade: REVIEW ONLY, never WorldMirror input
        prev, offset = "v0", hold_s
        for i in range(1, len(image_paths)):
            label = f"x{i}"
            filters.append(f"[{prev}][v{i}]xfade=transition=fade:"
                           f"duration={crossfade_s}:offset={offset:.2f}[{label}]")
            prev, offset = label, offset + hold_s
        fc, last = ";".join(filters), f"[{prev}]"
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", fc,
           "-map", last, "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "20", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"aligned clip render failed\n{r.stderr[-2000:]}")
    return str(out)

def export_discrete_frames(chunks, frames_by_id, out_dir):
    """Copy selected keyframes (+masks) into discrete_frames/<chunk>/.
    This folder — not a crossfaded video — is the preferred input for
    Atlas (images) and HY-World WorldMirror (photos)."""
    out = pathlib.Path(out_dir); index = []
    for chunk in chunks:
        cdir = out / chunk["chunk_id"]; cdir.mkdir(parents=True, exist_ok=True)
        for n, fid in enumerate(chunk["frames"]):
            f = frames_by_id[fid]
            dst = cdir / f"{n:03d}_{fid}{pathlib.Path(f.path).suffix or '.jpg'}"
            shutil.copyfile(f.path, dst)
            entry = {"chunk_id": chunk["chunk_id"], "frame_id": fid,
                     "path": str(dst), "timestamp_s": f.timestamp_s}
            if getattr(f, "mask_path", None) and pathlib.Path(f.mask_path).exists():
                mdst = cdir / f"{n:03d}_{fid}_mask.png"
                shutil.copyfile(f.mask_path, mdst)
                entry["mask_path"] = str(mdst)
            index.append(entry)
    return index

def contact_sheet(entries, out_path, cols=4, thumb=(320, 180)):
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGB", (cols*thumb[0], rows*(thumb[1]+28)), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    for i, (p, label) in enumerate(entries):
        x, y = (i % cols)*thumb[0], (i//cols)*(thumb[1]+28)
        sheet.paste(Image.open(p).convert("RGB").resize(thumb), (x, y))
        d.text((x+6, y+thumb[1]+7), label[:52], fill=(255, 255, 255))
    out = pathlib.Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    return str(out)

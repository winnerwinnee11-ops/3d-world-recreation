"""Render aligned continuous clip (ffmpeg xfade) + contact sheet."""
import pathlib, subprocess
from PIL import Image, ImageDraw

def render_aligned_clip(image_paths, out_path, hold_s=1.0, crossfade_s=0.35, fps=24):
    """Ordered keyframes -> smooth crossfaded walkthrough clip.
    This is the review artifact + HY-World video input + ordering proof.
    True novel-view camera motion comes from Atlas/HY generation."""
    if not image_paths:
        raise ValueError("no frames for aligned clip")
    out = pathlib.Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    inputs, filters = [], []
    for i, p in enumerate(image_paths):
        inputs += ["-loop","1","-t",str(hold_s+crossfade_s),"-i",str(p)]
        filters.append(f"[{i}:v]scale=640:360,setsar=1,fps={fps},format=yuv420p[v{i}]")
    if len(image_paths) == 1:
        fc = ";".join(filters); last = "[v0]"
    else:
        prev, offset = "v0", hold_s
        for i in range(1, len(image_paths)):
            label = f"x{i}"
            filters.append(f"[{prev}][v{i}]xfade=transition=fade:"
                           f"duration={crossfade_s}:offset={offset:.2f}[{label}]")
            prev, offset = label, offset+hold_s
        fc, last = ";".join(filters), f"[{prev}]"
    cmd = ["ffmpeg","-y","-v","error",*inputs,"-filter_complex",fc,
           "-map",last,"-c:v","libx264","-pix_fmt","yuv420p","-crf","20",str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"aligned clip render failed\n{r.stderr[-2000:]}")
    return str(out)

def contact_sheet(entries, out_path, cols=4, thumb=(320,180)):
    """entries: list of (image_path, label)."""
    rows = (len(entries)+cols-1)//cols
    sheet = Image.new("RGB",(cols*thumb[0], rows*(thumb[1]+28)),(18,18,18))
    d = ImageDraw.Draw(sheet)
    for i,(p,label) in enumerate(entries):
        x, y = (i%cols)*thumb[0], (i//cols)*(thumb[1]+28)
        sheet.paste(Image.open(p).convert("RGB").resize(thumb),(x,y))
        d.text((x+6,y+thumb[1]+7), label[:52], fill=(255,255,255))
    out = pathlib.Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    return str(out)

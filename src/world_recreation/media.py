"""Real media adapters: ffmpeg extraction, shot detection, sharpness,
embeddings, dynamic masking, measured overlap.

Heavy/research tools plug in behind these interfaces when installed
(PySceneDetect BSD-3, CLIP, SAM 2 Apache-2.0, VGGT). The fallbacks here
are real algorithms, not mocks: histogram-difference cut detection,
Laplacian-variance sharpness, spatial colour-histogram embeddings,
frame-difference dynamic masks, and shift-search normalised
cross-correlation overlap measurement. They are weaker than the research
tools (documented in README) but they run anywhere and prove the chain.
"""
import json, math, pathlib, subprocess
import numpy as np
from PIL import Image

def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str,cmd))}\n{r.stderr[-2000:]}")
    return r

def probe_duration(video):
    r = _run(["ffprobe","-v","error","-show_entries","format=duration",
              "-of","json",str(video)])
    return float(json.loads(r.stdout)["format"]["duration"])

def probe_stream(video):
    r = _run(["ffprobe","-v","error","-select_streams","v:0",
              "-show_entries","stream=width,height,codec_name,r_frame_rate",
              "-of","json",str(video)])
    st = json.loads(r.stdout)["streams"][0]
    return {"width": st.get("width"), "height": st.get("height"),
            "codec": st.get("codec_name")}

def parse_cropdetect(text):
    """Parse ffmpeg cropdetect stderr -> most common crop=w:h:x:y."""
    import re
    from collections import Counter
    crops = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", text or "")
    if not crops:
        return None
    (w,h,x,y), count = Counter(crops).most_common(1)[0]
    return {"w": int(w), "h": int(h), "x": int(x), "y": int(y),
            "samples": count}

def detect_letterbox(video, sample_fractions=(0.15,0.35,0.55,0.75,0.9)):
    """ffmpeg cropdetect at several timestamps; strip letterbox bars.
    Returns crop dict or None. A crop keeping <50% of frame area is
    rejected (likely a dark scene, not bars) and reported as None
    with the raw detection kept under 'rejected' by the caller gate."""
    dur = probe_duration(video); stream = probe_stream(video)
    texts = []
    for frac in sample_fractions:
        r = subprocess.run(
            ["ffmpeg","-v","info","-ss",str(round(dur*frac,2)),"-i",str(video),
             "-t","1.0","-vf","cropdetect=limit=24:round=2:reset=0",
             "-f","null","-"], capture_output=True, text=True)
        texts.append(r.stderr)
    crop = parse_cropdetect("\n".join(texts))
    if not crop or not stream["width"]:
        return None
    crop["source_width"], crop["source_height"] = stream["width"], stream["height"]
    crop["kept_area_fraction"] = round(
        crop["w"]*crop["h"]/(stream["width"]*stream["height"]), 4)
    crop["is_letterbox"] = (crop["w"] < stream["width"] or
                            crop["h"] < stream["height"])
    if crop["kept_area_fraction"] < 0.5:
        return {**crop, "rejected": "crop keeps <50% area; dark scene, not bars"}
    return crop

def extract_frames(video, out_dir, fps=2.0, width=640, crop=None):
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps}"
    if crop and crop.get("is_letterbox") and not crop.get("rejected"):
        vf += f",crop={crop['w']}:{crop['h']}:{crop['x']}:{crop['y']}"
    vf += f",scale={width}:-2"
    _run(["ffmpeg","-y","-v","error","-i",str(video),
          "-vf",vf,str(out/"frame_%05d.jpg")])
    files = sorted(out.glob("frame_*.jpg"))
    return [(i/fps, f) for i, f in enumerate(files)]

def _hist(img):
    a = np.asarray(img.resize((64,36))).astype(np.float64)
    h = []
    for c in range(3):
        hist, _ = np.histogram(a[:,:,c], bins=16, range=(0,255))
        h.extend(hist/hist.sum())
    return np.array(h)

def detect_shots_histogram(video, sample_fps=6.0, threshold=0.55, min_shot_s=1.0):
    """Fallback cut detector (PySceneDetect ContentDetector equivalent):
    histogram intersection distance between consecutive sampled frames."""
    import tempfile
    from .models import Shot
    with tempfile.TemporaryDirectory() as td:
        frames = extract_frames(video, td, fps=sample_fps, width=160)
        hists = [_hist(Image.open(f)) for _, f in frames]
        embs = [embedding(f) for _, f in frames]
        sharps = [sharpness(f) for _, f in frames]
    cuts = [0.0]
    for i in range(1, len(hists)):
        inter = np.minimum(hists[i], hists[i-1]).sum()/3.0
        spatial = 1.0 - float(np.dot(embs[i], embs[i-1]))
        blur_transition = (1.0-inter < 0.3 and max(sharps[i],sharps[i-1]) > 5*max(1.0,min(sharps[i],sharps[i-1])))
        if (1.0-inter > threshold or spatial > 0.04) and not blur_transition:
            t = frames[i][0]
            if t-cuts[-1] >= min_shot_s:
                cuts.append(t)
    cuts.append(probe_duration(video))
    return [Shot(f"shot_{i:04d}", round(cuts[i],3), round(cuts[i+1],3),
                 detector_score=threshold) for i in range(len(cuts)-1)]

def classify_shot(frame_path):
    """Heuristic environment/dialogue/credits classifier.
    Real route: CLIP zero-shot / VLM on shot thumbnails (optional adapter).
    Credits = near-black; dialogue close-up = large skin-tone area + low
    edge density; otherwise environment candidate."""
    a = np.asarray(Image.open(frame_path).convert("RGB").resize((160,90))).astype(np.float64)
    if a.mean() < 28:
        return "credits"
    r, g, b = a[:,:,0], a[:,:,1], a[:,:,2]
    skin = ((r>120)&(r>g+15)&(g>b+5)&(r<250)).mean()
    gray = a.mean(axis=2)
    edges = (np.abs(np.diff(gray,axis=1))>25).mean()
    if skin > 0.18 and edges < 0.08:
        return "dialogue"
    return "environment"

def sharpness(path):
    """Laplacian variance (sharp-frames MIT method), numpy implementation."""
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    lap = (g[:-2,1:-1]+g[2:,1:-1]+g[1:-1,:-2]+g[1:-1,2:]-4*g[1:-1,1:-1])
    return float(lap.var())

def embedding(path):
    """Spatial colour-histogram embedding (CLIP fallback): 4x4 grid x
    4 bins/channel. Captures layout+palette diversity for dedup."""
    img = Image.open(path).convert("RGB").resize((128,72))
    a = np.asarray(img).astype(np.float64)
    feats = []
    for gy in range(4):
        for gx in range(4):
            cell = a[gy*18:(gy+1)*18, gx*32:(gx+1)*32]
            for c in range(3):
                hist,_ = np.histogram(cell[:,:,c], bins=4, range=(0,255))
                feats.extend((hist/hist.sum()).tolist())
    v = np.array(feats); n = np.linalg.norm(v)
    return (v/n).tolist() if n else v.tolist()

def dynamic_mask(prev_path, path, out_path, thresh=40):
    """Shift-aligned frame-difference dynamic mask (SAM 2 fallback).
    Estimates camera pan by NCC shift search, aligns, then diffs so only
    independently moving actors/vehicles count. Returns fraction."""
    a = np.asarray(Image.open(prev_path).convert("RGB")).astype(np.float64)
    b = np.asarray(Image.open(path).convert("RGB")).astype(np.float64)
    if a.shape != b.shape:
        return 0.0
    h, w = a.shape[:2]
    small_a = np.asarray(Image.open(prev_path).convert("RGB").resize((160,90)),dtype=np.float64)
    small_b = np.asarray(Image.open(path).convert("RGB").resize((160,90)),dtype=np.float64)
    best, best_shift = -2.0, 0
    for shift in range(-60, 61, 2):
        if shift >= 0: x, y = small_a[:,shift:], small_b[:,:160-shift]
        else: x, y = small_a[:,:160+shift], small_b[:,-shift:]
        if x.shape[1] < 40: continue
        xf, yf = x.ravel()-x.mean(), y.ravel()-y.mean()
        d = np.linalg.norm(xf)*np.linalg.norm(yf)
        if d and (xf*yf).sum()/d > best:
            best, best_shift = float((xf*yf).sum()/d), shift
    shift = int(best_shift*w/160)
    if shift >= 0: aa, bb = a[:,shift:], b[:,:w-shift]
    else: aa, bb = a[:,:w+shift], b[:,-shift:]
    diff = np.abs(aa-bb).max(axis=2)
    mask = diff > thresh
    full = np.zeros((h,w), dtype=np.uint8)
    if shift >= 0: full[:,:w-shift] = mask*255
    else: full[:,-shift:] = mask*255
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(full).save(out_path)
    return float(mask.mean())

def measured_overlap(path_a, path_b):
    """Measured visual overlap: best horizontal-shift NCC on downscaled
    RGB. Score = correlation x overlapping-width fraction, 0..1.
    Real route: VGGT/MASt3R landmark matching; this is the no-GPU proof."""
    def small(p):
        return np.asarray(Image.open(p).convert("RGB").resize((96,54)),
                          dtype=np.float64)
    a, b = small(path_a), small(path_b)
    best = 0.0
    for shift in range(-72, 73, 4):
        if shift >= 0:
            x, y = a[:, shift:], b[:, :96-shift]
        else:
            x, y = a[:, :96+shift], b[:, -shift:]
        if x.shape[1] < 20:
            continue
        xf, yf = x.ravel()-x.mean(), y.ravel()-y.mean()
        denom = np.linalg.norm(xf)*np.linalg.norm(yf)
        if denom == 0:
            continue
        ncc = float((xf*yf).sum()/denom)
        score = max(0.0, ncc) * (x.shape[1]/96.0)
        best = max(best, score)
    return round(best, 4)

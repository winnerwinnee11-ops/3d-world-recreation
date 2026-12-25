"""Synthetic disjoint-cut 'movie' generator (own content, no copyright).
Two locations filmed as disjoint shots with real landmark overlap inside
each location and zero overlap across locations, plus a dialogue close-up,
credits, a moving actor (dynamic mask), a blurred stretch (sharpness
gate) and a held pause (dedup). This is the proof input; a real movie
goes through the identical pipeline."""
import pathlib, subprocess
from PIL import Image, ImageDraw, ImageFilter

W, H, FPS = 640, 360, 12

def _palace_pano():
    img = Image.new("RGB", (1920, H), (232, 214, 180)); d = ImageDraw.Draw(img)
    for y in range(H):  # wall gradient
        d.line([(0,y),(1920,y)], fill=(232-y//6, 214-y//5, 180-y//4))
    for i in range(24):  # checker floor
        for j in range(4):
            c = (90,60,40) if (i+j)%2 else (210,190,160)
            d.rectangle([i*80, 270+j*24, i*80+80, 270+(j+1)*24], fill=c)
    cols = [(180,40,40),(40,90,180),(40,150,70),(200,140,30),(130,50,170),(20,150,160)]
    for i in range(8):  # columns + arched windows + paintings (landmarks)
        x = 60+i*240
        d.rectangle([x,40,x+36,300], fill=(245,238,220), outline=(120,100,70), width=3)
        d.rectangle([x-8,30,x+44,52], fill=(160,120,60))
        d.rectangle([x+70,60,x+180,210], fill=cols[i%6], outline=(80,60,30), width=5)
        d.ellipse([x+95,85,x+155,150], fill=(250,240,200))
        d.rectangle([x+85,165,x+165,195], fill=(30,30,30))
        d.text((x+118,172), str(i+1), fill=(255,255,0))
        d.rectangle([x+70,225,x+180,260], fill=cols[(i+3)%6])
    return img

def _street_pano():
    img = Image.new("RGB", (1920, H), (120,180,235)); d = ImageDraw.Draw(img)
    d.rectangle([0,250,1920,H], fill=(70,70,75))
    for i in range(24):
        d.rectangle([i*80+10,300,i*80+55,308], fill=(250,220,60))
    cols = [(220,120,90),(150,200,160),(240,200,110),(170,160,230),(240,160,190),(140,210,220)]
    for i in range(8):
        x = 30+i*240; h = 130+(i%3)*35
        d.rectangle([x,250-h,x+190,250], fill=cols[i%6], outline=(60,60,60), width=3)
        for r in range(3):
            for c in range(4):
                d.rectangle([x+18+c*44,250-h+16+r*38,x+44+c*44,250-h+42+r*38],
                            fill=(40,60,90) if (r+c+i)%2 else (255,240,170))
        d.ellipse([x+150,190,x+215,255], fill=(40,140,60))  # tree
        d.rectangle([x+178,245,x+186,275], fill=(100,70,40))
        d.rectangle([x+20,215,x+110,240], fill=(200,30,30))
        d.text((x+35,222), f"SHOP {i+1}", fill=(255,255,255))
    return img

def _dialogue(t):
    img = Image.new("RGB",(W,H),(70,60,80)); d = ImageDraw.Draw(img)
    cx = 320+int(18*((t%2)-1))
    d.ellipse([cx-110,40,cx+110,320], fill=(232,180,140))  # face
    d.ellipse([cx-55,130,cx-25,160], fill=(30,30,30)); d.ellipse([cx+25,130,cx+55,160], fill=(30,30,30))
    d.arc([cx-45,200,cx+45,265], 10, 170, fill=(150,60,60), width=5)
    return img

def _credits(t):
    img = Image.new("RGB",(W,H),(5,5,5)); d = ImageDraw.Draw(img)
    for i,line in enumerate(["THE END","A Synthetic Proof Film","World Recreation Pipeline"]):
        d.text((230, 260-int(t*40)+i*36), line, fill=(230,230,230))
    return img

def make_test_movie(out_path):
    palace, street = _palace_pano(), _street_pano()
    frames = []
    def pan(pano, x0, x1, dur, actor=True, blur_range=None, hold=0.0):
        n = int(dur*FPS)
        for i in range(n):
            f = 0.0 if i < hold*FPS else (i-hold*FPS)/max(1,(dur-hold)*FPS-1)
            x = int(x0+(x1-x0)*min(1.0,f))
            img = pano.crop((x,0,x+W,H)).copy(); d = ImageDraw.Draw(img)
            if actor:  # moving actor -> dynamic mask target
                ax = 80+int((i*9) % 440)
                d.ellipse([ax,235,ax+34,269], fill=(20,20,200))
                d.rectangle([ax+6,269,ax+28,325], fill=(20,20,200))
            if blur_range and blur_range[0] <= i/FPS < blur_range[1]:
                img = img.filter(ImageFilter.GaussianBlur(6))
            frames.append(img)
    pan(palace, 0, 520, 4.0, hold=1.0)                    # palace shot A (+pause)
    pan(palace, 760, 1280, 4.0, blur_range=(1.5,2.5))    # palace shot B (disjoint cut, overlap, blur)
    for i in range(2*FPS): frames.append(_dialogue(i/FPS))  # dialogue close-up
    pan(street, 0, 640, 4.0)                              # street shot (zero overlap w/ palace)
    pan(street, 900, 1280, 3.0)                           # street shot B (overlap)
    for i in range(2*FPS): frames.append(_credits(i/FPS))   # credits
    out = pathlib.Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo",
        "-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-",
        "-c:v","libx264","-pix_fmt","yuv420p","-crf","18",str(out)],
        stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close(); proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed making synthetic movie")
    return {"path": str(out), "frames": len(frames), "fps": FPS,
            "duration_s": round(len(frames)/FPS,2),
            "shots_truth": ["palace A 0-4s","palace B 4-8s","dialogue 8-10s",
                            "street A 10-14s","street B 14-17s","credits 17-19s"]}

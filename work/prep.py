"""Prepare the still backgrounds and the intro frames.

* bg_curtain  the teal curtain room, cropped to the 9:16 frame
* bg_sofa     the couch room, cropped to the 9:16 frame
* corridor_src the Baldi hallway screenshot
* intro/      the opening burst of the reference video, as frames
"""
import os
import subprocess
import numpy as np
from PIL import Image

FF = open(".ffpath").read().strip()
UP = "/tmp/arena-coding-uploads"
A = "work/assets"
os.makedirs(A, exist_ok=True)
os.makedirs("work/intro", exist_ok=True)

W, H = 720, 1280


def cover(im, w, h):
    """scale and crop so the picture fills the frame"""
    s = max(w / im.width, h / im.height)
    im = im.resize((max(1, int(round(im.width * s))),
                    max(1, int(round(im.height * s)))), Image.LANCZOS)
    x = (im.width - w) // 2
    y = (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


curtain = Image.open(f"{UP}/7a671684-4589-48dc-9779-e6e35f060bbd.png").convert("RGB")
sofa = Image.open(f"{UP}/7b2b59c1-c729-4284-8074-fed637731c7e.png").convert("RGB")
corr = Image.open(f"{UP}/image-1.png").convert("RGB")

cover(curtain, W, H).save(f"{A}/bg_curtain.png")
cover(sofa, W, H).save(f"{A}/bg_sofa.png")
corr.save(f"{A}/corridor_src.png")
print("bg_curtain", Image.open(f"{A}/bg_curtain.png").size)
print("bg_sofa", Image.open(f"{A}/bg_sofa.png").size)
print("corridor_src", corr.size)

# ---- intro frames from the reference video ----------------------------
src = "SnapTik.Net_7712496468069862676_hd.mp4"
for f in os.listdir("work/intro"):
    os.remove(os.path.join("work/intro", f))
subprocess.run([FF, "-y", "-i", src, "-t", "1.56", "-vf",
                "fps=30,scale=720:1280:flags=lanczos",
                "work/intro/i%03d.png"], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
n = len(os.listdir("work/intro"))
print("intro frames:", n)

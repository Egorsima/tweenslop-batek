"""Zoom into a rectangle of a character cut-out with a coordinate grid.

    python work/zoom.py rais 0 240 260 340 3
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

name = sys.argv[1]
x0, y0, x1, y1 = (int(v) for v in sys.argv[2:6])
zoom = float(sys.argv[6]) if len(sys.argv) > 6 else 3.0

im = Image.open(f"work/assets/{name}.png").convert("RGBA")
crop = im.crop((x0, y0, x1, y1))
w, h = crop.size
big = crop.resize((int(w * zoom), int(h * zoom)), Image.LANCZOS)
a = np.asarray(big).astype(np.float32)
al = a[..., 3:4] / 255.0
bg = np.zeros_like(a)
bg[..., 0] = 255
bg[..., 2] = 255
bg[..., 3] = 255
flat = np.dstack([a[..., :3] * al + bg[..., :3] * (1 - al),
                  np.full(a.shape[:2], 255, np.float32)]).astype(np.uint8)
out = Image.fromarray(flat, "RGBA")
d = ImageDraw.Draw(out)
for x in range(x0 - x0 % 25, x1 + 1, 25):
    X = (x - x0) * zoom
    d.line([(X, 0), (X, out.height)], fill=(0, 255, 0), width=1)
    d.text((X + 2, 2), str(x), fill=(0, 255, 0))
for y in range(y0 - y0 % 25, y1 + 1, 25):
    Y = (y - y0) * zoom
    d.line([(0, Y), (out.width, Y)], fill=(0, 255, 0), width=1)
    d.text((2, Y + 2), str(y), fill=(255, 255, 0))
out.save(f"work/_zoom_{name}_{x0}_{y0}.png")
print("wrote", f"work/_zoom_{name}_{x0}_{y0}.png", out.size)

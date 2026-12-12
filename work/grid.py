"""Print a coordinate grid over a character cut-out so the landmarks can be
read off by eye.

    python work/grid.py batek
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

name = sys.argv[1] if len(sys.argv) > 1 else "batek"
step = int(sys.argv[2]) if len(sys.argv) > 2 else 50

im = Image.open(f"work/assets/{name}.png").convert("RGBA")
a = np.asarray(im).astype(np.float32)
al = a[..., 3:4] / 255.0
bg = np.zeros_like(a)
bg[..., 0] = 255
bg[..., 1] = 0
bg[..., 2] = 255
bg[..., 3] = 255
flat = np.dstack([a[..., :3] * al + bg[..., :3] * (1 - al),
                  np.full(a.shape[:2], 255, np.float32)]).astype(np.uint8)
out = Image.fromarray(flat, "RGBA")
d = ImageDraw.Draw(out)
for x in range(0, out.width, step):
    d.line([(x, 0), (x, out.height)], fill=(0, 255, 0), width=1)
    d.text((x + 2, 2), str(x), fill=(0, 255, 0))
for y in range(0, out.height, step):
    d.line([(0, y), (out.width, y)], fill=(0, 255, 0), width=1)
    d.text((2, y + 2), str(y), fill=(255, 255, 0))
# heavier line every 100
for x in range(0, out.width, 100):
    d.line([(x, 0), (x, out.height)], fill=(0, 255, 255), width=1)
    d.text((x + 2, 18), str(x), fill=(0, 255, 255))
for y in range(0, out.height, 100):
    d.line([(0, y), (out.width, y)], fill=(0, 255, 255), width=1)
    d.text((4, y + 18), str(y), fill=(0, 255, 255))
out.save(f"work/_grid_{name}.png")
print("wrote", f"work/_grid_{name}.png", out.size)

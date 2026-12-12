"""Look at the shirt of Battek and at the fringe next to the arm.

The figure occupies x 751..1261 in the source, so the earlier sample of
x 200..320 was pure background.  This samples the real shirt and the real
fringe, and prints the tone pattern along a row and down a column.
"""
import numpy as np
from PIL import Image

UP = "/tmp/arena-coding-uploads"
a = np.asarray(Image.open(f"{UP}/4d01ab50-2f17-4071-bdd9-a9f4b0e764d2.webp")
               .convert("RGB")).astype(np.float32)
g = a.mean(2)
lo, hi = 193.0, 247.0


def pat(y, x0, x1, label):
    v = g[y, x0:x1]
    s = "".join("L" if abs(t - hi) < 18 else "D" if abs(t - lo) < 18 else "."
                for t in v)
    print(f"\n{label} row {y} x {x0}..{x1}")
    print("  ", s)


def patc(x, y0, y1, label):
    v = g[y0:y1, x]
    s = "".join("L" if abs(t - hi) < 18 else "D" if abs(t - lo) < 18 else "."
                for t in v)
    print(f"\n{label} col {x} y {y0}..{y1}")
    print("  ", s)


# shirt: the torso is roughly x 800..1150, y 250..600
pat(300, 800, 1000, "shirt row")
pat(400, 800, 1000, "shirt row")
patc(900, 250, 450, "shirt column")
patc(1000, 250, 450, "shirt column")

# fringe: the light squares that survive around the right arm, roughly
pat(330, 1180, 1376, "fringe right")
pat(400, 1150, 1376, "fringe right")

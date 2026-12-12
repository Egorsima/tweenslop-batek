"""Why do fringe tiles survive?

Prints, for a horizontal cut through the shirt and through the fringe next
to the arm, the raw greys, so it is clear which greys belong to the shirt
and which to the checker.
"""
import numpy as np
from PIL import Image

UP = "/tmp/arena-coding-uploads"
a = np.asarray(Image.open(f"{UP}/4d01ab50-2f17-4071-bdd9-a9f4b0e764d2.webp")
               .convert("RGB")).astype(np.float32)
g = a.mean(2)
H, W = g.shape
lo, hi = 193.0, 247.0


def show(y, x0, x1, label):
    print(f"\n{label}  row {y}, x {x0}..{x1}")
    vals = g[y, x0:x1]
    s = ""
    for v in vals:
        if abs(v - hi) < 18:
            s += "L"
        elif abs(v - lo) < 18:
            s += "D"
        else:
            s += "."
    print("  ", s)
    print("  ", " ".join(f"{v:.0f}" for v in vals))


# a row through the shirt
show(300, 200, 320, "shirt row")
show(330, 200, 320, "shirt row")
# a row through the fringe next to the right arm
show(330, 1150, 1370, "fringe row right")
show(250, 1100, 1370, "fringe row right")

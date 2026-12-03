"""Look at how the shirt and the checker can be told apart.

The light stripes of the shirt have almost exactly the tone of one of the
checker tiles, so the tone on its own is not enough.  The shape of the
region is: a checker tile is a small square, a shirt stripe is a long
horizontal band.  So the length of the run of the same tone along the row
and along the column separates them cleanly.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

UP = "/tmp/arena-coding-uploads"


def run_len(mask, axis):
    """length of the run of True that ends at every cell"""
    if axis == 1:
        idx = np.arange(mask.shape[1])[None, :] * np.ones((mask.shape[0], 1),
                                                         np.int64)
    else:
        idx = np.arange(mask.shape[0])[:, None] * np.ones((1, mask.shape[1]),
                                                          np.int64)
    last = np.where(mask, -1, idx)
    last = np.maximum.accumulate(last, axis=axis)
    return idx - last


def two_tones(a):
    g = a.mean(2)
    hist, _ = np.histogram(g, bins=256)
    k = np.array([1, 2, 3, 2, 1], float)
    k /= k.sum()
    hist = np.convolve(hist, k, mode="same")
    order = np.argsort(hist)[::-1]
    picks = []
    for i in order:
        if all(abs(float(i) - j) > 25 for j in picks):
            picks.append(float(i))
        if len(picks) == 2:
            break
    return sorted(picks)


def analyse(path, period, box, name, tol=16.0):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    g = a.mean(2)
    lo, hi = two_tones(a)
    L = np.abs(g - hi) < tol
    D = np.abs(g - lo) < tol
    tile = L | D
    rh = np.where(L, run_len(L, 1), run_len(D, 1))
    rv = np.where(L, run_len(L, 0), run_len(D, 0))
    P = period
    shirt = tile & (rh > 1.7 * np.maximum(rv, 4)) & (rh > 1.5 * P)
    print(f"{name}: tones {lo:.0f}/{hi:.0f}  tile px {tile.mean():.3f} "
          f"shirt px {shirt.mean():.3f}")
    x0, y0, x1, y1 = box
    for tag, m in (("tile", tile), ("shirt", shirt)):
        out = a.copy()
        out[m] = (255, 0, 0) if tag == "tile" else (0, 160, 255)
        im = Image.fromarray(out.astype(np.uint8)).crop((x0, y0, x1, y1))
        im = im.resize((im.width * 2, im.height * 2), Image.NEAREST)
        im.save(f"work/rl_{name}_{tag}.png")
    return a, tile, shirt


if __name__ == "__main__":
    analyse(f"{UP}/4d01ab50-2f17-4071-bdd9-a9f4b0e764d2.webp", 22.91,
            (820, 200, 1120, 500), "batek_shirt")
    analyse(f"{UP}/b5664160-427f-444c-bb84-05011c8170e8.webp", 19.83,
            (40, 380, 340, 520), "rais_fist")

"""Character cut-outs from the supplied webp assets.

The backdrop is a checkerboard.  Removing it by its two tones does not
work here, because the light stripes of Battek's shirt have almost exactly
the tone of one of the tiles.

What does work is that the checker is neutral grey - R = G = B to within a
level - and every part of the figure carries a colour cast.  The trousers
are almost black and the teeth are warm, so a pixel belongs to the
backdrop when it is grey, light enough to be a tile, and when there is no
colour around it.

    python work/assets.py
"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage

UP = "/tmp/arena-coding-uploads"
OUT = "work/assets"
os.makedirs(OUT, exist_ok=True)

SAT_MAX = 8.0          # how much colour a pixel may have and stay grey
GREY_MIN = 150.0       # the tiles are 193 and 246, everything darker is cloth


def cutout(path, name, period):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    H, W = a.shape[:2]
    grey = a.mean(2)
    sat = a.max(2) - a.min(2)

    greyish = (sat <= SAT_MAX) & (grey >= GREY_MIN)
    colourful = (~greyish).astype(np.float32)

    # how much colour sits in a small square around every pixel
    r = max(3, int(round(period * 0.30)))
    win = 2 * r + 1
    around = ndimage.uniform_filter(colourful, size=win, mode="constant")
    backdrop = greyish & (around < 0.30)

    # the tiles that touch the figure get one more look with a wider window
    wide = ndimage.uniform_filter(colourful, size=2 * r + 1 + 2 * r,
                                  mode="constant")
    edge = greyish & ~backdrop & (wide < 0.55)
    edge = ndimage.binary_dilation(backdrop, np.ones((3, 3), bool), 2) & edge
    backdrop = backdrop | edge

    F = ~backdrop
    border = np.zeros_like(F)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    F &= ~border

    # keep the largest parts of the figure
    lab, n = ndimage.label(F, np.ones((3, 3), bool))
    if n:
        sizes = ndimage.sum(F, lab, range(1, n + 1))
        keep2 = np.zeros_like(F)
        for i in np.argsort(sizes)[::-1][:4]:
            if sizes[i] > 0.006 * F.size:
                keep2 |= lab == (i + 1)
        F = keep2

    # grey dust that is left inside the figure is dropped
    lab, n = ndimage.label(F, np.ones((3, 3), bool))
    if n:
        sizes = ndimage.sum(F, lab, range(1, n + 1))
        for i in range(n):
            if sizes[i] < 200:
                m = lab == (i + 1)
                if float(greyish[m].mean()) > 0.75:
                    F &= ~m

    # small holes inside the figure are texture, big ones are real gaps
    filled = ndimage.binary_fill_holes(F)
    holes = filled & ~F
    hl, hn = ndimage.label(holes, np.ones((3, 3), bool))
    if hn:
        hs = ndimage.sum(holes, hl, range(1, hn + 1))
        small = np.zeros_like(holes)
        for i in range(hn):
            if hs[i] < 200:
                small |= hl == (i + 1)
        F |= small

    alpha = ndimage.gaussian_filter(F.astype(np.float32), 0.8)
    alpha = np.clip((alpha - 0.32) / 0.42, 0, 1)

    solid = alpha > 0.97
    if solid.any():
        idx = ndimage.distance_transform_edt(~solid, return_distances=False,
                                             return_indices=True)
        rgb = a[idx[0], idx[1]]
    else:
        rgb = a

    ys, xs = np.where(alpha > 0.02)
    y0c, y1c = ys.min(), ys.max() + 1
    x0c, x1c = xs.min(), xs.max() + 1
    rgba = np.dstack([rgb, (alpha * 255).astype(np.uint8)]).astype(np.uint8)
    im = Image.fromarray(rgba, "RGBA").crop((x0c, y0c, x1c, y1c))
    im.save(os.path.join(OUT, name))
    print(f"{name}: {im.size} origin {(x0c, y0c)} greyish {greyish.mean():.3f} "
          f"bg {float(backdrop.mean()):.3f} fg {float(F.mean()):.3f}")

    ov = a.copy()
    ov[backdrop] = (255, 0, 0)
    Image.fromarray(ov.astype(np.uint8)).save(f"work/ov_{name}.png.png")
    return im


if __name__ == "__main__":
    b = cutout(f"{UP}/4d01ab50-2f17-4071-bdd9-a9f4b0e764d2.webp", "batek.png",
               period=22.91)
    r = cutout(f"{UP}/b5664160-427f-444c-bb84-05011c8170e8.webp", "rais.png",
               period=19.83)
    sheet = Image.new("RGB", (1800, 820), (0, 255, 0))
    sheet.paste(b, (20, 20), b)
    sheet.paste(r, (1420, 20), r)
    sheet.save("work/cut_check.png")
    print("ok")

"""Try a few ways of keeping the warp stable and look at the result."""
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig
from rig import Rig

POSE = {"arm_sr_up": -20.0, "arm_sr_fore": 14.0, "arm_sr_hand": 10.0}


def warp(r, pose, scale, blur=None, damp=1.0, iters=3):
    if blur is not None:
        rig.BLUR = blur
        r2 = Rig(r.name)
    else:
        r2 = r
    key = round(scale, 4)
    if not hasattr(r2, '_cache'):
        r2._cache = {}
    if key not in r2._cache:
        w = max(1, int(round(r2.size[0] * scale)))
        h = max(1, int(round(r2.size[1] * scale)))
        src = r2.im.resize((w, h), Image.LANCZOS)
        r2._cache[key] = (src, np.asarray(src).astype(np.float32))
    src, arr = r2._cache[key]
    dxp, dyp = r2.deform(pose)
    dxp = (dxp - r2.gx) * scale
    dyp = (dyp - r2.gy) * scale
    h, w = src.size[1], src.size[0]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    sx = (xx / scale) / rig.GRID
    sy = (yy / scale) / rig.GRID
    ix = sx.copy()
    iy = sy.copy()
    for _ in range(iters):
        ddx = ndimage.map_coordinates(dxp, [iy, ix], order=1, mode="nearest")
        ddy = ndimage.map_coordinates(dyp, [iy, ix], order=1, mode="nearest")
        ix = sx - damp * ddx / rig.GRID
        iy = sy - damp * ddy / rig.GRID
    src_x = np.clip(ix * rig.GRID * scale, 0, w - 1)
    src_y = np.clip(iy * rig.GRID * scale, 0, h - 1)
    out = np.zeros((h, w, 4), np.float32)
    for c in range(4):
        out[..., c] = ndimage.map_coordinates(arr[..., c], [src_y, src_x],
                                              order=1, mode="nearest")
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")


def main():
    r = Rig("batek")
    cases = [
        ("base", dict()),
        ("blur6", dict(blur=6.0)),
        ("blur10", dict(blur=10.0)),
        ("blur16", dict(blur=16.0)),
        ("damp.4", dict(damp=0.4)),
        ("blur10+damp", dict(blur=10.0, damp=0.5)),
    ]
    tiles = []
    for name, kw in cases:
        im = warp(r, POSE, 0.62, **kw)
        bg = Image.new("RGBA", im.size, (255, 0, 255, 255))
        bg.alpha_composite(im)
        tiles.append((name, bg.convert("RGB")))
    w, h = tiles[0][1].size
    sheet = Image.new("RGB", (w * len(tiles), h + 24), (25, 20, 38))
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    for i, (n, im) in enumerate(tiles):
        sheet.paste(im, (i * w, 24))
        d.text((i * w + 6, 6), n, fill=(255, 255, 255))
    sheet.save("work/_sweep.png")
    print("wrote work/_sweep.png", sheet.size)


if __name__ == "__main__":
    main()

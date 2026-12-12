"""The poses and the renderer for the two characters.

A pose is a set of angles, one per bone, in degrees.  The character is
warped into the pose and then put into a scene.

    python work/anim.py [name]      writes a sheet of test poses
"""
import math
import os
import os

import numpy as np
from PIL import Image, ImageDraw

from rig import Rig

# ------------------------------------------------------------------ poses
# "sl" is the arm on the left of the picture, "sr" the one on the right.
POSES = {
    "batek": {
        "rest": {},
        "point": {"arm_sl_up": 26.0, "arm_sl_fore": -12.0, "arm_sl_hand": -8.0,
                  "head": -6.0},
        "wave": {"arm_sr_up": -18.0, "arm_sr_fore": 14.0, "arm_sr_hand": 10.0,
                 "head": 5.0},
        "tilt": {"head": 15.0, "torso": -3.0},
        "lean": {"torso": 9.0, "head": -7.0, "arm_sl_up": 12.0},
        "both": {"arm_sl_up": 24.0, "arm_sl_fore": -12.0,
                 "arm_sr_up": -16.0, "arm_sr_fore": 13.0,
                 "head": -4.0, "torso": -2.0},
    },
    "rais": {
        "rest": {},
        "pump": {"arm_sl_up": 18.0, "arm_sl_fore": -22.0, "arm_sl_hand": -12.0},
        "talk": {"head": -11.0, "arm_sl_fore": -10.0, "torso": 3.0},
        "lean": {"torso": 7.0, "head": 9.0},
        "point": {"arm_sr_fore": 8.0, "arm_sr_hand": 10.0, "head": -5.0},
    },
}


def get_pose(name, key):
    base = POSES[name].get(key, {})
    return dict(base)


def blend(name, a, b, u):
    """mix two poses"""
    pa = get_pose(name, a)
    pb = get_pose(name, b)
    out = {}
    for k in set(pa) | set(pb):
        out[k] = pa.get(k, 0.0) * (1 - u) + pb.get(k, 0.0) * u
    return out


def sheet(name, out_path=None):
    """a picture of every pose, to see what the rig does"""
    rig = Rig(name)
    keys = list(POSES[name])
    scale = 0.62
    tiles = []
    for k in keys:
        im = rig.warp(POSES[name][k], scale=scale)
        tiles.append((k, im))
    w = tiles[0][1].width
    h = tiles[0][1].height
    sheet_im = Image.new("RGB", (w * len(tiles), h + 26), (28, 22, 40))
    d = ImageDraw.Draw(sheet_im)
    for i, (k, im) in enumerate(tiles):
        bg = Image.new("RGBA", im.size, (255, 0, 255, 255))
        bg.alpha_composite(im)
        sheet_im.paste(bg.convert("RGB"), (i * w, 26))
        d.text((i * w + 6, 6), k, fill=(255, 255, 255))
    out_path = out_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), f"_poses_{name}.png")
    sheet_im.save(out_path)
    print("wrote", out_path, sheet_im.size)
    return out_path


if __name__ == "__main__":
    for n in ("batek", "rais"):
        sheet(n)

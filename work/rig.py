"""The puppet rig for the two characters.

Both characters are photographs.  They are not cut into pieces and they are
not pasted back together - that always leaves a hole where a limb used to
be.  Instead a grid of control points is laid over the picture, every
point is tied to the bones by a weight, a pose turns the bones, and the
picture is resampled through the deformed grid.  Nothing is ever missing
and no seam has to be painted in.

The bones of a character are

    torso            the trunk, it leans about the hips
    head             the head, it turns about the neck
    arm_sl_*         the arm on the left of the picture
    arm_sr_*         the arm on the right of the picture
    leg_*            the legs

and each of them owns a piece of the picture.  The piece is described by
the line the bone runs along and by how wide the piece is; the nearer a
point is to a bone, the more that bone owns it.  A few of the pieces are
trimmed with a mask so that the head does not reach for the shoulder and
the arm does not reach for the chest.

    python work/rig.py            writes the diagnostic pictures
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "work", "assets")

# ------------------------------------------------------------------ the
# landmarks, in the pixels of the cut-out
LANDMARKS = {
    "batek": {
        "neck": (205, 205),
        "chest": (212, 380),
        "hip": (215, 600),
        "head_c": (185, 100),
        "head_top": (185, 4),
        "shoulder_sl": (110, 218),
        "elbow_sl": (72, 415),
        "wrist_sl": (52, 505),
        "fist_sl": (30, 550),
        "shoulder_sr": (365, 235),
        "elbow_sr": (458, 425),
        "wrist_sr": (452, 615),
        "hand_sr": (438, 685),
        "hip_sl": (140, 600),
        "knee_sl": (112, 750),
        "hip_sr": (285, 600),
        "knee_sr": (300, 750),
    },
    "rais": {
        "neck": (305, 200),
        "chest": (300, 370),
        "hip": (300, 575),
        "head_c": (310, 92),
        "head_top": (305, 0),
        "shoulder_sl": (250, 265),
        "elbow_sl": (207, 492),
        "wrist_sl": (112, 372),
        "fist_sl": (60, 315),
        "shoulder_sr": (528, 182),
        "elbow_sr": (668, 362),
        "wrist_sr": (430, 412),
        "hand_sr": (345, 398),
        "hip_sl": (200, 600),
        "knee_sl": (90, 674),
        "hip_sr": (400, 600),
        "knee_sr": (420, 674),
    },
}

# ------------------------------------------------------------------ the
# bones.  "axis" is the line the bone runs along, "r" how wide the piece
# of picture it owns is, "mask" trims the piece further.
BONES = {
    "batek": [
        dict(name="torso", parent=None, pivot="hip",
             axis=["hip", "chest", "neck"], r=106.0),
        dict(name="head", parent="torso", pivot="neck",
             axis=["neck", "head_c"], r=100.0,
             mask=lambda x, y: np.clip((238.0 - y) / 26.0, 0, 1)),
        dict(name="arm_sl_up", parent="torso", pivot="shoulder_sl",
             axis=["shoulder_sl", "elbow_sl"], r=32.0),
        dict(name="arm_sl_fore", parent="arm_sl_up", pivot="elbow_sl",
             axis=["elbow_sl", "wrist_sl"], r=25.0),
        dict(name="arm_sl_hand", parent="arm_sl_fore", pivot="wrist_sl",
             axis=["wrist_sl", "fist_sl"], r=22.0),
        dict(name="arm_sr_up", parent="torso", pivot="shoulder_sr",
             axis=["shoulder_sr", "elbow_sr"], r=31.0),
        dict(name="arm_sr_fore", parent="arm_sr_up", pivot="elbow_sr",
             axis=["elbow_sr", "wrist_sr"], r=25.0),
        dict(name="arm_sr_hand", parent="arm_sr_fore", pivot="wrist_sr",
             axis=["wrist_sr", "hand_sr"], r=22.0),
        dict(name="leg_sl", parent="torso", pivot="hip_sl",
             axis=["hip_sl", "knee_sl"], r=66.0),
        dict(name="leg_sr", parent="torso", pivot="hip_sr",
             axis=["hip_sr", "knee_sr"], r=66.0),
    ],
    "rais": [
        dict(name="torso", parent=None, pivot="hip",
             axis=["hip", "chest", "neck"], r=106.0),
        dict(name="head", parent="torso", pivot="neck",
             axis=["neck", "head_c"], r=104.0,
             mask=lambda x, y: np.clip((232.0 - y) / 26.0, 0, 1)),
        dict(name="arm_sl_up", parent="torso", pivot="shoulder_sl",
             axis=["shoulder_sl", "elbow_sl"], r=31.0),
        dict(name="arm_sl_fore", parent="arm_sl_up", pivot="elbow_sl",
             axis=["elbow_sl", "wrist_sl"], r=25.0),
        dict(name="arm_sl_hand", parent="arm_sl_fore", pivot="wrist_sl",
             axis=["wrist_sl", "fist_sl"], r=22.0),
        dict(name="arm_sr_up", parent="torso", pivot="shoulder_sr",
             axis=["shoulder_sr", "elbow_sr"], r=38.0),
        dict(name="arm_sr_fore", parent="arm_sr_up", pivot="elbow_sr",
             axis=["elbow_sr", "wrist_sr"], r=27.0),
        dict(name="arm_sr_hand", parent="arm_sr_fore", pivot="wrist_sr",
             axis=["wrist_sr", "hand_sr"], r=22.0),
        dict(name="leg_sl", parent="torso", pivot="hip_sl",
             axis=["hip_sl", "knee_sl"], r=74.0),
        dict(name="leg_sr", parent="torso", pivot="hip_sr",
             axis=["hip_sr", "knee_sr"], r=74.0),
    ],
}

GRID = 5.0          # the control points are this many pixels apart
BLUR = 10.0         # how wide the border between two bones is
PAD = 0.22          # room around the figure so a limb can swing out


def _dist_to_polyline(px, py, pts):
    """distance of every point to a polyline"""
    d = np.full(px.shape, 1e9, np.float32)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        if L2 < 1e-9:
            continue
        t = ((px - x0) * dx + (py - y0) * dy) / L2
        t = np.clip(t, 0.0, 1.0)
        cx = x0 + t * dx
        cy = y0 + t * dy
        d = np.minimum(d, np.hypot(px - cx, py - cy))
    return d


class Rig:
    """one character, ready to be posed"""

    def __init__(self, name):
        self.name = name
        raw = Image.open(f"{A}/{name}.png").convert("RGBA")
        # the figure is given room around it, so that a limb that swings
        # out is not cut off by the edge of the picture
        w, h = raw.size
        px = int(round(w * PAD))
        py = int(round(h * PAD))
        self.im = Image.new("RGBA", (w + 2 * px, h + 2 * py), (0, 0, 0, 0))
        self.im.alpha_composite(raw, (px, py))
        self.size = self.im.size
        self.pts = {k: (v[0] + px, v[1] + py) for k, v in LANDMARKS[name].items()}
        self.bones = BONES[name]
        self.index = {b["name"]: i for i, b in enumerate(self.bones)}
        self._build()

    # ------------------------------------------------------------------
    def _build(self):
        w, h = self.size
        xs = np.arange(0.0, w + GRID, GRID)
        ys = np.arange(0.0, h + GRID, GRID)
        gx, gy = np.meshgrid(xs, ys)
        self.gx = gx.astype(np.float32)
        self.gy = gy.astype(np.float32)
        self.shape = gx.shape
        n = gx.size

        # the piece of picture every bone owns
        lab = np.zeros(n, np.int32)
        best = np.full(n, 1e9, np.float32)
        for i, b in enumerate(self.bones):
            axis = [self.pts[p] for p in b["axis"]]
            d = _dist_to_polyline(self.gx.ravel(), self.gy.ravel(), axis)
            s = d / b["r"]
            if "mask" in b:
                s = s / np.maximum(b["mask"](self.gx.ravel(), self.gy.ravel()), 1e-3)
            take = s < best
            best = np.where(take, s, best)
            lab = np.where(take, i, lab)

        # soften the borders so that a limb bends instead of tearing
        onehot = np.zeros((len(self.bones), n), np.float32)
        for i in range(len(self.bones)):
            onehot[i] = (lab == i).astype(np.float32)
        sm = ndimage.gaussian_filter(onehot.reshape((len(self.bones),) + self.shape),
                                     sigma=(0.0, BLUR, BLUR))
        sm = sm.reshape((len(self.bones), n))
        tot = sm.sum(0, keepdims=True)
        tot[tot < 1e-6] = 1.0
        self.w = (sm / tot).T.copy()             # (n, nbones)

        # a point that is not on the picture takes the weight of the
        # nearest point that is, so that the field runs on outside
        alpha = np.asarray(self.im)[..., 3] / 255.0
        px = np.clip(self.gx.astype(np.int32), 0, self.size[0] - 1)
        py = np.clip(self.gy.astype(np.int32), 0, self.size[1] - 1)
        solid = alpha[py, px] > 0.35
        if solid.any():
            idx = ndimage.distance_transform_edt(~solid, return_distances=False,
                                                 return_indices=True)
            flat = (idx[0] * self.shape[1] + idx[1]).ravel()
            self.w = self.w[flat, :]

    # ------------------------------------------------------------------
    def matrices(self, pose):
        """the world matrix of every bone for a pose"""
        m = {}
        for b in self.bones:
            ang = math.radians(pose.get(b["name"], 0.0))
            ox, oy = self.pts[b["pivot"]]
            local = np.array([[math.cos(ang), -math.sin(ang), 0.0],
                              [math.sin(ang), math.cos(ang), 0.0],
                              [0.0, 0.0, 1.0]], np.float64)
            local[0, 2] = ox - local[0, 0] * ox - local[0, 1] * oy
            local[1, 2] = oy - local[1, 0] * ox - local[1, 1] * oy
            if b["parent"] is None:
                m[b["name"]] = local
            else:
                # the child hangs off the parent
                m[b["name"]] = m[b["parent"]] @ local
        return m

    # ------------------------------------------------------------------
    def deform(self, pose, mats=None):
        """where every control point ends up"""
        m = mats or self.matrices(pose)
        P = np.stack([self.gx.ravel(), self.gy.ravel(),
                      np.ones(self.gx.size, np.float32)], 1).astype(np.float64)
        out = np.zeros_like(P)
        for i, b in enumerate(self.bones):
            wi = self.w[:, i]
            Mb = m[b["name"]]
            out += wi[:, None] * (P @ Mb.T)
        return out[:, 0].reshape(self.shape), out[:, 1].reshape(self.shape)

    # ------------------------------------------------------------------
    def weights_at(self, x, y):
        """the bone weights at a point of the picture"""
        gx = x / GRID
        gy = y / GRID
        j = int(np.clip(gx, 0, self.shape[1] - 2))
        i = int(np.clip(gy, 0, self.shape[0] - 2))
        fx = gx - j
        fy = gy - i
        w = np.zeros(len(self.bones), np.float64)
        for di, dj, ww in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)),
                           (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
            idx = (i + di) * self.shape[1] + (j + dj)
            w += ww * self.w[idx]
        return w

    # ------------------------------------------------------------------
    def deform_landmarks(self, pose, mats=None):
        """where the landmarks end up, so a figure can be held in place"""
        m = mats or self.matrices(pose)
        out = {}
        for name, (x, y) in self.pts.items():
            w = self.weights_at(x, y)
            p = np.array([x, y, 1.0])
            d = np.zeros(2)
            for i, b in enumerate(self.bones):
                d += w[i] * ((p @ m[b["name"]].T)[:2] - p[:2])
            out[name] = (float(p[0] + d[0]), float(p[1] + d[1]))
        return out

    # ------------------------------------------------------------------
    def warp(self, pose, scale=1.0, out_size=None, mats=None):
        """the character in a pose, drawn at `scale` times its own size"""
        key = round(scale, 4)
        cache = getattr(self, "_cache", None)
        if cache is None:
            cache = self._cache = {}
        if key not in cache:
            w = max(1, int(round(self.size[0] * scale)))
            h = max(1, int(round(self.size[1] * scale)))
            src = self.im.resize((w, h), Image.LANCZOS)
            cache[key] = (src, np.asarray(src))
            # only the last couple of sizes are kept, a big figure takes
            # a lot of memory
            while len(cache) > 2:
                cache.pop(next(iter(cache)))
        src, arr = cache[key]

        dxp, dyp = self.deform(pose, mats)
        dxp = (dxp - self.gx) * scale
        dyp = (dyp - self.gy) * scale
        # the field is built on the control grid, so it has to be sampled
        # back on the picture
        h, w = src.size[1], src.size[0]
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        gx = xx / scale
        gy = yy / scale
        sx = gx / GRID
        sy = gy / GRID
        # the inverse of the warp, found by a couple of steps
        ix = sx.copy()
        iy = sy.copy()
        for _ in range(3):
            ddx = ndimage.map_coordinates(dxp, [iy, ix], order=1, mode="nearest")
            ddy = ndimage.map_coordinates(dyp, [iy, ix], order=1, mode="nearest")
            ix = sx - ddx / GRID
            iy = sy - ddy / GRID
        src_x = np.clip(ix * GRID * scale, 0, w - 1)
        src_y = np.clip(iy * GRID * scale, 0, h - 1)

        out = np.zeros((h, w, 4), np.float32)
        for c in range(4):
            out[..., c] = ndimage.map_coordinates(arr[..., c].astype(np.float32),
                                                  [src_y, src_x],
                                                  order=1, mode="nearest")
        if out_size is not None and out_size != (w, h):
            out = np.asarray(Image.fromarray(out.astype(np.uint8), "RGBA")
                             .resize(out_size, Image.LANCZOS)).astype(np.float32)
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")

    # ------------------------------------------------------------------
    def preview(self, path):
        """a picture of the weights, to see who owns what"""
        pal = [(230, 40, 40), (40, 200, 90), (60, 130, 240), (240, 200, 40),
               (200, 80, 220), (40, 210, 220), (255, 130, 40), (150, 90, 30),
               (120, 200, 120), (200, 120, 160)]
        path = os.path.join(ROOT, path) if not os.path.isabs(path) else path
        w, h = self.size
        out = np.zeros((h, w, 3), np.float32)
        a = np.asarray(self.im).astype(np.float32)
        al = a[..., 3:4] / 255.0
        ny, nx = self.shape
        px = np.clip(np.arange(w) / GRID, 0, nx - 1)
        py = np.clip(np.arange(h) / GRID, 0, ny - 1)
        PX, PY = np.meshgrid(px, py)
        for i in range(len(self.bones)):
            wi = ndimage.map_coordinates(self.w[:, i].reshape(self.shape),
                                         [PY, PX], order=1, mode="nearest")
            out += wi[..., None] * np.array(pal[i % len(pal)], np.float32)
        out = np.clip(out, 0, 255)
        bg = np.zeros((h, w, 3), np.float32)
        bg[..., 0] = 40
        bg[..., 2] = 60
        out = out * al + bg * (1 - al)
        im = Image.fromarray(out.astype(np.uint8))
        d = ImageDraw.Draw(im)
        for name, (x, y) in self.pts.items():
            d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(255, 255, 255))
        im.save(path)
        return path


if __name__ == "__main__":
    for n in ("batek", "rais"):
        r = Rig(n)
        print(n, r.size, "bones:", ", ".join(b["name"] for b in r.bones))
        r.preview(f"work/_w_{n}.png")
        print("   wrote", f"work/_w_{n}.png")

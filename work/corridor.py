"""A Baldi style school corridor, rendered from scratch.

The supplied screenshot of the hallway carries the game interface - the
"0/7 Notebooks" counter, a green bar and a button box - and its carpet
cannot be extended towards the viewer without smearing.  So the corridor is
built here instead, ray by ray, which also gives exact control over where
the doors and the poster sit, and over the depth at which the characters
run.

The palette was measured from the screenshot:

    wall brick     (164, 166, 163)
    carpet         (178, 160, 124)
    blue door      ( 22,  14, 133)
    yellow door    (162, 163,  18)

Geometry, in world units:

    the corridor is 3.0 wide and 3.0 high
    the camera stands 1.6 above the floor and looks down +z
    the doors repeat every 18 units, the far end is a yellow double door
"""
import numpy as np
from PIL import Image, ImageFilter

HALF_W = 1.5          # corridor half width
CORR_H = 3.0          # ceiling height
CAM_Y = 1.6           # camera height
FAR_Z = 72.0          # far end of the corridor
PERIOD = 18.0         # how often the doors repeat

CARPET = np.array([178.0, 160.0, 124.0])
BRICK = np.array([164.0, 166.0, 163.0])
DOOR_BLUE = np.array([22.0, 14.0, 133.0])
DOOR_YELLOW = np.array([162.0, 163.0, 18.0])
CEIL = np.array([198.0, 198.0, 194.0])
POSTER = np.array([70.0, 120.0, 170.0])

# left wall doors at 18k+6, right wall doors at 18k+12, poster at 18k+15
DOOR_L = 6.0
DOOR_R = 12.0
DOOR_LEN = 1.6
POSTER_Z = 15.2


def _hash2(ix, iy, seed):
    n = (ix.astype(np.int64) * 374761393 +
         iy.astype(np.int64) * 668265263 + int(seed) * 1013904223) & 0xFFFFFFFF
    n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def _vnoise(u, v, seed):
    iu = np.floor(u).astype(np.int64)
    iv = np.floor(v).astype(np.int64)
    fu = u - iu
    fv = v - iv
    fu = fu * fu * (3 - 2 * fu)
    fv = fv * fv * (3 - 2 * fv)
    a = _hash2(iu, iv, seed)
    b = _hash2(iu + 1, iv, seed)
    c = _hash2(iu, iv + 1, seed)
    d = _hash2(iu + 1, iv + 1, seed)
    return (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv


def brick_texture(u, v):
    """light grey brick with mortar lines, u along the wall, v upwards"""
    bw, bh = 0.52, 0.24
    row = np.floor(v / bh)
    off = np.where(row % 2 == 0, 0.0, bw / 2)
    col = np.floor((u + off) / bw)
    fu = ((u + off) / bw) % 1.0
    fv = (v / bh) % 1.0
    mortar = (fu < 0.055) | (fu > 0.945) | (fv < 0.10) | (fv > 0.90)
    tint = (_hash2(col.astype(np.int64), row.astype(np.int64), 3) - 0.5)
    base = BRICK[None, :] * (1.0 + 0.10 * tint[:, None])
    grain = (_vnoise(u * 26.0, v * 26.0, 5) - 0.5) * 12.0
    base = base + grain[:, None]
    base = np.where(mortar[:, None], base * 0.82, base)
    return base


def carpet_texture(x, z):
    """tan speckled carpet"""
    n1 = (_vnoise(x * 21.0, z * 21.0, 11) * 0.55 +
          _vnoise(x * 47.0, z * 47.0, 13) * 0.28 +
          _vnoise(x * 103.0, z * 103.0, 17) * 0.17)
    base = CARPET[None, :] * (0.82 + 0.32 * n1[:, None])
    dark = (_vnoise(x * 31.0, z * 31.0, 19) > 0.83)[:, None]
    lite = (_vnoise(x * 23.0, z * 23.0, 23) > 0.89)[:, None]
    base = np.where(dark, base * 0.70, base)
    base = base + np.where(lite, 18.0, 0.0)
    return base


def ceiling_texture(x, z):
    """white speckled ceiling tiles"""
    n = (_vnoise(x * 17.0, z * 17.0, 29) * 0.6 +
         _vnoise(x * 39.0, z * 39.0, 31) * 0.4)
    base = CEIL[None, :] * (0.70 + 0.26 * n[:, None])
    speck = (_vnoise(x * 61.0, z * 61.0, 37) > 0.84)[:, None]
    base = np.where(speck, base * 0.62, base)
    return base


def render_corridor(cam_z=0.0, w=720, h=1280, quality=1.0):
    """draw the corridor as seen from a camera standing at world z = cam_z"""
    cx = w / 2.0
    cy = h * 0.46
    F = 700.0 * (w / 720.0)

    xs = (np.arange(w) - cx) / F
    ys = -(np.arange(h) - cy) / F
    X = xs[None, :]
    Y = ys[:, None]
    Z = np.ones_like(X)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(Y < 0, -CAM_Y / Y, np.inf)
        t_ceil = np.where(Y > 0, (CORR_H - CAM_Y) / Y, np.inf)
        t_left = np.where(X < 0, -HALF_W / X, np.inf)
        t_right = np.where(X > 0, HALF_W / X, np.inf)
        t_far = np.full((h, w), FAR_Z - cam_z)

    t = np.minimum(np.minimum(t_floor, t_ceil),
                   np.minimum(t_left, t_right))
    t = np.minimum(t, t_far)

    px = X * t
    py = CAM_Y + Y * t
    wz = cam_z + t                      # world depth of the hit

    out = np.zeros((h, w, 3), np.float32)

    is_floor = t_floor <= t
    is_ceil = (t_ceil <= t) & ~is_floor
    is_far = (t_far <= t) & ~is_floor & ~is_ceil
    side = np.where(px < 0, -1.0, 1.0)
    is_wall = ~is_floor & ~is_ceil & ~is_far

    # ---- floor ----------------------------------------------------------
    m = is_floor & ~is_far
    if m.any():
        out[m] = carpet_texture(px[m], wz[m])

    # ---- ceiling --------------------------------------------------------
    m = is_ceil & ~is_far
    if m.any():
        out[m] = ceiling_texture(px[m], wz[m])

    # ---- far end: the yellow double doors ------------------------------
    m = is_far
    if m.any():
        fx = px[m]
        fy = py[m]
        door_half = 1.05
        in_door = (np.abs(fx) < door_half) & (fy < 2.35) & (fy > 0.0)
        gap = (np.abs(fx) < 0.05) & in_door
        win = (np.abs(np.abs(fx) - 0.52) < 0.20) & (fy > 1.55) & (fy < 2.05) & in_door
        c = np.where(in_door[..., None], DOOR_YELLOW, BRICK * 0.90)
        c = np.where(gap[..., None], DOOR_YELLOW * 0.55, c)
        c = np.where(win[..., None], np.array([228.0, 236.0, 244.0]), c)
        out[m] = c

    # ---- side walls -----------------------------------------------------
    m = is_wall
    if m.any():
        wx = wz[m]
        wy = py[m]
        ws = side[m]
        tex = brick_texture(wx, wy)
        # blue doors, repeating every PERIOD units
        for base in (DOOR_L, DOOR_R):
            k = np.floor((wx - base) / PERIOD + 0.5)
            zc = base + k * PERIOD
            near = np.abs(wx - zc) < DOOR_LEN / 2
            s_ok = (ws < 0) if base == DOOR_L else (ws > 0)
            hit = near & s_ok & (wy < 2.30)
            if hit.any():
                tex[hit] = DOOR_BLUE
                knob = hit & (np.abs(wy - 1.05) < 0.055) & \
                    (np.abs(wx - (zc + 0.55)) < 0.05)
                tex[knob] = np.array([214.0, 192.0, 58.0])
        # poster on the right wall
        k = np.floor((wx - POSTER_Z) / PERIOD + 0.5)
        zc = POSTER_Z + k * PERIOD
        hit = (np.abs(wx - zc) < 1.2) & (wy > 1.35) & (wy < 2.45) & (ws > 0)
        if hit.any():
            tex[hit] = POSTER
            for row in range(7):
                yy = 1.48 + row * 0.13
                line = hit & (np.abs(wy - yy) < 0.045) & \
                    (np.abs(((wx * 22.0).astype(int) + row * 3) % 2) < 1)
                tex[line] = np.array([228.0, 231.0, 235.0])
        out[m] = tex

    # ---- lighting -------------------------------------------------------
    depth = np.clip(t, 0.4, FAR_Z)
    fade = np.clip(1.0 - 0.28 * (depth / 16.0) ** 0.8, 0.36, 1.0)
    out *= fade[..., None]

    # fluorescent panels on the ceiling
    panel = np.zeros((h, w), bool)
    with np.errstate(invalid="ignore"):
        zc_ = np.where(is_ceil, wz, np.nan)
    rows = np.isfinite(zc_)
    if rows.any():
        zv = np.where(rows, zc_, 0.0)
        panel = rows & (np.abs(((zv + 1.0) % 6.0) - 1.0) < 0.55)
    out[panel] = np.minimum(out[panel] * 1.16 + 26.0, 255.0)

    yy = np.arange(h)[:, None] - h / 2
    xx = np.arange(w)[None, :] - w / 2
    vig = 1.0 - 0.26 * ((xx / (w / 2)) ** 2 + (yy / (h / 2)) ** 2)
    out *= np.clip(vig, 0.62, 1.0)[..., None]

    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    if quality < 1.0:
        img = img.filter(ImageFilter.GaussianBlur(0.5))
    return img


if __name__ == "__main__":
    img = render_corridor()
    img.save("work/assets/corr_bg.png")
    print("wrote work/assets/corr_bg.png", img.size)

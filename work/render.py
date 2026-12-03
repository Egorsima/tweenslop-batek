"""Render the remix.

    python work/render.py [frame numbers to redo]

Structure of the piece, 16.74 s at 30 fps:

    0.00 - 1.55   the original clip opens the video
    1.55 - 3.40   the two characters are introduced in their rooms
    3.40 - 9.60   a montage cut to the beat
    9.60 - 16.74  three passes down a Baldi school corridor

The music runs at 160 BPM, a quarter note is 0.375 s and the first beat
lands at 0.06 s, so every cut in the montage is snapped to that grid.
"""
import os
import math
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corridor as C

W, H = 720, 1280
FPS = 30
DUR = 16.74
NFR = int(math.ceil(DUR * FPS))
A = "work/assets"
OUT = "work/frames"

FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

QUARTER = 0.375
PHASE = 0.06

T_INTRO = 1.55
T_ROOM = 3.40
T_MONT = 9.60
T_END = 16.74

os.makedirs(OUT, exist_ok=True)

_rng = random.Random(20241203)


# ---------------------------------------------------------------- helpers
def ease_out(u):
    u = min(1.0, max(0.0, u))
    return 1.0 - (1.0 - u) ** 3


def ease_in(u):
    u = min(1.0, max(0.0, u))
    return u * u


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def beat_phase(t):
    return ((t - PHASE) / QUARTER) % 1.0


def font(path, size):
    return ImageFont.truetype(path, size)


def to_np(im):
    return np.asarray(im.convert("RGB")).astype(np.float32)


def to_im(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def grade(im, contrast=1.05, sat=1.06, lift=0.0, tint=(1.0, 1.0, 1.0)):
    a = to_np(im) / 255.0
    a = (a - 0.5) * contrast + 0.5 + lift
    a = np.clip(a, 0, 1)
    lum = (a * np.array([0.299, 0.587, 0.114], np.float32)).sum(-1, keepdims=True)
    a = lum + (a - lum) * sat
    a = a * np.array(tint, np.float32)
    return to_im(a * 255.0)


def flash(im, amount, color=(255, 255, 255)):
    if amount <= 0.001:
        return im
    a = to_np(im)
    a = a + (np.array(color, np.float32) - a) * min(1.0, amount)
    return to_im(a)


def chroma(im, px):
    if px < 1:
        return im
    a = np.asarray(im.convert("RGB")).copy()
    a[..., 0] = np.roll(a[..., 0], px, axis=1)
    a[..., 2] = np.roll(a[..., 2], -px, axis=1)
    return Image.fromarray(a)


def vignette(im, strength=0.42):
    a = to_np(im)
    yy = np.arange(H)[:, None] - H / 2
    xx = np.arange(W)[None, :] - W / 2
    m = np.clip(1 - strength * ((xx / (W / 2)) ** 2 + (yy / (H / 2)) ** 2), 0, 1)
    return to_im(a * m[..., None])


def scanlines(im, amount=0.09):
    a = np.asarray(im.convert("RGB")).astype(np.float32)
    a[1::2] *= (1 - amount)
    return to_im(a)


def grain(im, amount=4.5, seed=0):
    rng = np.random.default_rng(seed)
    a = to_np(im)
    a = a + rng.normal(0.0, amount, a.shape[:2])[..., None]
    return to_im(a)


def zoom_blur(im, amount=0.10, steps=5):
    if amount <= 0.002:
        return im
    base = im.convert("RGB")
    acc = np.zeros((H, W, 3), np.float32)
    for i in range(steps):
        k = 1.0 + amount * (i + 1) / steps
        z = base.resize((max(1, int(W * k)), max(1, int(H * k))), Image.BILINEAR)
        x = (z.width - W) // 2
        y = (z.height - H) // 2
        acc += to_np(z.crop((x, y, x + W, y + H)))
    return to_im(acc / steps)


def speed_lines(im, n=90, seed=0, color=(255, 255, 255), alpha=0.55):
    """streaks that run out of the vanishing point of the corridor"""
    rng = random.Random(seed)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cx, cy = W / 2 + rng.uniform(-25, 25), H * 0.46 + rng.uniform(-30, 30)
    for _ in range(n):
        ang = rng.uniform(0, math.tau)
        r0 = rng.uniform(W * 0.18, W * 0.55)
        r1 = r0 + rng.uniform(90, 620)
        wdt = rng.choice([1, 1, 2, 2, 3, 4])
        a = int(255 * alpha * rng.uniform(0.2, 1.0))
        d.line([cx + math.cos(ang) * r0, cy + math.sin(ang) * r0,
                cx + math.cos(ang) * r1, cy + math.sin(ang) * r1],
               fill=color + (a,), width=wdt)
    return Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")


def text_layer(text, size, color=(255, 255, 255), stroke=0,
               stroke_fill=(0, 0, 0), fnt=FONT_B):
    f = font(fnt, size)
    tmp = Image.new("RGBA", (10, 10))
    bb = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=f)
    w = max(1, bb[2] - bb[0])
    h = max(1, bb[3] - bb[1])
    im = Image.new("RGBA", (w + stroke * 2 + 8, h + stroke * 2 + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((4 + stroke - bb[0], 4 + stroke - bb[1]), text, font=f, fill=color,
           stroke_width=stroke, stroke_fill=stroke_fill)
    return im


def draw_text(im, text, xy, size, color=(255, 255, 255), anchor="mm",
              stroke=0, stroke_fill=(0, 0, 0), fnt=FONT_B, shadow=0,
              alpha=255, rot=0.0):
    layer = text_layer(text, size, color, stroke, stroke_fill, fnt)
    if abs(rot) > 0.01:
        layer = layer.rotate(rot, resample=Image.BICUBIC, expand=True)
    if alpha < 255:
        layer.putalpha(layer.split()[3].point(lambda v: v * alpha // 255))
    x, y = xy
    w, h = layer.size
    if anchor == "mm":
        pos = (int(x - w / 2), int(y - h / 2))
    elif anchor == "lm":
        pos = (int(x), int(y - h / 2))
    elif anchor == "rm":
        pos = (int(x - w), int(y - h / 2))
    elif anchor == "mt":
        pos = (int(x - w / 2), int(y))
    elif anchor == "mb":
        pos = (int(x - w / 2), int(y - h))
    else:
        pos = (int(x), int(y))
    base = im.convert("RGBA")
    if shadow:
        sh = Image.new("RGBA", base.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        f = font(fnt, size)
        for ox, oy in ((-shadow, 0), (shadow, 0), (0, -shadow), (0, shadow)):
            sd.text((pos[0] + ox, pos[1] + oy), text, font=f,
                    fill=(0, 0, 0, 190), anchor="lt")
        base = Image.alpha_composite(base, sh)
    base.paste(layer, pos, layer)
    return base.convert("RGB")


# ------------------------------------------------------------- the assets
class Char:
    """a character cut-out and the geometry needed to put it in a scene"""

    def __init__(self, path, head, height_m, cut_h):
        self.im = Image.open(path).convert("RGBA")
        self.head = head          # relative position of the head centre
        self.height_m = height_m  # how tall the whole person is
        self.cut_h = cut_h        # height of the visible part, in metres
        self.px_per_m = self.im.height / cut_h

    def scaled(self, px_per_m):
        k = px_per_m / self.px_per_m
        return self.im.resize((max(1, int(round(self.im.width * k))),
                               max(1, int(round(self.im.height * k)))),
                              Image.LANCZOS)

    def span(self):
        """metres from the head centre down to the bottom of the cut-out"""
        return (1.0 - self.head[1]) * self.cut_h


BATEK = Char(f"{A}/batek.png", (0.355, 0.130), 1.85, 0.92)
RAIS = Char(f"{A}/rais.png", (0.780, 0.135), 1.25, 1.25)
BG_CURTAIN = Image.open(f"{A}/bg_curtain.png").convert("RGB")
BG_SOFA = Image.open(f"{A}/bg_sofa.png").convert("RGB")


def bg_for(ch):
    return BG_CURTAIN if ch == "b" else BG_SOFA


def ken_burns(bg, u, zoom=1.10, dx=0.0, dy=0.0):
    w, h = bg.size
    nw, nh = int(w * zoom), int(h * zoom)
    im = bg.resize((nw, nh), Image.LANCZOS)
    cx = nw / 2 + dx * nw
    cy = nh / 2 + dy * nh
    x0 = max(0, min(nw - w, int(cx - w / 2)))
    y0 = max(0, min(nh - h, int(cy - h / 2)))
    return im.crop((x0, y0, x0 + w, y0 + h))


def place(canvas, sprite, focus, screen_pos, rot=0.0, flip=False,
          squash=1.0, stretch=1.0, alpha=1.0):
    """put a sprite on the canvas so that its focus point lands on screen_pos"""
    im = sprite
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if abs(squash - 1.0) > 1e-3 or abs(stretch - 1.0) > 1e-3:
        im = im.resize((max(1, int(round(im.width * squash))),
                        max(1, int(round(im.height * stretch)))), Image.LANCZOS)
    if abs(rot) > 0.01:
        im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    fx = focus[0] * im.width
    fy = focus[1] * im.height
    if abs(rot) > 0.01:
        a = math.radians(-rot)
        cx = im.width / 2
        cy = im.height / 2
        dx = fx - cx
        dy = fy - cy
        fx = cx + dx * math.cos(a) - dy * math.sin(a)
        fy = cy + dx * math.sin(a) + dy * math.cos(a)
    pos = (int(screen_pos[0] - fx), int(screen_pos[1] - fy))
    if alpha < 1.0:
        im = im.copy()
        im.putalpha(im.split()[3].point(lambda v: int(v * alpha)))
    canvas.paste(im, pos, im)


def scale_for(obj, head_y, bottom, punch=1.0):
    """pixels per metre so the cut-out reaches down to `bottom`"""
    return (bottom - head_y) / obj.span() * punch


# ---------------------------------------------------------------- intro
INTRO_FRAMES = sorted(os.listdir("work/intro")) if os.path.isdir("work/intro") else []


def shot_intro(t):
    u = t / T_INTRO
    idx = min(len(INTRO_FRAMES) - 1, int(t * FPS))
    im = Image.open(f"work/intro/{INTRO_FRAMES[idx]}").convert("RGB")
    z = 1.05 + 0.07 * u
    im = im.resize((int(W * z), int(H * z)), Image.LANCZOS)
    x = (im.width - W) // 2
    y = (im.height - H) // 2
    im = im.crop((x, y, x + W, y + H))
    im = grade(im, contrast=1.10, sat=1.10, tint=(1.02, 0.99, 1.02))
    bp = beat_phase(t)
    im = flash(im, max(0.0, 1.0 - bp * 4.0) * 0.15)
    if 0.20 < t < 1.32:
        k = ease_out((t - 0.20) / 0.45)
        im = draw_text(im, "TWEENSLOP", (W / 2, 360),
                       int(80 * min(1.0, k * 1.3)), color=(255, 255, 255),
                       stroke=7, stroke_fill=(0, 0, 0), anchor="mm")
        if t > 0.34:
            k2 = ease_out((t - 0.34) / 0.40)
            im = draw_text(im, "BATEK   x   RAIS", (W / 2, 455),
                           int(30 * min(1.0, k2 * 1.3)), color=(120, 255, 220),
                           stroke=5, stroke_fill=(0, 0, 0), anchor="mm")
    return im


# --------------------------------------------------------- room intro
def shot_room(t):
    if t < 2.48:
        ch, obj = "b", BATEK
        loc = (t - 1.55) / (2.48 - 1.55)
        name, col = "BATTEK", (120, 255, 220)
    else:
        ch, obj = "r", RAIS
        loc = (t - 2.48) / (3.40 - 2.48)
        name, col = "RAIS", (255, 190, 90)

    bg = bg_for(ch)
    im = ken_burns(bg, loc, zoom=1.13, dx=0.04 * math.sin(loc * 3.0))
    im = grade(im, contrast=1.05, sat=1.05)
    canvas = im.convert("RGBA")

    k = ease_out(min(1.0, loc / 0.32))
    head_y = H * 0.30
    px_m = scale_for(obj, head_y, 1340.0, 1.0 + 0.10 * (1 - k))
    sp = obj.scaled(px_m)
    if ch == "b":
        hx = W * (1.30 - 1.05 * k)
        rot = -3.0 * (1 - k)
        flip = False
    else:
        hx = W * (-0.30 + 1.05 * k)
        rot = 4.0 * (1 - k)
        flip = True
    place(canvas, sp, obj.head, (hx, head_y), rot=rot, flip=flip)

    im = canvas.convert("RGB")
    if 0.10 < loc < 0.80:
        k2 = ease_out((loc - 0.10) / 0.25)
        im = draw_text(im, name, (W / 2, H * 0.83), int(74 * min(1.0, k2 * 1.25)),
                       color=col, stroke=8, stroke_fill=(0, 0, 0), anchor="mm")
    bp = beat_phase(t)
    im = flash(im, max(0.0, 1.0 - bp * 3.4) * 0.13)
    return im


# ------------------------------------------------------------- montage
def build_shots():
    pat = [
        ("b", "close", 1.0, "HELLO!"),
        ("r", "close", 1.0, None),
        ("b", "half", 1.0, None),
        ("r", "half", 1.0, "RULE #1"),
        ("b", "close", 1.0, None),
        ("r", "close", 1.5, "STUPID!"),
        ("b", "tight", 0.5, None),
        ("b", "close", 1.0, "SEE YOU"),
        ("r", "half", 1.0, None),
        ("b", "close", 1.0, None),
        ("r", "tight", 1.0, None),
        ("b", "close", 1.0, "GRAB"),
        ("r", "close", 1.0, None),
        ("b", "half", 1.0, None),
        ("r", "half", 1.0, "LATER!"),
        ("b", "close", 0.5, None),
        ("r", "close", 1.0, None),
    ]
    shots = []
    t = T_ROOM
    for i, (ch, kind, dur, txt) in enumerate(pat):
        shots.append({"t0": t, "t1": t + dur * QUARTER, "ch": ch,
                      "kind": kind, "txt": txt, "i": i})
        t += dur * QUARTER
    return shots


SHOTS = build_shots()

FRAMES = {
    # kind: (head x factor, head y factor, bottom of the cut-out)
    "close": (0.42, 0.30, 1340.0),
    "half": (0.62, 0.40, 1330.0),
    "tight": (0.40, 0.32, 1360.0),
}


def shot_montage(t):
    sh = SHOTS[0]
    for s in SHOTS:
        if s["t0"] <= t < s["t1"]:
            sh = s
            break
    else:
        sh = SHOTS[-1]
    dur = sh["t1"] - sh["t0"]
    u = (t - sh["t0"]) / dur
    ch = sh["ch"]
    obj = BATEK if ch == "b" else RAIS
    bg = bg_for(ch)

    im = ken_burns(bg, u, zoom=1.05 + 0.11 * u)
    im = grade(im, contrast=1.05, sat=1.05)
    canvas = im.convert("RGBA")

    fx, fy, bottom = FRAMES[sh["kind"]]
    if sh["i"] % 2:
        fx = 1.0 - fx
    punch = 1.0 + 0.15 * max(0.0, 1.0 - u / 0.22)
    head_y = H * fy
    px_m = scale_for(obj, head_y, bottom, punch)
    sp = obj.scaled(px_m)
    bob = 7.0 * math.sin(t * 6.0 + sh["i"] * 1.7)
    rot = -2.5 if sh["i"] % 2 == 0 else 2.5
    place(canvas, sp, obj.head, (W * fx, head_y + bob), rot=rot,
          flip=(sh["i"] % 3 == 2))

    im = canvas.convert("RGB")
    if u < 0.10:
        im = flash(im, (0.10 - u) / 0.10 * 0.28)
    bp = beat_phase(t)
    im = flash(im, max(0.0, 1.0 - bp * 3.0) * 0.11)
    if u < 0.06:
        sh_amt = int(3 * (1 - u / 0.06))
        if sh_amt:
            im = im.transform((W, H), Image.AFFINE,
                              (1, 0, _rng.randint(-sh_amt, sh_amt),
                               0, 1, _rng.randint(-sh_amt, sh_amt)),
                              resample=Image.BILINEAR)

    if sh["txt"] and 0.10 < u < 0.88:
        k = ease_out((u - 0.10) / 0.22)
        size = int(94 * min(1.0, k * 1.2))
        col = (120, 255, 220) if ch == "b" else (255, 190, 90)
        im = draw_text(im, sh["txt"], (W / 2, H * 0.76), size, color=col,
                       stroke=9, stroke_fill=(0, 0, 0), anchor="mm", shadow=6)
    return im


# -------------------------------------------------------------- chase
PASSES = [
    # (t0, t1, kind, camera speed)
    (9.60, 12.05, "rush", 3.10),
    (12.05, 14.40, "sitter", 5.40),
    (14.40, 16.74, "charge", 6.20),
]

CORR_W, CORR_H = 360, 640
CAM_Y = 1.6
FOC = 700.0
CX = W / 2.0
CY = H * 0.46


def chase(t):
    p = PASSES[0]
    for q in PASSES:
        if q[0] <= t < q[1]:
            p = q
            break
    else:
        p = PASSES[-1]
    t0, t1, kind, speed = p
    u = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
    cam_z = speed * (t - t0)

    bg = C.render_corridor(cam_z=cam_z, w=CORR_W, h=CORR_H)
    bg = bg.resize((W, H), Image.BILINEAR)
    im = bg.convert("RGBA")

    if kind == "rush":
        # the hallway on its own, then Battek tears through it
        if u > 0.60:
            k = smooth(min(1.0, (u - 0.60) / 0.24))
            head_y = H * 0.30
            px_m = scale_for(BATEK, head_y, 1520.0)
            sp = BATEK.scaled(px_m)
            x = W * (1.18 - 1.55 * k)
            bob = 15.0 * math.sin(t * 11.0)
            place(im, sp, BATEK.head, (x, head_y + bob), rot=-5.0 * k)
        if 0.04 < u < 0.34:
            kk = ease_out((u - 0.04) / 0.12)
            im = draw_text(im, "RUN!", (W / 2, H * 0.24),
                           int(96 * min(1.0, kk * 1.2)), color=(255, 80, 80),
                           stroke=10, stroke_fill=(0, 0, 0), anchor="mm", shadow=7)
    elif kind == "sitter":
        # Rais gives up and sits down on the carpet
        dist = 3.4 - 1.7 * smooth(u)
        px_m = FOC / dist
        sp = RAIS.scaled(px_m)
        hx = CX + FOC * 0.55 / dist
        floor_y = CY + FOC * CAM_Y / dist
        top_y = floor_y - RAIS.height_m * px_m
        hy = top_y + RAIS.head[1] * sp.height
        place(im, sp, RAIS.head, (hx, hy))
        if 0.10 < u < 0.60:
            im = draw_text(im, "RAIS IS DONE", (W / 2, H * 0.17), 52,
                           color=(255, 190, 90), stroke=8, stroke_fill=(0, 0, 0),
                           anchor="mm", shadow=5)
    else:
        # Battek charges straight at the lens
        k = smooth(u)
        head_y = H * (0.34 - 0.05 * k)
        bottom = 1450.0 + 1000.0 * k
        px_m = scale_for(BATEK, head_y, bottom)
        sp = BATEK.scaled(px_m)
        bob = 16.0 * math.sin(t * 10.0)
        place(im, sp, BATEK.head, (CX, head_y + bob), rot=2.5 * math.sin(t * 5.0))
        if 0.20 < u < 0.80:
            kk = ease_out((u - 0.20) / 0.12)
            im = draw_text(im, "RUN!", (W / 2, H * 0.12),
                           int(110 * min(1.0, kk * 1.2)), color=(255, 80, 80),
                           stroke=10, stroke_fill=(0, 0, 0), anchor="mm", shadow=7)
        if u > 0.88:
            im = flash(im, (u - 0.88) / 0.12 * 0.95)

    out = im.convert("RGB")
    sh = 2 + 8 * u
    ox = int(_rng.uniform(-sh, sh))
    oy = int(_rng.uniform(-sh, sh))
    out = out.transform((W, H), Image.AFFINE, (1, 0, ox, 0, 1, oy),
                        resample=Image.BILINEAR)
    out = zoom_blur(out, 0.02 + 0.05 * u)
    out = speed_lines(out, n=44, seed=int(t * 60), alpha=0.10 + 0.20 * u)
    bp = beat_phase(t)
    out = flash(out, max(0.0, 1.0 - bp * 2.6) * 0.15)
    return out


# ------------------------------------------------------------- end card
def shot_end(t):
    u = (t - 16.30) / (T_END - 16.30)
    u = min(1.0, max(0.0, u))
    bg = C.render_corridor(cam_z=40.0, w=CORR_W, h=CORR_H).resize((W, H),
                                                                   Image.BILINEAR)
    im = grade(bg, contrast=1.05, sat=0.55, lift=-0.10)
    dark = Image.new("RGBA", (W, H), (0, 0, 0, int(225 * ease_out(u))))
    im = Image.alpha_composite(im.convert("RGBA"), dark).convert("RGB")
    if u > 0.12:
        k = ease_out((u - 0.12) / 0.35)
        im = draw_text(im, "TWEENSLOP-BATEK", (W / 2, H * 0.46),
                       int(52 * min(1.0, k * 1.25)), color=(255, 255, 255),
                       stroke=7, stroke_fill=(0, 0, 0), anchor="mm")
    if u > 0.42:
        k2 = ease_out((u - 0.42) / 0.3)
        im = draw_text(im, "DO NOT LOOK AT THE RULER", (W / 2, H * 0.56),
                       int(26 * min(1.0, k2 * 1.3)), color=(120, 255, 220),
                       stroke=4, stroke_fill=(0, 0, 0), anchor="mm")
    return im


# ------------------------------------------------------------- assemble
def render_frame(i):
    t = i / FPS
    if t < T_INTRO:
        im = shot_intro(t)
    elif t < T_ROOM:
        im = shot_room(t)
    elif t < T_MONT:
        im = shot_montage(t)
    elif t < 16.30:
        im = chase(t)
    else:
        im = shot_end(t)

    im = vignette(im, 0.40)
    im = scanlines(im, 0.08)
    if t < T_MONT:
        im = grain(im, 2.2, seed=i)
    return im


def main():
    only = None
    if len(sys.argv) > 1:
        only = set(int(a) for a in sys.argv[1:])
    for i in range(NFR):
        path = f"{OUT}/f{i:04d}.png"
        if only is None:
            render_frame(i).save(path)
        elif i in only:
            render_frame(i).save(path)
            print("wrote", path)
        if i % 50 == 0:
            print(f"  frame {i}/{NFR}", flush=True)
    print("frames done:", NFR)


if __name__ == "__main__":
    main()

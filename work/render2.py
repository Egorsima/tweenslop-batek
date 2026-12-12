"""The new release.

The two characters are puppets.  Every frame each of them is warped into a
pose and put into the scene, so nothing on the screen is a still picture.
The words of the dialogue are put into the scene as well, next to whoever
is saying them, and there is no caption bar anywhere in the piece.

    python work/render2.py [frame numbers to redo]
"""
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corridor as C
from rig import Rig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "work", "assets")
OUT = os.path.join(ROOT, "work", "frames2")

W, H = 720, 1280
FPS = 30
DUR = 16.744
NFR = int(round(DUR * FPS))

FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# the beat of the track, measured from the waveform autocorrelation
QUARTER = 0.375
PHASE = 0.3675

T_INTRO = 1.8675
T_ROOM = 3.3675
T_MONT = 9.3675
T_RUSH = 12.3675
T_SIT = 14.3675
T_CHARGE = 16.30
T_END = 16.744

COL_B = (120, 255, 220)
COL_R = (255, 190, 90)

os.makedirs(OUT, exist_ok=True)
_rng = random.Random(20241203)


# ------------------------------------------------------------------ poses
# a pose is a set of bone angles in degrees, see anim.py
P_REST = {}
P_TALK_B = {"head": -7.0, "arm_sl_up": 16.0, "arm_sl_fore": -12.0,
            "torso": -2.0}
P_TALK_R = {"head": -11.0, "arm_sl_fore": -14.0, "torso": 3.0}
P_ANGRY_B = {"head": 9.0, "arm_sl_up": -8.0, "torso": 4.0}
P_POINT_B = {"arm_sl_up": 26.0, "arm_sl_fore": -12.0, "arm_sl_hand": -8.0,
             "head": -6.0}
P_PUMP_R = {"arm_sl_up": 18.0, "arm_sl_fore": -22.0, "arm_sl_hand": -12.0}
P_LEAN_B = {"torso": 9.0, "head": -7.0, "arm_sl_up": 12.0}
P_TILT_B = {"head": 15.0, "torso": -3.0}
P_SIT_R = {"torso": 4.0, "head": -6.0, "arm_sl_fore": -18.0}


def mix(a, b, u):
    out = {}
    for k in set(a) | set(b):
        out[k] = a.get(k, 0.0) * (1 - u) + b.get(k, 0.0) * u
    return out


# ------------------------------------------------------------------ words
# what is said, when, and who says it.  The times come from the
# word-by-word transcript of the supplied clip.  The names of the
# speakers come from the clip itself: the man in the striped shirt is
# BATEK and the man on the couch is Rais.  A word is always put next
# to the person who says it, never next to whoever happens to be the
# most visible one.
LINES = [
    (0.00, 0.90, "b", "Ага, бля!"),
    (2.14, 4.04, "b", "О, бля, сиди, ты во дворе убрался?"),
    (4.24, 5.10, "r", "Да, папа убрался."),
    (5.58, 6.30, "b", "Ураки сделал?"),
    (6.56, 7.14, "r", "Да, сделал."),
    (7.52, 8.76, "b", "А он боросят почистить?"),
    (8.94, 9.92, "r", "Пап, как у нас нет боросят."),
    (10.24, 12.68, "b", "Ты со мной ещё поокрызай-ка, "
                        "я сейчас пойду проверю."),
]


def word_times():
    """every word gets its own slot inside the line it belongs to"""
    out = []
    for t0, t1, who, text in LINES:
        words = text.split()
        lens = np.array([max(3, len(w)) for w in words], float)
        share = lens / lens.sum() * (t1 - t0)
        t = t0
        for w, d in zip(words, share):
            out.append((t, t + d, who, w))
            t += d
    return out


WORDS = word_times()


# ------------------------------------------------------------------ speakers
def speaker_at(t):
    """the one who is talking at this moment of the original clip"""
    for t0, t1, who, _ in LINES:
        if t0 <= t < t1:
            return who
    return None


def snap_beat(t):
    """the nearest line of the beat grid"""
    k = round((t - PHASE) / QUARTER)
    return PHASE + k * QUARTER


def speaker_for_span(s, e, default=None):
    """the one who is talking during the span from s to e"""
    who = speaker_at(s + 1e-4)
    if who is not None:
        return who
    for t0, t1, w, _ in LINES:
        if t0 < e and s < t1:
            return w
    return default


def speaker_segments(t0, t1, default="b"):
    """who is on the screen over a stretch of the clip

    the cuts fall where the original clip changes speaker, so that a
    word always lands next to the person who says it
    """
    marks = [t0]
    for a, b, who, _ in LINES:
        if t0 < a < t1:
            marks.append(snap_beat(a))
    marks.append(t1)
    marks = sorted(set(marks))
    segs = []
    for i in range(len(marks) - 1):
        s, e = marks[i], marks[i + 1]
        who = speaker_for_span(s, e)
        if who is None:
            who = segs[-1][2] if segs else default
        if segs and segs[-1][2] == who:
            segs[-1] = (segs[-1][0], e, who)
        else:
            segs.append((s, e, who))
    return segs


# ------------------------------------------------------------------ helpers
def ease_out(u):
    u = min(1.0, max(0.0, u))
    return 1.0 - (1.0 - u) ** 3


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def beat_phase(t):
    return ((t - PHASE) / QUARTER) % 1.0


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


def ken_burns(bg, u, zoom=1.10, dx=0.0, dy=0.0):
    w, h = bg.size
    nw, nh = int(w * zoom), int(h * zoom)
    im = bg.resize((nw, nh), Image.LANCZOS)
    cx = nw / 2 + dx * nw
    cy = nh / 2 + dy * nh
    x0 = max(0, min(nw - w, int(cx - w / 2)))
    y0 = max(0, min(nh - h, int(cy - h / 2)))
    return im.crop((x0, y0, x0 + w, y0 + h))


# ------------------------------------------------------------------ text
def text_layer(text, size, color=(255, 255, 255), stroke=0,
               stroke_fill=(0, 0, 0), fnt=FONT_B, rot=0.0, shadow=0):
    f = ImageFont.truetype(fnt, size)
    tmp = Image.new("RGBA", (10, 10))
    bb = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=f)
    w = max(1, bb[2] - bb[0])
    h = max(1, bb[3] - bb[1])
    im = Image.new("RGBA", (w + stroke * 2 + 40, h + stroke * 2 + 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    ox = 20 + stroke - bb[0]
    oy = 20 + stroke - bb[1]
    if shadow:
        for sx, sy in ((-shadow, 0), (shadow, 0), (0, -shadow), (0, shadow),
                       (-shadow, -shadow), (shadow, shadow)):
            d.text((ox + sx, oy + sy), text, font=f, fill=(0, 0, 0, 190),
                   stroke_width=stroke, stroke_fill=(0, 0, 0, 190))
    d.text((ox, oy), text, font=f, fill=color, stroke_width=stroke,
           stroke_fill=stroke_fill)
    if abs(rot) > 0.01:
        im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    return im


def paste_text(canvas, layer, xy, anchor="mm", alpha=255):
    if alpha < 255:
        layer = layer.copy()
        layer.putalpha(layer.split()[3].point(lambda v: v * alpha // 255))
    w, h = layer.size
    x, y = xy
    if anchor == "mm":
        pos = (int(x - w / 2), int(y - h / 2))
    elif anchor == "lm":
        pos = (int(x), int(y - h / 2))
    elif anchor == "rm":
        pos = (int(x - w), int(y - h / 2))
    elif anchor == "mt":
        pos = (int(x - w / 2), int(y))
    else:
        pos = (int(x), int(y))
    base = canvas.convert("RGBA")
    base.paste(layer, pos, layer)
    return base


# ------------------------------------------------------------------ the cast
RIGS = {"b": Rig("batek"), "r": Rig("rais")}
BG_CURTAIN = Image.open(f"{A}/bg_curtain.png").convert("RGB")
BG_SOFA = Image.open(f"{A}/bg_sofa.png").convert("RGB")


def bg_for(ch):
    return BG_CURTAIN if ch == "b" else BG_SOFA


def draw_char(canvas, ch, pose, hip, scale, rot=0.0, flip=False, alpha=1.0):
    """put a puppet into the scene

    `hip` is where the pelvis of the figure has to land, `scale` how big
    it is compared with the picture it came from.
    """
    rig = RIGS[ch]
    mats = rig.matrices(pose)
    im = rig.warp(pose, scale=scale, mats=mats)
    marks = rig.deform_landmarks(pose, mats)

    hx, hy = marks["hip"][0] * scale, marks["hip"][1] * scale
    hdx, hdy = marks["head_c"][0] * scale, marks["head_c"][1] * scale
    ttx, tty = marks["head_top"][0] * scale, marks["head_top"][1] * scale
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
        hx = im.size[0] - hx
        hdx = im.size[0] - hdx
        ttx = im.size[0] - ttx

    if abs(rot) > 0.01:
        w0, h0 = im.size
        a = math.radians(rot)
        rx, ry = hx - w0 / 2.0, hy - h0 / 2.0
        tx, ty = hdx - w0 / 2.0, hdy - h0 / 2.0
        im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
        w1, h1 = im.size
        hx = w1 / 2.0 + rx * math.cos(a) + ry * math.sin(a)
        hy = h1 / 2.0 - rx * math.sin(a) + ry * math.cos(a)
        hdx = w1 / 2.0 + tx * math.cos(a) + ty * math.sin(a)
        hdy = h1 / 2.0 - tx * math.sin(a) + ty * math.cos(a)
        tx, ty = ttx - w0 / 2.0, tty - h0 / 2.0
        ttx = w1 / 2.0 + tx * math.cos(a) + ty * math.sin(a)
        tty = h1 / 2.0 - tx * math.sin(a) + ty * math.cos(a)

    ax, ay = hip
    pos = (int(ax - hx), int(ay - hy))
    if alpha < 1.0:
        im = im.copy()
        im.putalpha(im.split()[3].point(lambda v: int(v * alpha)))
    canvas.paste(im, pos, im)
    head = (pos[0] + hdx, pos[1] + hdy)
    top = (pos[0] + ttx, pos[1] + tty)
    return head, top


# ------------------------------------------------------------------ the words
def word_layers(t):
    """every word that is on the screen at this moment, ready to paste

    each one carries the colour of the person who says it, so that the
    picture itself shows who a word belongs to
    """
    out = []
    for t0, t1, who, word in WORDS:
        if not (t0 - 0.02 <= t < t1 + 0.10):
            continue
        age = t - t0
        left = t1 - t
        k = ease_out(min(1.0, age / 0.09))
        a = 255
        if left < 0.12:
            a = int(255 * max(0.0, left / 0.12))
        size = int(66 * (0.74 + 0.26 * k))
        col = COL_B if who == "b" else COL_R
        # the word floats on its own: a thick edge in the colour of the
        # speaker and the letters on top
        edge = text_layer(word, size, color=col, stroke=11, stroke_fill=col)
        face = text_layer(word, size, color=(255, 255, 255), stroke=2,
                          stroke_fill=(24, 18, 30))
        edge.alpha_composite(face)
        # a soft shadow so the word sits above the picture
        shadow = Image.new("RGBA", edge.size, (0, 0, 0, 0))
        shadow.paste((0, 0, 0, 150), (5, 7), edge.split()[3])
        img = Image.new("RGBA", edge.size, (0, 0, 0, 0))
        img.alpha_composite(shadow)
        img.alpha_composite(edge)
        out.append((word, who, col, a, img))
    return out


def word_place(who, img, anchors):
    """where a word goes, next to the person who says it"""
    anchor = anchors.get(who)
    if anchor is None:
        # nobody who says this is on the screen, so the word goes to
        # the half of the frame that is free
        others = [v[0][0] for v in anchors.values()]
        if others:
            mx = sum(others) / len(others)
            side = 1.0 if mx < W * 0.5 else -1.0
            pos = (W * 0.5 + side * W * 0.28, H * 0.13)
        else:
            pos = (W * 0.5, H * 0.13)
    else:
        (ax, ay), (tx, ty) = anchor
        side = -1.0 if ax > W * 0.5 else 1.0
        pos = (ax + side * 30, ty - 52)
        if pos[1] < 100:
            pos = (ax, ay + 240)
    # keep the whole word inside the frame
    half = img.size[0] / 2.0
    margin = 18.0
    pos = (min(max(pos[0], half + margin), W - half - margin),
           min(max(pos[1], img.size[1] / 2.0 + margin), H - 120))
    return pos, anchor


def draw_words(canvas, t, anchors):
    """the words of the dialogue, put into the scene"""
    for word, who, col, a, img in word_layers(t):
        pos, _ = word_place(who, img, anchors)
        canvas = paste_text(canvas, img, pos, "mm", a)
    return canvas


# ------------------------------------------------------------------ the shots
def _intro_frames():
    """the opening frames of the clip, in order

    only the i###.png files, so that a contact sheet left in the
    folder cannot slip in
    """
    d = os.path.join(ROOT, "work", "intro")
    if not os.path.isdir(d):
        return []
    fs = [f for f in os.listdir(d)
          if f.startswith("i") and f.endswith(".png") and f[1:-4].isdigit()]
    return sorted(fs, key=lambda s: int(s[1:-4]))


INTRO_FRAMES = _intro_frames()


def _skin(a):
    """the skin coloured pixels of a picture"""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = (r > 90) & (r < 240) & (r > g + 10) & (g > b) & (r - b > 18)
    return ndimage.binary_opening(m, np.ones((3, 3)))


def face_center(im):
    """where the head of the man in the picture is

    the beret is the only wide and flat dark thing in the picture and
    the face sits right under it.  The skin is no use here, the wall
    behind the curtain is pink.
    """
    a = np.asarray(im.convert("RGB")).astype(np.float32)
    m = (a[..., 0] < 78) & (a[..., 1] < 78) & (a[..., 2] < 86)
    m = ndimage.binary_opening(m, np.ones((3, 3)))
    lab, n = ndimage.label(m)
    best = None
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 110:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        w, h = x1 - x0, y1 - y0
        if w < 24 or h > 140 or w < 1.3 * max(1, h):
            continue
        if best is None or len(xs) > best[0]:
            best = (len(xs), x0, y0, x1, y1)
    if best is None:
        return None
    _, x0, y0, x1, y1 = best
    # the face is under the beret, and the crown of the head is its top
    return (x0 + x1) / 2.0, y1 + 0.35 * (y1 - y0), y0


def shot_intro(t):
    src = Image.open(os.path.join(ROOT, "work", "intro",
                                  INTRO_FRAMES[min(len(INTRO_FRAMES) - 1,
                                                   int(t * FPS))])).convert("RGB")
    # where the face is in the original frame, so that the first words
    # can be put next to the man who says them
    face = face_center(src)
    z = 1.05 + 0.09 * (t / T_INTRO)
    im = src.resize((int(W * z), int(H * z)), Image.LANCZOS)
    x = (im.width - W) // 2
    y = (im.height - H) // 2
    im = im.crop((x, y, x + W, y + H))
    im = grade(im, contrast=1.10, sat=1.10, tint=(1.02, 0.99, 1.02))
    bp = beat_phase(t)
    im = flash(im, max(0.0, 1.0 - bp * 4.0) * 0.15)
    canvas = im.convert("RGBA")
    anchors = {}
    if face is not None:
        hx = face[0] * z - x
        hy = face[1] * z - y
        ty = face[2] * z - y
        anchors["b"] = ((hx, hy), (hx, ty))
    if 0.98 < t < T_INTRO - 0.10:
        k = ease_out((t - 0.98) / 0.40)
        layer = text_layer("TWEENSLOP", int(84 * min(1.0, k * 1.25)),
                           color=(255, 255, 255), stroke=8, stroke_fill=(0, 0, 0))
        canvas = paste_text(canvas, layer, (W / 2, 400), "mm")
        if t > 1.22:
            k2 = ease_out((t - 1.22) / 0.38)
            layer = text_layer("BATEK  x  RAIS", int(32 * min(1.0, k2 * 1.3)),
                               color=COL_B, stroke=6, stroke_fill=(0, 0, 0))
            canvas = paste_text(canvas, layer, (W / 2, 492), "mm")
    return canvas.convert("RGB"), anchors


ROOM_SEGS = speaker_segments(T_INTRO, T_ROOM, "b")


def shot_room(t):
    """the room of the clip, and the one who is talking is on the screen"""
    seg = ROOM_SEGS[-1]
    for s0, e0, who0 in ROOM_SEGS:
        if s0 <= t < e0:
            seg = (s0, e0, who0)
            break
    s0, e0, ch = seg
    u = (t - s0) / max(1e-6, e0 - s0)

    k = ease_out(min(1.0, u / 0.30))
    im = ken_burns(bg_for(ch), u, zoom=1.13, dx=0.04 * math.sin(u * 3.0))
    im = grade(im, contrast=1.05, sat=1.05)
    canvas = im.convert("RGBA")

    if ch == "b":
        scale = 1.25
        hip = (W * (1.30 - 1.00 * k), 1310.0)
        pose = mix(P_REST, P_TALK_B, smooth(min(1.0, (u - 0.25) / 0.6)))
        rot = -3.0 * (1 - k)
    else:
        scale = 1.15
        hip = (W * (-0.30 + 1.00 * k), 1265.0)
        pose = mix(P_REST, P_TALK_R, smooth(min(1.0, (u - 0.25) / 0.6)))
        rot = 4.0 * (1 - k)
    pose = dict(pose)
    pose["torso"] = pose.get("torso", 0.0) + 1.6 * math.sin(t * 6.0)
    pose["head"] = pose.get("head", 0.0) + 2.4 * math.sin(t * 4.7 + 0.8)
    head, top = draw_char(canvas, ch, pose, hip, scale, rot=rot)
    anchors = {ch: (head, top)}
    canvas = canvas.convert("RGB")
    bp = beat_phase(t)
    im = flash(canvas, max(0.0, 1.0 - bp * 3.4) * 0.13)
    return im, anchors


# every beat of the montage: the framing, and the pose each of the two
# would strike if they were the one on the screen.  Who is on the
# screen is decided by the clip - it is the one who is talking.
MONTAGE = [
    ("close", P_POINT_B, P_TALK_R),
    ("close", P_REST,   P_TALK_R),
    ("half",  P_LEAN_B, P_TALK_R),
    ("close", P_REST,   P_TALK_R),
    ("close", P_POINT_B, P_PUMP_R),
    ("tight", P_REST,   P_PUMP_R),
    ("tight", P_TILT_B, P_PUMP_R),
    ("close", P_ANGRY_B, P_TALK_R),
    ("half",  P_REST,   P_TALK_R),
    ("close", P_REST,   P_PUMP_R),
    ("tight", P_PUMP_R, P_REST),
    ("close", P_POINT_B, P_TALK_R),
    ("half",  P_REST,   P_TALK_R),
    ("close", P_POINT_B, P_PUMP_R),
    ("half",  P_TALK_B, P_REST),
    ("close", P_REST,   P_TALK_R),
]

FRAMES = {
    # kind: (scale, hip x factor, head y)
    "close": (1.70, 0.44, 400.0),
    "half": (1.25, 0.58, 290.0),
    "tight": (1.95, 0.46, 470.0),
}


def montage_char(idx):
    """the one on the screen during this beat of the montage"""
    b0 = T_ROOM + idx * QUARTER
    b1 = b0 + QUARTER
    who = speaker_for_span(b0, b1)
    if who is None:
        who = "b" if idx % 2 == 0 else "r"
    return who


def montage_gesture(idx, ch):
    """the pose the character strikes in this beat"""
    return MONTAGE[idx][1] if ch == "b" else MONTAGE[idx][2]


def shot_montage(t):
    idx = int((t - T_ROOM) / QUARTER)
    idx = max(0, min(len(MONTAGE) - 1, idx))
    kind = MONTAGE[idx][0]
    ch = montage_char(idx)
    u = ((t - T_ROOM) / QUARTER) - idx
    # the pose carries on from the beat before when it is the same
    # person on the screen, otherwise the cut starts again from rest
    pa = P_REST
    if idx > 0 and montage_char(idx - 1) == ch:
        pa = montage_gesture(idx - 1, ch)
    pb = montage_gesture(idx, ch)
    bg = bg_for(ch)
    im = ken_burns(bg, u, zoom=1.05 + 0.13 * u)
    im = grade(im, contrast=1.05, sat=1.05)
    canvas = im.convert("RGBA")

    scale, fx, hy = FRAMES[kind]
    if idx % 2:
        fx = 1.0 - fx
    # the head lands where the framing wants it, the pelvis follows
    rig = RIGS[ch]
    hx0, hy0 = rig.pts["head_c"]
    hx1, hy1 = rig.pts["hip"]
    hy = hy + math.hypot(hx1 - hx0, hy1 - hy0) * scale
    pose = mix(pa, pb, ease_out(u))
    pose = dict(pose)
    # the figure is never quite still
    pose["torso"] = pose.get("torso", 0.0) + 2.0 * math.sin(t * 6.2 + idx)
    pose["head"] = pose.get("head", 0.0) + 3.0 * math.sin(t * 5.1 + idx * 1.7)
    bob = 8.0 * math.sin(t * 6.0 + idx * 1.7)
    hip = (W * fx, hy + bob)
    rot = -2.0 if idx % 2 == 0 else 2.0
    head, top = draw_char(canvas, ch, pose, hip, scale, rot=rot,
                          flip=(idx % 5 == 2))
    anchors = {ch: (head, top)}

    canvas = canvas.convert("RGB")
    if u < 0.10:
        canvas = flash(canvas, (0.10 - u) / 0.10 * 0.26)
    bp = beat_phase(t)
    canvas = flash(canvas, max(0.0, 1.0 - bp * 3.0) * 0.11)
    if u < 0.06:
        sh_amt = int(3 * (1 - u / 0.06))
        if sh_amt:
            canvas = canvas.transform((W, H), Image.AFFINE,
                                      (1, 0, _rng.randint(-sh_amt, sh_amt),
                                       0, 1, _rng.randint(-sh_amt, sh_amt)),
                                      resample=Image.BILINEAR)
    return canvas, anchors


CORR_W, CORR_H = 360, 640
CAM_Y = 1.6
FOC = 700.0
CX = W / 2.0
CY = H * 0.46

# the beat where the chase changes hands: Rais is talking before it and
# BATEK after it
RUSH_CUT = snap_beat(10.24)


def shot_chase(t):
    if t < T_RUSH:
        kind, t0, t1 = "rush", T_MONT, T_RUSH
    elif t < T_SIT:
        kind, t0, t1 = "sitter", T_RUSH, T_SIT
    else:
        kind, t0, t1 = "charge", T_SIT, T_CHARGE
    u = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
    speed = {"rush": 3.10, "sitter": 5.40, "charge": 6.20}[kind]

    bg = C.render_corridor(cam_z=speed * (t - t0), w=CORR_W, h=CORR_H)
    bg = bg.resize((W, H), Image.BILINEAR)
    canvas = bg.convert("RGBA")
    anchors = {}

    if kind == "rush":
        if t < RUSH_CUT:
            # Rais is the one talking, he runs down the hall
            ua = (t - T_MONT) / (RUSH_CUT - T_MONT)
            pose = dict(mix(P_REST, P_PUMP_R, smooth(min(1.0, ua / 0.22))))
            pose["arm_sl_fore"] = pose.get("arm_sl_fore", 0.0) + 15.0 * math.sin(t * 12.0)
            pose["arm_sr_fore"] = pose.get("arm_sr_fore", 0.0) + 15.0 * math.sin(t * 12.0 + 1.2)
            pose["torso"] = pose.get("torso", 0.0) + 3.0 * math.sin(t * 12.0)
            scale = 1.45
            head_x = W * (0.80 - 0.64 * ease_out(min(1.0, ua / 0.85)))
            head, top = draw_char(canvas, "r", pose,
                                  (head_x - 10.0 * scale, 1310.0), scale)
            anchors["r"] = (head, top)
        else:
            # BATEK comes after him, and he talks the whole way
            ub = (t - RUSH_CUT) / (T_RUSH - RUSH_CUT)
            enter = smooth(min(1.0, ub / 0.08))
            run = smooth(min(1.0, max(0.0, (ub - 0.08) / 0.92)))
            scale = 1.42 + 0.44 * run
            head_x = W * (0.88 - 0.40 * enter - 0.26 * run)
            pose = dict(mix(P_REST, P_TALK_B, smooth(min(1.0, ub / 0.30))))
            pose["arm_sl_up"] = pose.get("arm_sl_up", 0.0) + 14.0 * math.sin(t * 12.0)
            pose["arm_sr_up"] = pose.get("arm_sr_up", 0.0) + 14.0 * math.sin(t * 12.0 + 1.4)
            pose["torso"] = pose.get("torso", 0.0) + 4.0 * math.sin(t * 12.0)
            head, top = draw_char(canvas, "b", pose,
                                  (head_x + 30.0 * scale, 1340.0 - 10.0 * run),
                                  scale, rot=-3.0)
            anchors["b"] = (head, top)
    elif kind == "sitter":
        # BATEK says he will go and look, and then walks off; Rais has
        # given up and sits down
        leave = smooth(min(1.0, max(0.0, (u - 0.16) / 0.30)))
        if u < 0.46:
            pose = dict(mix(P_TALK_B, P_REST, leave))
            pose["arm_sr_up"] = pose.get("arm_sr_up", 0.0) + 10.0 * math.sin(t * 9.0)
            pose["torso"] = pose.get("torso", 0.0) + 3.0 * math.sin(t * 9.0)
            scale = 1.86
            head_x = W * (0.23 - 0.26 * leave)
            head, top = draw_char(canvas, "b", pose,
                                  (head_x + 30.0 * scale, 1330.0), scale)
            anchors["b"] = (head, top)
        k = smooth(u)
        scale = 0.80 + 0.55 * k
        pose = mix(P_SIT_R, P_TALK_R, smooth(min(1.0, u / 0.5)))
        pose = dict(pose)
        pose["head"] = pose.get("head", 0.0) + 3.0 * math.sin(t * 4.2)
        pose["arm_sl_fore"] = pose.get("arm_sl_fore", 0.0) + 12.0 * math.sin(t * 5.5)
        pose["torso"] = pose.get("torso", 0.0) + 2.0 * math.sin(t * 3.1)
        hip = (CX + 70.0 - 20.0 * k, 1090.0 + 70.0 * k)
        head, top = draw_char(canvas, "r", pose, hip, scale)
        anchors["r"] = (head, top)
    else:
        k = smooth(u)
        pose = mix(P_TALK_B, P_REST, 1.0 - k)
        pose = dict(pose)
        pose["arm_sl_up"] = pose.get("arm_sl_up", 0.0) + 13.0 * math.sin(t * 12.0)
        pose["torso"] = pose.get("torso", 0.0) + 5.0 * math.sin(t * 12.0)
        head, top = draw_char(canvas, "b", pose, (CX, 1330.0), 1.55 + 0.55 * k)
        anchors["b"] = (head, top)

    canvas = canvas.convert("RGB")
    sh = 2 + 8 * u
    ox = int(_rng.uniform(-sh, sh))
    oy = int(_rng.uniform(-sh, sh))
    canvas = canvas.transform((W, H), Image.AFFINE, (1, 0, ox, 0, 1, oy),
                              resample=Image.BILINEAR)
    canvas = zoom_blur(canvas, 0.02 + 0.05 * u)
    canvas = speed_lines(canvas, n=44, seed=int(t * 60), alpha=0.10 + 0.20 * u)
    bp = beat_phase(t)
    canvas = flash(canvas, max(0.0, 1.0 - bp * 2.6) * 0.15)
    return canvas, anchors


def shot_end(t):
    u = min(1.0, max(0.0, (t - T_CHARGE) / (T_END - T_CHARGE)))
    bg = C.render_corridor(cam_z=40.0, w=CORR_W, h=CORR_H)
    bg = bg.resize((W, H), Image.BILINEAR)
    im = grade(bg, contrast=1.05, sat=0.55, lift=-0.10)
    dark = Image.new("RGBA", (W, H), (0, 0, 0, int(225 * ease_out(u))))
    canvas = Image.alpha_composite(im.convert("RGBA"), dark).convert("RGB")
    if u > 0.10:
        k = ease_out((u - 0.10) / 0.35)
        layer = text_layer("TWEENSLOP-BATEK", int(54 * min(1.0, k * 1.25)),
                           color=(255, 255, 255), stroke=7, stroke_fill=(0, 0, 0))
        canvas = paste_text(canvas, layer, (W / 2, H * 0.46), "mm")
    if u > 0.40:
        k2 = ease_out((u - 0.40) / 0.30)
        layer = text_layer("DO NOT LOOK AT THE RULER",
                           int(26 * min(1.0, k2 * 1.3)), color=COL_B,
                           stroke=4, stroke_fill=(0, 0, 0))
        canvas = paste_text(canvas, layer, (W / 2, H * 0.56), "mm")
    return canvas.convert("RGB"), {}


# ------------------------------------------------------------------ assemble
def render_frame(i):
    t = i / FPS
    if t < T_INTRO:
        im, anchors = shot_intro(t)
    elif t < T_ROOM:
        im, anchors = shot_room(t)
    elif t < T_MONT:
        im, anchors = shot_montage(t)
    elif t < T_CHARGE:
        im, anchors = shot_chase(t)
    else:
        im, anchors = shot_end(t)

    canvas = draw_words(im.convert("RGBA"), t, anchors)
    im = canvas.convert("RGB")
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
        path = os.path.join(OUT, f"f{i:04d}.png")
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

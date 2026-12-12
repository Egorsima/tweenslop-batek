"""Look at the finished piece.

A contact sheet of the frames and a check that the words on the screen
land on the words that are being said.

    python work/qc.py
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "work"))

FRAMES = os.path.join(ROOT, "work", "frames2")
OUT = os.path.join(ROOT, "work", "qc")
os.makedirs(OUT, exist_ok=True)


def sheet(step=8, cols=8, name="sheet.png"):
    files = sorted(f for f in os.listdir(FRAMES) if f.endswith(".png"))
    picks = files[::step]
    tw = 180
    th = int(tw * 1280 / 720)
    rows = (len(picks) + cols - 1) // cols
    im = Image.new("RGB", (cols * tw, rows * th), (18, 16, 24))
    d = ImageDraw.Draw(im)
    for i, f in enumerate(picks):
        t = Image.open(os.path.join(FRAMES, f)).resize((tw, th), Image.LANCZOS)
        x, y = (i % cols) * tw, (i // cols) * th
        im.paste(t, (x, y))
        d.text((x + 3, y + 3), f"{int(f[1:5])/30:5.2f}", fill=(255, 255, 0))
    im.save(os.path.join(OUT, name))
    print("wrote", os.path.join(OUT, name), im.size, len(picks), "frames")
    return im


def word_check():
    """are the words on the screen where the voice is?"""
    from render2 import WORDS
    from scipy.io import wavfile
    from scipy import signal, ndimage
    sr, x = wavfile.read(os.path.join(ROOT, "work", "_clipaudio.wav"))
    x = x.astype(np.float32) / 32768.0
    if x.ndim > 1:
        x = x.mean(1)
    b, a = signal.butter(4, 300 / (sr / 2), btype="highpass")
    x = signal.lfilter(b, a, x)
    b, a = signal.butter(4, 3500 / (sr / 2), btype="lowpass")
    x = signal.lfilter(b, a, x)
    env = np.abs(signal.hilbert(x)).astype(np.float32)
    env = signal.medfilt(env, 401)
    env = ndimage.uniform_filter1d(env, 2201)
    env = env / (env.max() + 1e-9)
    bad = 0
    for t0, t1, who, w in WORDS:
        i0, i1 = int(t0 * sr), int(t1 * sr)
        seg = env[i0:i1]
        near = env[max(0, i0 - int(0.25 * sr)):i1 + int(0.25 * sr)]
        level = float(seg.mean())
        print(f"  {t0:6.2f}-{t1:6.2f} {who} {w:<16s} voice {level:.3f}")
        if level < 0.05:
            bad += 1
    print(f"  {len(WORDS)} words, {bad} of them with no voice under them")
    return bad


if __name__ == "__main__":
    sheet()
    print("words against the voice")
    word_check()

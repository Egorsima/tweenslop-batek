"""Work out who is talking when, and where the faces are.

Two things are looked at:

* the mouth of whoever is on the screen - the face is found by its skin
  colour, and how much dark is inside the lower part of the face tells
  us whether the mouth is moving
* the envelope of the voice, so the words can be lined up with the voice

    python work/voices.py
"""
import os

import numpy as np
from PIL import Image
from scipy import ndimage, signal
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VF = os.path.join(ROOT, "work", "vf4")


def face_box(a):
    """the skin coloured blob, which is the face"""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    skin = (r > 95) & (r > g + 12) & (g > b + 4) & (r < 235)
    skin = ndimage.binary_opening(skin, np.ones((3, 3)))
    lab, n = ndimage.label(skin)
    if n == 0:
        return None
    sizes = ndimage.sum(skin, lab, range(1, n + 1))
    i = int(np.argmax(sizes)) + 1
    if sizes[i - 1] < 150:
        return None
    ys, xs = np.nonzero(lab == i)
    return xs.min(), ys.min(), xs.max(), ys.max()


def mouth_open(a, box):
    """how dark the lower part of the face is - an open mouth is dark"""
    x0, y0, x1, y1 = box
    h = y1 - y0
    if h < 12:
        return 0.0
    sub = a[y0 + int(h * 0.62):y1, x0:x1]
    v = sub.mean(-1)
    dark = float((v < 105).mean())
    return dark


def main():
    fs = sorted(os.listdir(VF))
    frames = []
    for i, f in enumerate(fs):
        a = np.asarray(Image.open(os.path.join(VF, f)).convert("RGB")).astype(np.float32)
        box = face_box(a)
        if box is None:
            frames.append((i / 10.0, None, 0.0))
            continue
        frames.append((i / 10.0, box, mouth_open(a, box)))

    # the voice envelope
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

    def voice_at(t):
        i = int(t * sr)
        return float(env[max(0, i - 150):i + 150].mean())

    print(f"{'t':>5} {'face':>10} {'mouth':>7} {'voice':>6}")
    for t, box, mo in frames:
        v = voice_at(t)
        fb = f"{box[0]:4d},{box[1]:3d}" if box else "     none"
        flag = "  <== speaking" if v > 0.10 and mo > 0.055 else ""
        print(f"{t:5.1f} {fb:>10} {mo:7.3f} {v:6.3f}{flag}")


if __name__ == "__main__":
    main()

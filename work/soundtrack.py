"""Build the soundtrack of the new release.

The mp3 is the bed.  The speech of the original clip is laid over it and
the bed is pulled down wherever the voice is, so the words that are put on
the screen are the words that are being said.

    python work/soundtrack.py
"""
import os
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile

FF = open(".ffpath").read().strip()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP = os.path.join(ROOT, "SnapTik.Net_7712496468069862676_hd.mp4")
SR = 44100
DUR = 16.744


def read_wav(path):
    sr, x = wavfile.read(path)
    x = x.astype(np.float32) / 32768.0
    if x.ndim > 1:
        x = x.mean(1)
    return sr, x


def clip_voice():
    """the speech of the original clip, as a mono track"""
    tmp = os.path.join(ROOT, "work", "_clip.wav")
    subprocess.run([FF, "-y", "-i", CLIP, "-vn", "-ac", "1", "-ar", str(SR),
                    "-ac", "1", tmp], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sr, x = read_wav(tmp)
    os.remove(tmp)
    # the clip has a lot of low rumble under the voice
    b, a = signal.butter(4, 95.0 / (SR / 2), btype="highpass")
    x = signal.lfilter(b, a, x).astype(np.float32)
    b, a = signal.butter(4, 9000.0 / (SR / 2), btype="lowpass")
    x = signal.lfilter(b, a, x).astype(np.float32)
    # a little compression so the quiet words still read
    env = np.abs(signal.hilbert(x))
    ref = np.percentile(env, 92) + 1e-6
    gain = np.minimum(ref / (env + 1e-6), 4.0)
    x = np.tanh(x * 2.2 * gain * 0.7).astype(np.float32)
    pk = np.abs(x).max()
    if pk > 0:
        x = x * (10 ** (-6.0 / 20) / pk)
    return x


def envelope(x, sr=SR):
    """a slow envelope that says where the voice is"""
    n = max(1, int(0.012 * sr))
    e = np.sqrt(np.convolve(x ** 2, np.ones(n) / n, mode="same"))
    n2 = max(1, int(0.09 * sr))
    e = np.convolve(e, np.ones(n2) / n2, mode="same")
    if e.max() > 0:
        e = e / e.max()
    return np.clip((e - 0.035) / 0.16, 0.0, 1.0)


def main():
    sr, music = read_wav(os.path.join(ROOT, "work", "music_clean.wav"))
    voice = clip_voice()
    need = int(DUR * SR)
    if len(music) < need:
        music = np.pad(music, (0, need - len(music)))
    music = music[:need]
    if len(voice) < need:
        voice = np.pad(voice, (0, need - len(voice)))
    voice = voice[:need]

    env = envelope(voice)
    # the bed comes down under the voice and comes back slowly
    attack = signal.lfilter(np.ones(int(0.004 * SR)) / (0.004 * SR),
                            [1.0], env)
    release = signal.lfilter(np.ones(int(0.16 * SR)) / (0.16 * SR),
                             [1.0], env)
    env = np.minimum(attack, release)
    duck = 1.0 - 0.62 * env
    mix = music * duck + voice * 0.95

    pk = np.abs(mix).max()
    if pk > 0:
        mix = mix * (10 ** (-1.0 / 20) / pk)
    out = np.int16(np.clip(mix, -1, 1) * 32767)
    wavfile.write(os.path.join(ROOT, "work", "soundtrack.wav"), SR, out)
    print(f"wrote work/soundtrack.wav  {len(out)/SR:.3f}s  peak {np.abs(mix).max():.3f}")

    # how much of the bed is left under the voice
    under = env > 0.5
    print(f"  voice is present for {under.mean()*100:.1f}% of the piece")
    print(f"  bed under the voice {np.mean(duck[under]):.3f}, "
          f"elsewhere {np.mean(duck[~under]):.3f}")
    for t in (0.5, 3.0, 5.0, 8.0, 11.0, 14.0):
        i = int(t * SR)
        print(f"  {t:5.1f}s  voice {np.abs(voice[i]):.3f}  bed {np.abs(music[i]):.3f}")


if __name__ == "__main__":
    main()

"""Find the words in the supplied track, and the speech in the clip.

The track repeats bar by bar, so the part that repeats can be modelled beat
by beat.  Whatever is left over is the voice over the music.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile

SR = 44100
NFFT = 2048
HOP = 512
QUARTER = 0.375


def stft(x):
    return signal.stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP,
                       window=np.hanning(NFFT).astype(np.float32),
                       boundary=None, padded=False)


def beat_median(Z, k=8):
    """median of the same beat phase over the neighbouring beats"""
    P = QUARTER * SR / HOP
    n = Z.shape[-1]
    b = np.arange(n) / P
    bi = np.floor(b).astype(int)
    frac = b - bi
    out = []
    for j in range(-k, k + 1):
        idx = (bi + j + frac) * P
        i0 = np.floor(idx).astype(int)
        w = (idx - i0).astype(np.float32)
        i0c = np.clip(i0, 0, n - 1)
        i1c = np.clip(i0 + 1, 0, n - 1)
        out.append(Z[:, i0c] * (1 - w)[None, :] +
                   Z[:, i1c] * w[None, :])
    return np.median(np.abs(np.stack(out, 0)), 0)


def analyse(path, tag):
    sr, x = wavfile.read(path)
    x = x.astype(np.float32) / 32768
    f, t, Z = stft(x)
    mag = np.abs(Z)
    M = beat_median(Z)
    R = np.maximum(mag - M, 0.0)
    band = (f >= 180) & (f <= 3800)
    # how much of the band is not part of the repeating music
    res = (R[band] ** 2).sum(0) / np.maximum((mag[band] ** 2).sum(0), 1e-12)
    # the total level of the band over time
    lvl = (mag[band] ** 2).sum(0)
    res = signal.medfilt(res, kernel_size=21)
    print(f"--- {tag}: {len(x)/sr:.2f}s, {len(t)} frames")
    for name, v in (("residual share", res), ("band level", lvl)):
        print(f"   {name}: median {np.median(v):.4f}  max {v.max():.4f} "
              f" p90 {np.percentile(v,90):.4f}")
    # the frames where the residual is clearly above the norm
    thr = np.median(res) + 2.0 * (np.percentile(res, 90) - np.median(res))
    hot = res > max(thr, 0.25)
    # group into stretches
    groups = []
    start = None
    for i, h in enumerate(hot):
        if h and start is None:
            start = i
        elif not h and start is not None:
            if (i - start) * HOP / SR > 0.12:
                groups.append((start * HOP / SR, i * HOP / SR))
            start = None
    if start is not None:
        groups.append((start * HOP / SR, len(hot) * HOP / SR))
    print("   stretches with a high residual:")
    for a, b in groups:
        print(f"      {a:6.2f} - {b:6.2f}  ({b-a:.2f}s)")
    return f, t, res, lvl


if __name__ == "__main__":
    f, t, res, lvl = analyse("work/mp3_mono.wav", "the track")
    fig, ax = plt.subplots(2, 1, figsize=(16, 6))
    ax[0].plot(t, res)
    ax[0].set_title("share of the vocal band that is not part of the repeating music")
    ax[1].plot(t, np.log10(lvl + 1e-12))
    ax[1].set_title("level of the vocal band")
    plt.tight_layout()
    plt.savefig("work/vocab_res.png", dpi=90)

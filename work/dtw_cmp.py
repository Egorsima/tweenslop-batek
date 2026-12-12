"""Test whether the track carries the same dialogue as the clip.

MFCCs of the two sources are compared with dynamic time warping, so the
track can be checked for the clip's speech even when the two are not
aligned sample by sample.

    python work/dtw_cmp.py
"""
import numpy as np
from scipy.io import wavfile
from scipy import signal

SR = 16000


def mfcc(path, nfft=1024, hop=256, nmel=26):
    sr, d = wavfile.read(path)
    d = d.astype(np.float32) / 32768.0
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        d = signal.resample(d, int(len(d) * SR / sr)).astype(np.float32)
    w = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(d, fs=SR, nperseg=nfft, noverlap=nfft - hop,
                           window=w, boundary=None, padded=False)
    mag = np.abs(Z)
    edges = np.geomspace(80, f[-1], nmel + 1)
    m = np.zeros((nmel, Z.shape[1]), np.float32)
    for i in range(nmel):
        sel = (f >= edges[i]) & (f < edges[i + 1])
        if sel.any():
            m[i] = np.log1p(2000 * mag[sel].mean(axis=0))
    # cepstral mean normalisation
    m = m - m.mean(axis=1, keepdims=True)
    # discrete cosine transform
    n = m.shape[0]
    k = np.arange(n)
    D = np.cos(np.pi / n * (k[:, None] + 0.5) * k[None, :])
    c = D @ m
    # keep the first 13 coefficients
    return c[:13].T, t


def dtw(a, b, band=None):
    """returns (normalised cost, path)"""
    n, m = a.shape[0], b.shape[0]
    D = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    C = np.full((n + 1, m + 1), np.inf)
    C[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            C[i, j] = D[i - 1, j - 1] + min(C[i - 1, j], C[i, j - 1], C[i - 1, j - 1])
    return C[n, m] / (n + m), D


def main():
    ca, ta = mfcc("work/mp316.wav")
    cb, tb = mfcc("work/vid16.wav")
    print("track frames", ca.shape, "clip frames", cb.shape)
    cost, D = dtw(ca, cb)
    print(f"DTW cost {cost:.4f}")
    # the cost of the two halves of the track against the clip
    print(f"  cost of random pairs:")
    rng = np.random.default_rng(0)
    for _ in range(5):
        i = rng.integers(0, ca.shape[0] - 400)
        j = rng.integers(0, cb.shape[0] - 400)
        c, _ = dtw(ca[i:i + 400], cb[j:j + 400])
        print(f"    {c:.4f}")
    # the best self distance of the clip against itself, split in two
    h = cb.shape[0] // 2
    c, _ = dtw(cb[:h], cb[h:])
    print(f"  clip against itself, split: {c:.4f}")


if __name__ == "__main__":
    main()

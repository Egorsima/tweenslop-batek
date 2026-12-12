"""Check whether the clip audio is a time scaled copy of the track.

The log-mel spectrograms of the two are compared for every plausible speed
factor, so a stretched or sped up relationship can be confirmed or ruled
out.
"""
import numpy as np
from scipy.io import wavfile
from scipy import signal

SR = 16000


def logmel(path, nfft=1024, hop=256, nb=48):
    sr, d = wavfile.read(path)
    d = d.astype(np.float32) / 32768.0
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        d = signal.resample(d, int(len(d) * SR / sr)).astype(np.float32)
    w = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(d, fs=SR, nperseg=nfft, noverlap=nfft - hop,
                           window=w, boundary=None, padded=False)
    edges = np.geomspace(50, f[-1], nb + 1)
    mel = np.zeros((nb, Z.shape[1]), np.float32)
    for i in range(nb):
        m = (f >= edges[i]) & (f < edges[i + 1])
        if m.any():
            mel[i] = np.log1p(1000 * np.abs(Z[m]).mean(axis=0))
    return t, mel


def norm(m):
    m = m - m.mean(axis=0, keepdims=True)
    return m / (np.linalg.norm(m, axis=0, keepdims=True) + 1e-9)


def score(A, B):
    """mean column correlation between two equal length feature matrices"""
    n = min(A.shape[1], B.shape[1])
    return float((A[:, :n] * B[:, :n]).sum(axis=0).mean())


def main():
    t1, a = logmel("work/mp316.wav")
    t2, b = logmel("work/vid16.wav")
    A = norm(a)
    B = norm(b)
    print("track frames", A.shape, "clip frames", B.shape)

    print("\nresampling the track to every speed factor:")
    best = []
    for r in np.arange(0.60, 1.85, 0.01):
        n = int(B.shape[1] / r)
        if n < 30 or n > A.shape[1]:
            continue
        idx = np.linspace(0, A.shape[1] - 1, n).astype(int)
        Ar = A[:, idx]
        c = score(Ar, B)
        best.append((c, r))
    best.sort(reverse=True)
    for c, r in best[:12]:
        print(f"   speed x{r:.3f}  corr {c:+.4f}   "
              f"(track would be {B.shape[1]*r/SR:.2f}s)")

    print("\ncontrol: track against itself at scale 1.0 gives")
    print(f"   {score(A[:, :B.shape[1]], B):+.4f}")


if __name__ == "__main__":
    main()

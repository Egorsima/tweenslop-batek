"""Search every offset and every speed between the track and the clip.

The two sources may be the same performance with the track a little
longer, or run at a different speed.  The search is done on log-mel
spectra so it survives the level differences.

    python work/offset_search.py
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
    n = min(A.shape[1], B.shape[1])
    if n < 40:
        return -1.0
    return float((A[:, :n] * B[:, :n]).sum(axis=0).mean())


def main():
    _, a = logmel("work/mp316.wav")
    _, b = logmel("work/vid16.wav")
    A = norm(a)
    B = norm(b)
    fps = 62.5
    print(f"track {A.shape[1]} frames, clip {B.shape[1]} frames")

    print("\n=== plain offset (no speed change)")
    rows = []
    for off in range(-B.shape[1] + 30, A.shape[1] - 30):
        if off >= 0:
            x, y = A[:, off:off + B.shape[1]], B
        else:
            x, y = A[:, :B.shape[1] + off], B[:, -off:]
        rows.append((score(x, y), off / fps))
    rows.sort(reverse=True)
    for c, o in rows[:8]:
        print(f"   corr {c:+.4f}  offset {o:+.3f}s")

    print("\n=== offset and speed")
    rows = []
    for r in np.arange(0.80, 1.30, 0.01):
        n = int(B.shape[1] * r)
        if n < 40 or n > A.shape[1]:
            continue
        idx = np.linspace(0, A.shape[1] - 1, n).astype(int)
        Ar = A[:, idx]
        for off in range(-A.shape[1] + n + 30, A.shape[1] - n - 30, 3):
            x = Ar[:, off:off + n]
            if x.shape[1] < n:
                continue
            rows.append((score(x, B[:, :n]), off / fps, r))
    rows.sort(reverse=True)
    for c, o, r in rows[:8]:
        print(f"   corr {c:+.4f}  offset {o:+.3f}s  speed x{r:.2f}")


if __name__ == "__main__":
    main()

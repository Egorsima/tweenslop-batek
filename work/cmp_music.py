"""Is the music under the clip the same track as the supplied mp3?

The clip audio is compared with the mp3 through log-mel spectrograms so the
best time offset and the similarity of the two can be measured.
"""
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 16000


def logmel(path, nfft=1024, hop=256):
    sr, d = wavfile.read(path)
    d = d.astype(np.float32) / 32768.0
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        d = signal.resample(d, int(len(d) * SR / sr)).astype(np.float32)
    w = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(d, fs=SR, nperseg=nfft, noverlap=nfft - hop,
                           window=w, boundary=None, padded=False)
    mel = np.zeros((64, Z.shape[1]), np.float32)
    # simple log-frequency bands
    edges = np.linspace(0, f[-1], 65)
    for i in range(64):
        m = (f >= edges[i]) & (f < edges[i + 1])
        if m.any():
            mel[i] = np.log1p(1000 * np.abs(Z[m]).mean(axis=0))
    return t, mel


def norm(m):
    m = m - m.mean(axis=0, keepdims=True)
    n = np.linalg.norm(m, axis=0, keepdims=True) + 1e-9
    return m / n


def main():
    t1, a = logmel("work/mp316.wav")
    t2, b = logmel("work/vid16.wav")
    A = norm(a)
    B = norm(b)
    print("mp3 frames", a.shape, "clip frames", b.shape)
    best = []
    for off in range(-len(B) + 20, len(A) - 20, 4):
        if off >= 0:
            x = A[:, off:off + B.shape[1]]
            y = B
        else:
            x = A[:, :B.shape[1] + off]
            y = B[:, -off:]
        n = min(x.shape[1], y.shape[1])
        if n < 50:
            continue
        c = (x[:, :n] * y[:, :n]).sum(axis=0)
        best.append((float(c.mean()), off / SR))
    best.sort(reverse=True)
    print("best offsets (mean column correlation, seconds):")
    for c, o in best[:8]:
        print(f"   {c:+.4f}  offset {o:+.2f}s")

    # also compare the raw waveform envelopes
    sr, x = wavfile.read("work/vid_mono.wav")
    sr2, y = wavfile.read("work/mp3_mono.wav")
    e1 = np.abs(signal.hilbert(x.astype(np.float32) / 32768))
    e2 = np.abs(signal.hilbert(y.astype(np.float32) / 32768))
    e1 = e1[::441]
    e2 = e2[::441]
    n = min(len(e1), len(e2))
    c = np.correlate(e1[:n] - e1[:n].mean(), e2[:n] - e2[:n].mean(), "full")
    lags = np.arange(-n + 1, n)
    k = np.argmax(np.abs(c))
    print("envelope best lag", lags[k] / 441.0, "s  corr", c[k] / n)

    fig, ax = plt.subplots(2, 1, figsize=(16, 7), sharex=False)
    ax[0].imshow(a, aspect="auto", origin="lower", cmap="magma")
    ax[0].set_title("mp3 log-mel")
    ax[1].imshow(b, aspect="auto", origin="lower", cmap="magma")
    ax[1].set_title("clip log-mel")
    plt.tight_layout()
    plt.savefig("work/mel_cmp.png", dpi=90)
    print("wrote work/mel_cmp.png")


if __name__ == "__main__":
    main()

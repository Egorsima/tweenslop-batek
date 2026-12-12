"""Find the repeating structure of the supplied track.

The track has spoken words over a musical bed.  A self similarity matrix
shows where the music repeats, so the repeating part can be used to build
the instrumental bed with the words subtracted out.
"""
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 16000


def logmel(path, nfft=1024, hop=256, nb=64):
    sr, d = wavfile.read(path)
    d = d.astype(np.float32) / 32768.0
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        d = signal.resample(d, int(len(d) * SR / sr)).astype(np.float32)
    w = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(d, fs=SR, nperseg=nfft, noverlap=nfft - hop,
                           window=w, boundary=None, padded=False)
    edges = np.geomspace(40, f[-1], nb + 1)
    mel = np.zeros((nb, Z.shape[1]), np.float32)
    for i in range(nb):
        m = (f >= edges[i]) & (f < edges[i + 1])
        if m.any():
            mel[i] = np.log1p(1000 * np.abs(Z[m]).mean(axis=0))
    return t, mel


def main():
    t, mel = logmel("work/mp316.wav")
    n = mel.shape[1]
    X = mel - mel.mean(axis=0, keepdims=True)
    X /= (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9)
    S = X.T @ X
    fps = 1.0 / (t[1] - t[0])
    print("frames", n, "fps", round(fps, 2))

    # diagonal of the self similarity matrix -> the lag of the loop
    diag = []
    for lag in range(1, n - 1):
        v = np.mean(np.sum(X[:-lag] * X[lag:], axis=1))
        diag.append((v, lag / fps))
    diag.sort(reverse=True)
    print("top repeating lags (seconds):")
    seen = []
    for v, l in diag:
        if all(abs(l - s) > 0.4 for s in seen):
            seen.append(l)
            print(f"   {l:6.3f}s  sim {v:.3f}")
        if len(seen) >= 8:
            break

    # onset envelope and tempo
    diff = np.maximum(0, np.diff(mel, axis=1)).sum(axis=0)
    diff = np.concatenate([[0], diff])
    e = diff - diff.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    ac /= ac[0] + 1e-9
    lo = int(fps * 60 / 220)
    hi = int(fps * 60 / 60)
    lags = np.arange(lo, hi)
    best = lags[np.argsort(ac[lo:hi])[::-1]]
    print("tempo candidates:")
    used = []
    for l in best:
        bpm = 60.0 * fps / l
        if all(abs(bpm - u) > 3 for u in used):
            used.append(bpm)
            print(f"   lag {l/fps:.4f}s -> {bpm:.1f} bpm  ac {ac[l]:.3f}")
        if len(used) >= 8:
            break

    fig, ax = plt.subplots(2, 1, figsize=(17, 9))
    ax[0].imshow(S, aspect="auto", origin="lower", cmap="viridis",
                 extent=[t[0], t[-1], t[0], t[-1]])
    ax[0].set_title("self similarity of the track")
    ax[1].plot(t, diff / (diff.max() + 1e-9), lw=0.6)
    ax[1].set_title("onset envelope")
    plt.tight_layout()
    plt.savefig("work/mp3_ssm.png", dpi=90)
    print("wrote work/mp3_ssm.png")


if __name__ == "__main__":
    main()

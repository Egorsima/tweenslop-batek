"""Analyse the supplied track: beat grid, structure, stereo field, vocal regions."""
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 44100


def load_mp3(path):
    """Read the stereo mp3 through ffmpeg into a numpy array (kept separately)."""
    import subprocess
    ff = open(".ffpath").read().strip()
    p = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-i", path,
                        "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(SR),
                        "-ac", "2", "-"], capture_output=True)
    x = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return x.reshape(-1, 2)


def load_wav(path):
    sr, d = wavfile.read(path)
    d = d.astype(np.float32) / 32768.0
    if d.ndim == 1:
        d = d[:, None]
    return sr, d


def features(x, sr=SR, hop=512):
    """spectral flux onset envelope + low-band energy"""
    nfft = 2048
    f, t, Z = signal.stft(x, fs=sr, nperseg=nfft, noverlap=nfft - hop,
                           window=np.hanning(nfft).astype(np.float32),
                           boundary=None, padded=False)
    mag = np.abs(Z)
    flux = np.maximum(0, np.diff(mag, axis=1)).sum(axis=0)
    flux = np.concatenate([[0], flux])
    low = mag[(f > 40) & (f < 200)].sum(axis=0)
    mid = mag[(f > 200) & (f < 2000)].sum(axis=0)
    hi = mag[(f > 4000)].sum(axis=0)
    return t, flux, low, mid, hi, mag, f


def tempo(t, flux, low):
    """tempo by autocorrelation of the onset envelope"""
    fs = 1.0 / (t[1] - t[0])
    e = flux - flux.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    ac /= (ac[0] + 1e-9)
    lo = int(fs * 60 / 200)
    hi = int(fs * 60 / 60)
    seg = ac[lo:hi]
    lags = np.arange(lo, hi)
    # weight by a preference around 120-180 bpm
    bpm = 60.0 / lags[np.argmax(seg)]
    return bpm, ac, lags


def beat_track(t, flux, low):
    """simple peak picking with adaptive threshold on the flux"""
    fs = 1.0 / (t[1] - t[0])
    w = int(fs * 0.35)
    thr = np.convolve(flux, np.ones(w) / w, mode="same")
    peaks = []
    i = 1
    while i < len(flux) - 1:
        if flux[i] > flux[i - 1] and flux[i] >= flux[i + 1] and flux[i] > thr[i] * 1.25:
            peaks.append(t[i])
            i += int(fs * 0.12)
        else:
            i += 1
    return np.array(peaks)


def main():
    x = load_mp3("SnapTik.Net_7713164083415256341.mp3")
    L, R = x[:, 0], x[:, 1]
    mid = (L + R) / 2
    side = (L - R) / 2
    print("duration", len(mid) / SR)
    # stereo correlation over time
    print("global corr L/R", np.corrcoef(L, R)[0, 1])
    t, flux, low, mid_e, hi, mag, f = features(mid)
    bpm, ac, lags = tempo(t, flux, low)
    print("tempo est", round(bpm, 2))
    peaks = beat_track(t, flux, low)
    print("beats detected", len(peaks), "->", np.round(peaks[:24], 3))
    if len(peaks) > 3:
        d = np.diff(peaks)
        print("beat intervals median", round(float(np.median(d)), 4),
              "mean", round(float(d.mean()), 4))

    # side/mid energy ratio per second -> where are centred voices?
    W = int(SR * 0.25)
    nb = len(mid) // W
    ratio = []
    for i in range(nb):
        a = mid[i * W:(i + 1) * W]
        b = side[i * W:(i + 1) * W]
        ratio.append(20 * np.log10((np.sqrt(np.mean(b**2)) + 1e-9) /
                                   (np.sqrt(np.mean(a**2)) + 1e-9)))
    ratio = np.array(ratio)
    print("side/mid dB per 0.25s:")
    print(" ".join(f"{i*0.25:.2f}:{v:.0f}" for i, v in enumerate(ratio)))
    np.save("work/mid.npy", mid)
    np.save("work/side.npy", side)

    # spectral flux over the whole track, for the structure view
    fig, ax = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
    ax[0].plot(t, flux / (flux.max() + 1e-9), lw=0.7)
    ax[0].set_title("spectral flux (onset envelope)")
    for p in peaks:
        ax[0].axvline(p, color="cyan", alpha=0.25, lw=0.5)
    ax[1].plot(t, mid_e / (mid_e.max() + 1e-9), lw=0.7, color="orange")
    ax[1].set_title("200-2000 Hz energy")
    ax[2].plot(np.arange(nb) * 0.25, ratio, lw=1.2, color="lime")
    ax[2].set_title("side/mid level dB (centred content indicator)")
    ax[2].set_ylim(-40, 5)
    plt.tight_layout()
    plt.savefig("work/track_analysis.png", dpi=95)
    print("wrote work/track_analysis.png")


if __name__ == "__main__":
    main()

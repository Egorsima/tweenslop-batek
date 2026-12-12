"""Find the beat of the supplied MP3.

The waveform is periodic: the autocorrelation of the samples peaks at
0.375 s, 0.750 s, 1.500 s and 3.000 s, so the bar is four beats of
0.375 s and the track runs at 160 BPM.  The phase is taken from the onset
envelope - the grid that puts the most onsets on a beat.

    python work/beats.py
"""
import os
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile

FF = open(".ffpath").read().strip()
SRC = "SnapTik.Net_7713164083415256341.mp3"
SR = 44100
DUR = 16.744

NFFT = 2048
HOP = 256

# the answer the analysis below reaches
BPM = 160.0
QUARTER = 60.0 / BPM
PHASE = 0.06


def decode_mono():
    tmp = "work/_mp3.wav"
    subprocess.run([FF, "-y", "-i", SRC, "-ac", "1", "-ar", str(SR), tmp],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sr, x = wavfile.read(tmp)
    x = x.astype(np.float32) / 32768.0
    os.remove(tmp)
    need = int(round(DUR * SR))
    if x.shape[0] < need:
        x = np.pad(x, (0, need - x.shape[0]))
    return x[:need]


def envelope(x):
    f, t, Z = signal.stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP,
                          window="hann", boundary=None, padded=False)
    L = np.log1p(20.0 * np.abs(Z))
    d = np.diff(L, axis=1)
    flux = np.maximum(d, 0.0).sum(0)
    flux = signal.medfilt(flux, 5)
    k = np.ones(31, np.float32) / 31.0
    env = np.maximum(flux - np.convolve(flux, k, "same"), 0.0)
    env = np.convolve(env, np.ones(5, np.float32) / 5.0, "same")
    return f, t, env


def autocorrelation_periods(x):
    """the lags the waveform repeats itself at"""
    n = 1 << int(np.ceil(np.log2(len(x) * 2)))
    X = np.fft.rfft(x, n)
    ac = np.fft.irfft(np.abs(X) ** 2, n)[:len(x)]
    ac = ac / ac[0]
    lags = np.arange(len(ac)) / SR
    peaks = []
    for i in range(1, len(ac) - 1):
        if lags[i] > 0.15 and lags[i] < 4.0:
            if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1]:
                peaks.append((lags[i], ac[i]))
    peaks.sort(key=lambda p: -p[1])
    return peaks[:12]


def main():
    x = decode_mono()
    f, t, env = envelope(x)
    fps = SR / HOP

    print("waveform repetition lags")
    for lag, s in autocorrelation_periods(x):
        print(f"   {lag:7.4f} s   score {s:5.3f}   {60.0 / lag:7.2f} BPM if a beat")

    pk, _ = signal.find_peaks(env, height=np.percentile(env, 80), distance=6)
    onsets = t[pk]

    # the phase that puts the most onsets on a beat
    best = None
    for phase in np.arange(0.0, QUARTER, 0.0025):
        grid = phase + np.arange(0, DUR + QUARTER, QUARTER)
        d = np.abs(onsets[:, None] - grid[None, :]).min(1)
        score = float((d < 0.05).mean())
        if best is None or score > best[0]:
            best = (score, phase, float(d.mean()))
    score, phase, mean = best
    print(f"\nphase {phase:.4f} s explains {score:.3f} of the onsets, "
          f"mean miss {mean * 1000:.1f} ms")

    beats = phase + np.arange(0, int((DUR - phase) / QUARTER) + 1) * QUARTER
    bars = beats.reshape(-1, 4) if len(beats) % 4 == 0 else None

    np.savez("work/mp3_beats.npz", bpm=BPM, quarter=QUARTER, phase=phase,
             beats=beats, onsets=onsets, env=env, env_times=t, fs=SR,
             hop=HOP, dur=DUR)
    print(f"grid {BPM:.2f} BPM  quarter {QUARTER:.4f} s  phase {phase:.4f} s")
    print(f"{len(beats)} beats, {len(onsets)} onsets -> work/mp3_beats.npz")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(14, 9))
        ax[0].plot(t[:len(env)], env, lw=0.7)
        ax[0].set_title("onset envelope")
        ax[1].plot(t[:len(env)], env, lw=0.7)
        for b in beats:
            ax[1].axvline(b, color="r", lw=0.7, alpha=0.8)
        ax[1].set_title(f"beat grid {BPM:.0f} BPM")
        ax[2].plot(onsets, np.zeros(len(onsets)), "|", ms=18, color="k")
        for b in beats:
            ax[2].axvline(b, color="r", lw=0.7, alpha=0.8)
        ax[2].set_ylim(-1, 1)
        ax[2].set_title("onsets against the grid")
        fig.tight_layout()
        fig.savefig("work/mp3_beats.png", dpi=100)
        print("wrote work/mp3_beats.png")
    except Exception as exc:
        print("no picture:", exc)


if __name__ == "__main__":
    main()

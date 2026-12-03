"""Turn the supplied MP3 into the score of the remix.

The track is strongly repetitive - the same bars repeat all the way through -
so the repeating part can be modelled beat by beat.  Whatever is left over
after subtracting that model is the voice over the music, and only that part
is pulled down, inside the vocal band.  The bass is left completely alone.

    python work/audio_clean.py
"""
import os
import subprocess
import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile

FF = open(".ffpath").read().strip()
SRC = "SnapTik.Net_7713164083415256341.mp3"
SR = 44100
DUR = 16.74

QUARTER = 0.375          # 160 BPM
NFFT = 2048
HOP = 512


def decode():
    tmp = "work/_src.wav"
    subprocess.run([FF, "-y", "-i", SRC, "-ac", "2", "-ar", str(SR), tmp],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sr, x = wavfile.read(tmp)
    x = x.astype(np.float32) / 32768.0
    x = x.T                                   # (channels, samples)
    need = int(DUR * SR)
    if x.shape[1] < need:
        x = np.pad(x, ((0, 0), (0, need - x.shape[1])))
    x = x[:, :need]
    os.remove(tmp)
    return x


def stft(x):
    win = np.hanning(NFFT).astype(np.float32)
    f, t, Z = signal.stft(x, fs=SR, window=win, nperseg=NFFT,
                          noverlap=NFFT - HOP, boundary=None, padded=False)
    return f, t, Z


def resample_len(x, n):
    return x


def istft(f, t, Z):
    win = np.hanning(NFFT).astype(np.float32)
    _, x = signal.istft(Z, fs=SR, window=win, nperseg=NFFT,
                        noverlap=NFFT - HOP, boundary=True)
    return x


def beat_model(Z):
    """median of the same beat phase over neighbouring beats"""
    P = QUARTER * SR / HOP                 # frames per quarter note
    n = Z.shape[-1]
    beats = int(np.ceil(n / P)) + 1
    M = []
    K = 4                                  # how many beats to look at
    b = np.arange(n) / P
    bi = np.floor(b).astype(int)
    frac = b - bi
    for k in range(-K, K + 1):
        src = bi + k
        idx = (src + frac) * P
        i0 = np.floor(idx).astype(int)
        w = (idx - i0).astype(np.float32)
        i0c = np.clip(i0, 0, n - 1)
        i1c = np.clip(i0 + 1, 0, n - 1)
        gather = Z[:, :, i0c] * (1 - w)[None, None, :] + Z[:, :, i1c] * w[None, None, :]
        M.append(gather)
    M = np.median(np.abs(np.stack(M, axis=0)), axis=0)   # (channels, F, n)
    return M


def band_edges(f):
    lo = f >= 220.0
    hi = f <= 3800.0
    return lo, hi


def main():
    x = decode()
    f, t, Z = stft(x)
    mag = np.abs(Z)
    M = beat_model(Z)
    R = np.maximum(mag - M, 0.0)

    # how much of the signal in a bin is not part of the repeating music
    res_ratio = R / np.maximum(mag, 1e-6)
    vmask = np.zeros_like(res_ratio)
    lo, hi = band_edges(f)
    # soft vocal band, full effect between 350 and 2600 Hz
    ramp_lo = np.clip((f - 250.0) / 120.0, 0, 1)
    ramp_hi = np.clip((4000.0 - f) / 1200.0, 0, 1)
    band = (ramp_lo * ramp_hi)[:, None]
    vmask = np.clip((res_ratio - 0.18) / 0.42, 0, 1) * band

    # a spoken phrase is sustained, so it also has to hold over time
    sm = ndimage.median_filter(vmask, size=(1, 1, 21))
    sm = ndimage.uniform_filter1d(sm, size=9, axis=-1)
    vmask = sm

    gain = 1.0 - 0.80 * vmask               # up to -12 dB on the voice
    gain = np.clip(gain, 0.2, 1.0)
    # never touch the bass
    gain[:np.searchsorted(f, 200.0), :] = 1.0

    Z2 = Z * gain
    y = istft(f, t, Z2)
    y = np.pad(y, ((0, 0), (0, max(0, x.shape[1] - y.shape[1]))))[:, :x.shape[1]]

    # take the rumble out
    b, a = signal.butter(4, 35.0 / (SR / 2), btype="highpass")
    y = signal.lfilter(b, a, y, axis=-1)

    # normalise to -1.0 dBFS
    pk = np.abs(y).max()
    if pk > 0:
        y = y * (10 ** (-1.0 / 20) / pk)

    out = np.int16(np.clip(y.T, -1, 1) * 32767)
    os.makedirs("work", exist_ok=True)
    wavfile.write("work/music_clean.wav", SR, out)

    # ---- measurement ----------------------------------------------------
    def band_db(sig, lo, hi):
        # the level is taken out first, so the number shows the change of
        # the spectral shape and not of the loudness
        sig = sig / (np.sqrt((sig ** 2).mean()) + 1e-12)
        F, tt, S = signal.stft(sig, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP)
        m = (F >= lo) & (F <= hi)
        e = float((np.abs(S[:, m]) ** 2).sum())
        return 10 * np.log10(e + 1e-20)

    print(f"wrote work/music_clean.wav  {len(out)/SR:.3f}s")
    for lo, hi, tag in ((20, 200, "bass"), (220, 3800, "vocal"),
                        (3800, 16000, "air")):
        a = band_db(x, lo, hi)
        b = band_db(y, lo, hi)
        print(f"  {tag:6s} {lo:5d}-{hi:5d} Hz  {b - a:+6.2f} dB")
    print(f"  peak {np.abs(x).max():.3f} -> {np.abs(y).max():.3f}")
    print(f"  rms  {np.sqrt((x**2).mean()):.4f} -> {np.sqrt((y**2).mean()):.4f}")


if __name__ == "__main__":
    main()

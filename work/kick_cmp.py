"""Compare the low band of the clip with the low band of the track.

Speech sits in the middle of the spectrum, so the energy of the lowest
bands is dominated by the kick drum.  If the music under the clip is the
same recording as the supplied track, the two envelopes line up once the
offset is found, and the track can be subtracted from the clip to leave
the speech alone.

    python work/kick_cmp.py
"""
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 16000


def load(path):
    sr, d = wavfile.read(path)
    d = d.astype(np.float32) / 32768.0
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        d = signal.resample(d, int(len(d) * SR / sr)).astype(np.float32)
    return d


def band_env(x, lo, hi, hop=256, nfft=1024):
    w = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(x, fs=SR, nperseg=nfft, noverlap=nfft - hop,
                           window=w, boundary=None, padded=False)
    m = (f >= lo) & (f < hi)
    e = np.log1p(2000 * np.abs(Z[m]).sum(axis=0))
    return t, e


def main():
    clip = load("work/vid16.wav")
    track = load("work/mp316.wav")
    print("clip", len(clip) / SR, "track", len(track) / SR)

    for lo, hi in [(30, 120), (30, 250), (60, 160)]:
        tc, ec = band_env(clip, lo, hi)
        tt, et = band_env(track, lo, hi)
        ec = (ec - ec.mean()) / (ec.std() + 1e-9)
        et = (et - et.mean()) / (et.std() + 1e-9)
        fps = 1 / (tc[1] - tc[0])
        best = []
        for off in range(-int(len(et) / fps), int(len(et) / fps)):
            s = int(off * fps)
            if s >= 0:
                a, b = et[s:], ec
            else:
                a, b = et[:s + len(ec)], ec[-s:]
            n = min(len(a), len(b))
            if n < 50:
                continue
            c = float(np.corrcoef(a[:n], b[:n])[0, 1])
            best.append((c, off / fps))
        best.sort(reverse=True)
        print(f"\nband {lo}-{hi} Hz, best offsets:")
        for c, o in best[:5]:
            print(f"   corr {c:+.3f} at offset {o:+.2f}s")


if __name__ == "__main__":
    main()

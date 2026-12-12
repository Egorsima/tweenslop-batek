"""Read the voice that sits on top of the supplied track.

The repeating music is modelled beat by beat and taken away, and what is
left is the voice over the music.  The residue is then decoded stretch by
stretch so the words can be read.

    python work/residual_read.py
"""
import json
import subprocess
import wave

import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"
SRC = "SnapTik.Net_7713164083415256341.mp3"
SR = 44100
QUARTER = 0.375
NFFT = 2048
HOP = 512


def decode_mp3():
    ff = open(".ffpath").read().strip()
    p = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-i", SRC,
                        "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(SR),
                        "-ac", "1", "-"], capture_output=True)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def stft(x, nfft=NFFT, hop=HOP):
    win = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(x, fs=SR, window=win, nperseg=nfft,
                           noverlap=nfft - hop, boundary=None, padded=False)
    return f, t, Z


def istft(Z, nfft=NFFT, hop=HOP):
    win = np.hanning(nfft).astype(np.float32)
    _, y = signal.istft(Z, fs=SR, nperseg=nfft, noverlap=nfft - hop,
                        window=win, boundary=True)
    return y


def beat_model(Z, period_frames, half=8):
    n = Z.shape[-1]
    M = []
    b = np.arange(n) / period_frames
    bi = np.floor(b).astype(int)
    frac = b - bi
    for k in range(-half, half + 1):
        idx = (bi + k + frac) * period_frames
        i0 = np.floor(idx).astype(int)
        w = (idx - i0).astype(np.float32)
        i0c = np.clip(i0, 0, n - 1)
        i1c = np.clip(i0 + 1, 0, n - 1)
        M.append(Z[:, i0c] * (1 - w)[None, :] + Z[:, i1c] * w[None, :])
    return np.median(np.abs(np.stack(M, axis=0)), axis=0)


def main():
    SetLogLevel(-1)
    x = decode_mp3()
    f, t, Z = stft(x)
    mag = np.abs(Z)
    period = QUARTER * SR / HOP
    M = beat_model(Z, period)
    R = np.maximum(mag - M, 0.0)

    # the residue is the voice: keep the vocal band, drop the rest
    lo = np.searchsorted(f, 200)
    hi = np.searchsorted(f, 4000)
    Y = np.zeros_like(Z)
    Y[lo:hi] = R[lo:hi] * np.exp(1j * np.angle(Z[lo:hi]))
    y = istft(Y)[:len(x)]

    # the residue has to be smoothed, it is noisy by nature
    b, a = signal.butter(3, 120.0 / (SR / 2), btype="lowpass")
    y = signal.lfilter(b, a, y)
    y = y / (np.abs(y).max() + 1e-9) * 0.85

    wavfile.write("work/mp3_voice.wav", SR,
                  (np.clip(y, -1, 1) * 32767).astype(np.int16))

    y16 = signal.resample(y, int(len(y) * 16000 / SR)).astype(np.float32)
    model = Model(MODEL_PATH)

    # the residue is strongest in some places; find them
    win = int(0.25 * SR)
    e = np.convolve(y ** 2, np.ones(win) / win, mode="same")
    thr = np.percentile(e, 55)
    act = e > thr
    act = ndimage.binary_closing(act, structure=np.ones(int(0.12 * SR)))
    lab, n = ndimage.label(act)
    print("=== residue stretches")
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() / SR < 0.12:
            continue
        a = float(np.where(m)[0].min()) / SR
        b = float(np.where(m)[0].max()) / SR
        seg = y16[int(a * 16000):int(b * 16000)]
        rec = KaldiRecognizer(model, 16000)
        rec.SetWords(True)
        rec.SetMaxAlternatives(4)
        rec.AcceptWaveform((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes())
        r = json.loads(rec.FinalResult())
        alts = r.get("alternatives", [])
        print(f"  {a:6.2f}-{b:6.2f}  " + " | ".join(
            f"{al.get('text','')!r}" for al in alts[:3]))
        for w in r.get("result", []):
            print(f"        {w['start']+a:6.2f}-{w['end']+a:6.2f} {w['word']:14s} "
                  f"{w['conf']:.2f}")


if __name__ == "__main__":
    main()

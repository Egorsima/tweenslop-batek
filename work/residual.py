"""Pull the voice out of the supplied track and read it.

The track is built on a repeating bar, so the music can be modelled beat by
beat and taken away.  What is left over is the voice over the music, and
that residue is what this script writes out and decodes.

    python work/residual.py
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


def beat_model(Z, period_frames, half=6):
    """median of the same position inside the neighbouring beats"""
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
        g = Z[:, i0c] * (1 - w)[None, :] + Z[:, i1c] * w[None, :]
        M.append(g)
    return np.median(np.abs(np.stack(M, axis=0)), axis=0)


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


def main():
    SetLogLevel(-1)
    x = decode_mp3()
    print(f"track {len(x)/SR:.3f}s")
    f, t, Z = stft(x)
    mag = np.abs(Z)
    period = QUARTER * SR / HOP
    M = beat_model(Z, period)
    R = np.maximum(mag - M, 0.0)

    # the residue is the voice, so keep its phase from the original
    Y = R * np.exp(1j * np.angle(Z))
    y = istft(Y)[:len(x)]

    # only the vocal band survives
    lo = np.searchsorted(f, 180)
    hi = np.searchsorted(f, 4200)
    band = np.zeros_like(Y)
    band[lo:hi] = Y[lo:hi]
    yb = istft(band)[:len(x)]

    for name, sig in (("residual", y), ("residual_band", yb)):
        out = np.int16(np.clip(sig * 3.0, -1, 1) * 32767)
        p = f"work/mp3_{name}.wav"
        wavfile.write(p, SR, out)
        print(f"wrote {p}")

    # decode
    model = Model(MODEL_PATH)
    for name in ("residual", "residual_band"):
        p = f"work/mp3_{name}.wav"
        with wave.open(p, "rb") as w:
            sr2 = w.getframerate()
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        # to 16 kHz
        y16 = signal.resample(raw.astype(np.float32) / 32768.0,
                              int(len(raw) * 16000 / sr2))
        rec = KaldiRecognizer(model, 16000)
        rec.SetWords(True)
        rec.SetMaxAlternatives(5)
        rec.AcceptWaveform((np.clip(y16, -1, 1) * 32767).astype(np.int16).tobytes())
        r = json.loads(rec.FinalResult())
        print(f"\n=== {name}")
        for al in r.get("alternatives", [])[:5]:
            print(f"   {al.get('confidence',0):8.1f} {al.get('text','')!r}")
        for w2 in r.get("result", []):
            print(f"      {w2['start']:6.2f}-{w2['end']:6.2f} {w2['word']:14s} {w2['conf']:.2f}")


if __name__ == "__main__":
    main()

"""Read the words in the track and in the clip with a hard clean up.

The quiet parts of both sources are used to estimate the noise floor, and
the floor is subtracted hard.  The result is decoded at several speeds,
because a meme clip is often run fast.

    python work/deep_listen.py
"""
import json
import wave

import numpy as np
from scipy import signal, ndimage

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"
SR = 16000


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def hard_clean(x, sr=SR, nfft=1024, over=6.0, floor=0.005, band=(150, 5000)):
    win = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(x, fs=sr, nperseg=nfft, noverlap=nfft // 2,
                           window=win, boundary=None, padded=False)
    mag = np.abs(Z)
    noise = np.percentile(mag, 6, axis=1, keepdims=True)
    clean = np.maximum(mag - over * noise, floor * mag)
    lo = np.searchsorted(f, band[0])
    hi = np.searchsorted(f, band[1])
    Y = np.zeros_like(Z)
    Y[lo:hi] = clean[lo:hi] * np.exp(1j * np.angle(Z[lo:hi]))
    _, y = signal.istft(Y, fs=sr, nperseg=nfft, noverlap=nfft // 2,
                        window=win, boundary=True)
    return y[:len(x)].astype(np.float32)


def decode(model, x, sr=SR, alts=4):
    rec = KaldiRecognizer(model, sr)
    rec.SetWords(True)
    rec.SetMaxAlternatives(alts)
    rec.AcceptWaveform((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return json.loads(rec.FinalResult())


def show(model, tag, x, speeds=(1.0,)):
    for sp in speeds:
        y = signal.resample(x, int(len(x) * sp)).astype(np.float32) if sp != 1.0 else x
        r = decode(model, y)
        alts = r.get("alternatives", [])
        best = alts[0].get("text", "") if alts else ""
        print(f"  {tag:22s} x{sp:<5.2f} {best!r}")
        for w in r.get("result", []):
            print(f"        {w['start']/sp:6.2f}-{w['end']/sp:6.2f} {w['word']:14s} "
                  f"{w['conf']:.2f}")


def main():
    SetLogLevel(-1)
    model = Model(MODEL_PATH)
    sr, mp3 = read_wav("work/mp316.wav")
    sr, vid = read_wav("work/vid16.wav")

    print("=== track, cleaned")
    c = hard_clean(mp3)
    show(model, "track whole", c, (1.0,))
    print("=== track opening 0-3.4 s, cleaned")
    o = hard_clean(mp3[:int(3.4 * sr)])
    show(model, "track 0-3.4", o, (1.0, 0.85, 0.7, 1.15, 1.3))

    print("\n=== clip, cleaned")
    cv = hard_clean(vid)
    show(model, "clip whole", cv, (1.0, 0.85, 0.7))

    print("\n=== clip stretches, cleaned")
    spans = [(0.10, 1.00), (1.15, 2.10), (2.30, 3.00), (2.85, 4.00),
             (4.15, 5.25), (5.50, 6.45), (6.55, 7.40), (7.45, 8.65),
             (8.90, 10.05), (10.20, 12.80)]
    for a, b in spans:
        seg = hard_clean(vid[int(a * sr):int(b * sr)])
        show(model, f"clip {a:.2f}-{b:.2f}", seg, (1.0,))


if __name__ == "__main__":
    main()

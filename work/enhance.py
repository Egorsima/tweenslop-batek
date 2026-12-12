"""Get the speech out of the clip so the recogniser can work on it.

The clip carries a music bed under the dialogue.  The bed is estimated from
the quietest moments of every band and subtracted, the speech band is
lifted, and what is left is decoded.

    python work/enhance.py 4.10 5.10
"""
import json
import sys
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


def min_stats_noise(mag, win=40, pct=15):
    """per bin noise floor from the quietest frames of a sliding window"""
    pad = np.pad(mag, ((0, 0), (win // 2, win - 1 - win // 2)), mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(pad, win, axis=1)
    return np.percentile(view, pct, axis=-1)[:, :mag.shape[1]]


def enhance(x, sr=SR, nfft=1024, over=3.0, floor=0.03, band=(200, 3600)):
    win = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(x, fs=sr, nperseg=nfft, noverlap=nfft // 2,
                           window=win, boundary=None, padded=False)
    mag = np.abs(Z)
    noise = min_stats_noise(mag)
    clean = np.maximum(mag - over * noise, floor * mag)
    # lift the speech band and cut the very top, where the music lives
    lo = np.searchsorted(f, band[0])
    hi = np.searchsorted(f, band[1])
    gain = np.ones_like(f)
    gain[:lo] = 0.0
    gain[hi:] = 0.25
    gain[lo:hi] = 1.6
    Y = clean * gain[:, None] * np.exp(1j * np.angle(Z))
    _, y = signal.istft(Y, fs=sr, nperseg=nfft, noverlap=nfft // 2,
                        window=win, boundary=True)
    y = y[:len(x)].astype(np.float32)
    return y / (np.abs(y).max() + 1e-9) * 0.9


def decode(model, x, sr=SR, grammar=None, alts=0):
    rec = KaldiRecognizer(model, sr)
    if grammar:
        rec.SetGrammar(json.dumps(grammar, ensure_ascii=False))
    rec.SetWords(True)
    if alts:
        rec.SetMaxAlternatives(alts)
    rec.AcceptWaveform((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return json.loads(rec.FinalResult())


FAMILY = ["батька", "батя", "батко", "батенька", "папа", "папаша", "отец",
          "дед", "дедушка", "бабушка", "мама", "брат", "сестра", "дядя"]
SWEAR = ["ага", "угу", "а", "блять", "блядь", "бля", "нахуй", "ебать",
         "хуй", "пидор", "чмо", "сука", "мудак", "проклятье"]


def main():
    SetLogLevel(-1)
    model = Model(MODEL_PATH)
    sr, x = read_wav("work/vid16.wav")
    e = enhance(x)
    with wave.open("work/vid_enhanced.wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(e, -1, 1) * 32767).astype(np.int16).tobytes())
    print("wrote work/vid_enhanced.wav")

    if len(sys.argv) > 1:
        a = float(sys.argv[1])
        b = float(sys.argv[2])
        seg = e[int(a * sr):int(b * sr)]
        for tag, gram in (("free", None), ("family", FAMILY), ("swear", SWEAR)):
            r = decode(model, seg, grammar=gram, alts=6)
            print(f"--- {tag}  {a}-{b}")
            if gram is None:
                for x2 in r.get("result", []):
                    print(f"     {x2['start']+a:6.2f}-{x2['end']+a:6.2f} "
                          f"{x2['word']:14s} {x2['conf']:.2f}")
            for al in r.get("alternatives", [])[:6]:
                print(f"     {al.get('confidence',0):8.1f} {al.get('text','')!r}")
        return

    print("=== whole clip, enhanced, free")
    r = decode(model, e, alts=6)
    for x2 in r.get("result", []):
        print(f"   {x2['start']:6.2f}-{x2['end']:6.2f} {x2['word']:16s} {x2['conf']:.2f}")
    for al in r.get("alternatives", [])[:6]:
        print(f"   {al.get('confidence',0):8.1f} {al.get('text','')!r}")


if __name__ == "__main__":
    main()

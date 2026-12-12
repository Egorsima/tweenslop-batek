"""Look closely at the opening of the track and at the voiced areas.

The first seconds of the track look different from the rest, so the
spectrogram is drawn large and the audio is decoded in many short slices.
"""
import json
import wave

import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def slice_view(x, sr, a, b):
    fig, ax = plt.subplots(2, 1, figsize=(14, 7))
    seg = x[int(a * sr):int(b * sr)]
    f, t, S = signal.stft(seg, fs=sr, nperseg=2048, noverlap=1792)
    D = 20 * np.log10(np.abs(S) + 1e-8)
    ax[0].imshow(D, aspect="auto", origin="lower", extent=[a, b, 0, 4000],
                 cmap="magma", vmin=-80, vmax=-25)
    ax[0].set_title(f"track {a}-{b} s, 0-4000 Hz")
    ax[1].plot(np.arange(a, b, 1 / sr), seg, lw=0.4)
    ax[1].set_title("waveform")
    plt.tight_layout()
    plt.savefig("work/mp3_head.png", dpi=100)
    plt.close()


def main():
    SetLogLevel(-1)
    sr, x = read_wav("work/mp316.wav")
    m = Model(MODEL_PATH)
    print("=== short slices over the first 4 s")
    for a in np.arange(0.0, 3.6, 0.3):
        b = a + 0.35
        seg = x[int(a * sr):int(b * sr)]
        rec = KaldiRecognizer(m, sr)
        rec.SetWords(True)
        rec.SetMaxAlternatives(3)
        rec.AcceptWaveform((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes())
        r = json.loads(rec.FinalResult())
        alts = r.get("alternatives", [])
        txt = alts[0].get("text", "") if alts else ""
        print(f"  {a:4.1f}-{b:4.1f}: {txt!r}")
    slice_view(x, sr, 0.0, 4.0)
    print("wrote work/mp3_head.png")


if __name__ == "__main__":
    main()

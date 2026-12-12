"""Is the opening of the track slowed down or sped up speech?

The first seconds of the track look like formant structures, so the audio
is resampled at several speeds and decoded at each of them.

    python work/mp3_slowed.py
"""
import json
import wave

import numpy as np
from scipy import signal

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def main():
    SetLogLevel(-1)
    sr, x = read_wav("work/mp316.wav")
    m = Model(MODEL_PATH)
    head = x[:int(3.4 * sr)]
    for r in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0]:
        n = int(len(head) * r)
        y = signal.resample(head, n).astype(np.float32)
        for tag, seg in (("head", y), ("whole", x)):
            s = seg if tag == "whole" else y
            rec = KaldiRecognizer(m, sr)
            rec.SetWords(True)
            rec.SetMaxAlternatives(3)
            rec.AcceptWaveform((np.clip(s, -1, 1) * 32767).astype(np.int16).tobytes())
            r_ = json.loads(rec.FinalResult())
            alts = r_.get("alternatives", [])
            t0 = alts[0].get("text", "") if alts else ""
            t1 = alts[1].get("text", "") if len(alts) > 1 else ""
            print(f"x{r:4.2f} {tag:5s} | {t0!r}  |  {t1!r}")


if __name__ == "__main__":
    main()

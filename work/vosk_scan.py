"""Scan the clip for a phrase with a sliding window.

For every window of the clip the recogniser is given a grammar that holds
one candidate phrase only.  The confidence it reports says how well the
phrase fits that piece of audio, so the best place for the phrase is found
by looking for the peak.

    python work/vosk_scan.py work/vid16.wav "батька" 0.30 0.90
"""
import json
import sys
import wave

import numpy as np
from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def score(model, sr, seg, phrase):
    rec = KaldiRecognizer(model, sr)
    rec.SetGrammar(json.dumps(phrase.split(), ensure_ascii=False))
    rec.SetWords(True)
    rec.AcceptWaveform((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes())
    r = json.loads(rec.FinalResult())
    best = 0.0
    span = None
    for x in r.get("result", []):
        if x["conf"] > best:
            best = x["conf"]
            span = (x["start"], x["end"])
    return best, span, r.get("text", "")


def main():
    SetLogLevel(-1)
    path = sys.argv[1]
    phrase = sys.argv[2]
    win = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
    step = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    sr, x = read_wav(path)
    model = Model(MODEL_PATH)
    rows = []
    n = int((len(x) / sr - win) / step) + 1
    for i in range(max(0, n)):
        a = i * step
        seg = x[int(a * sr):int((a + win) * sr)]
        seg = np.concatenate([seg, np.zeros(int(sr * 0.08), np.float32)])
        c, span, txt = score(model, sr, seg, phrase)
        rows.append((c, a, a + win, span, txt))
    rows.sort(reverse=True)
    print(f"phrase: {phrase!r}   window {win}s")
    for c, a, b, span, txt in rows[:15]:
        s = f"{span[0]+a:.2f}-{span[1]+a:.2f}" if span else "-"
        print(f"   conf {c:.3f}  window {a:6.2f}-{b:6.2f}  word {s:14s}  {txt}")


if __name__ == "__main__":
    main()

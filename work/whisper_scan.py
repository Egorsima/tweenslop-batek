"""Scan the clip for the best place of a phrase with Whisper.

The decoder is made to start with the phrase at every point of the clip,
and the probability it gives the phrase's own tokens is the score for that
place.  The phrase that really is in the clip stands out.

    python work/whisper_scan.py work/vid16.wav " батька" 2.8 12.8
"""
import sys
import wave

import numpy as np
from faster_whisper import WhisperModel

MODEL_DIR = "/tmp/whisper_model/package"
SR = 16000


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768


def score_at(model, x, a, b, prefix):
    seg = x[int(a * SR):int(b * SR)]
    segs, info = model.transcribe(seg, language="ru", beam_size=1,
                                  temperature=0.0, vad_filter=False,
                                  word_timestamps=True, prefix=prefix,
                                  condition_on_previous_text=False)
    out = []
    for s in segs:
        for w in s.words or []:
            out.append((w.word, w.probability))
    if not out:
        return 0.0, ""
    # only the tokens of the phrase itself count
    n = len(prefix.split())
    head = out[:n]
    if not head:
        return 0.0, ""
    return float(np.mean([h[1] for h in head])), " ".join(h[0].strip() for h in out[:4])


def main():
    path = sys.argv[1]
    phrases = sys.argv[2].split("|")
    lo = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    hi = float(sys.argv[4]) if len(sys.argv) > 4 else 99.0
    win = float(sys.argv[5]) if len(sys.argv) > 5 else 1.2
    model = WhisperModel(MODEL_DIR, device="cpu", compute_type="int8",
                          cpu_threads=4)
    sr, x = read_wav(path)
    for ph in phrases:
        rows = []
        a = lo
        while a + win <= hi:
            c, txt = score_at(model, x, a, a + win, ph)
            rows.append((c, a, txt))
            a += 0.2
        rows.sort(reverse=True)
        print(f"=== {ph!r}")
        for c, a, txt in rows[:8]:
            print(f"   p {c:.3f} at {a:6.2f}s  {txt!r}")


if __name__ == "__main__":
    main()

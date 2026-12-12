"""Pin down where a word is said in the clip.

The decoder is started with the phrase at a lot of nearby points, and the
window is kept short, so the place where the phrase is really said gives
a much higher probability than the places where it is not.

    python work/whisper_triage.py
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


def prefix_score(model, x, a, b, prefix):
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
    return float(out[0][1]), " ".join(o[0].strip() for o in out[:3])


def main():
    path = sys.argv[1]
    phrase = sys.argv[2]
    lo = float(sys.argv[3])
    hi = float(sys.argv[4])
    win = float(sys.argv[5]) if len(sys.argv) > 5 else 0.9
    step = float(sys.argv[6]) if len(sys.argv) > 6 else 0.1
    model = WhisperModel(MODEL_DIR, device="cpu", compute_type="int8",
                          cpu_threads=4)
    sr, x = read_wav(path)
    rows = []
    a = lo
    while a + win <= hi:
        c, txt = prefix_score(model, x, a, a + win, phrase)
        rows.append((c, a, txt))
        a += step
    rows.sort(reverse=True)
    print(f"=== {phrase!r}  window {win}s")
    for c, a, txt in rows[:12]:
        print(f"   p {c:.3f} at {a:6.2f}s  {txt!r}")


if __name__ == "__main__":
    main()

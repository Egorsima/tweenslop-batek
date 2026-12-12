"""Transcribe the clip with Whisper, with word level timings.

Whisper small in Russian gives a clean reading of the clip, so the words
are printed with the times they start and end at.  The same is done for
every short piece of the track.

    python work/whisper_words.py work/vid16.wav
"""
import sys
import wave

import numpy as np
from faster_whisper import WhisperModel

MODEL_DIR = "/tmp/whisper_model/package"


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "work/vid16.wav"
    lang = sys.argv[2] if len(sys.argv) > 2 else "ru"
    model = WhisperModel(MODEL_DIR, device="cpu", compute_type="int8",
                          cpu_threads=4)
    sr, x = read_wav(path)
    segs, info = model.transcribe(x, language=lang, beam_size=8,
                                  vad_filter=False, word_timestamps=True,
                                  condition_on_previous_text=False)
    print(f"=== {path}  {info.duration:.2f}s  language {info.language}")
    for s in segs:
        print(f"  [{s.start:6.2f}-{s.end:6.2f}] {s.text!r}")
        for w in s.words or []:
            print(f"        {w.start:6.2f}-{w.end:6.2f}  {w.word!r}  "
                  f"p={w.probability:.2f}")


if __name__ == "__main__":
    main()

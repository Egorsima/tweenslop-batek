"""Score a phrase against a piece of audio with Whisper.

The decoder is made to continue with the phrase, and the probability it
gives the phrase's own tokens is read off.  That makes the score of one
phrase comparable with the score of another on the same audio.

    python work/whisper_force.py 4.20 5.20 батька папа брат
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


def score_phrase(model, seg, phrase):
    """mean probability the decoder gives to the tokens of the phrase"""
    segs, info = model.transcribe(seg, language="ru", beam_size=1,
                                  temperature=0.0, vad_filter=False,
                                  word_timestamps=True, prefix=phrase,
                                  condition_on_previous_text=False,
                                  without_timestamps=False)
    out = []
    for s in segs:
        for w in s.words or []:
            out.append((w.word, w.probability, w.start, w.end))
    return out


def main():
    path = sys.argv[1]
    a = float(sys.argv[2])
    b = float(sys.argv[3])
    phrases = sys.argv[4:]
    model = WhisperModel(MODEL_DIR, device="cpu", compute_type="int8",
                          cpu_threads=4)
    sr, x = read_wav(path)
    seg = x[int(a * sr):int(b * sr)]
    print(f"segment {a}-{b} of {path}")
    for p in phrases:
        try:
            res = score_phrase(model, seg, p)
        except Exception as e:  # noqa: BLE001
            print(f"   {p!r:14s} error {e}")
            continue
        if not res:
            print(f"   {p!r:14s} no tokens")
            continue
        txt = " ".join(r[0].strip() for r in res)
        mp = float(np.mean([r[1] for r in res]))
        print(f"   {p!r:14s} mean p {mp:.3f}  -> {txt!r}")


if __name__ == "__main__":
    main()

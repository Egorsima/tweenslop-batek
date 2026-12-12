"""Read the two target words with Whisper, and look for words in the track.

Every short piece of the clip is decoded on its own with several decoding
settings, so a word that is really there is read the same way every time.
The track is decoded as well, over the whole of it and piece by piece.

    python work/whisper_probe.py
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


def probe(model, x, a, b, label, prompts=None):
    seg = x[int(a * 16000):int(b * 16000)]
    for tag, kw in (
        ("beam8", dict(beam_size=8, condition_on_previous_text=False)),
        ("beam5prev", dict(beam_size=5, condition_on_previous_text=True)),
        ("temp0", dict(beam_size=1, temperature=0.0,
                       condition_on_previous_text=False)),
    ):
        segs, info = model.transcribe(seg, language="ru", vad_filter=False,
                                      word_timestamps=True, **kw)
        text = " ".join(s.text.strip() for s in segs)
        print(f"   {label:12s} {tag:9s} {text!r}")
        for s in segs:
            for w in s.words or []:
                print(f"        {a + w.start:6.2f}-{a + w.end:6.2f} {w.word!r} "
                      f"p={w.probability:.2f}")


def main():
    model = WhisperModel(MODEL_DIR, device="cpu", compute_type="int8",
                          cpu_threads=4)
    sr, vid = read_wav("work/vid16.wav")
    sr, mp3 = read_wav("work/mp316.wav")

    print("=== clip, the two candidate places for батька")
    for a, b in [(4.10, 5.20), (8.80, 10.00)]:
        probe(model, vid, a, b, f"{a:.2f}-{b:.2f}")

    print("\n=== clip, the opening")
    probe(model, vid, 0.0, 1.00, "0.00-1.00")

    print("\n=== track, whole")
    for tag, kw in (("beam8", dict(beam_size=8)), ("beam1", dict(beam_size=1))):
        segs, info = model.transcribe(mp3, language="ru", vad_filter=False,
                                      condition_on_previous_text=False, **kw)
        print(f"  {tag}: " + " | ".join(s.text.strip() for s in segs))

    print("\n=== track, piece by piece")
    for a in np.arange(0.0, 16.6, 1.0):
        probe(model, mp3, a, a + 1.2, f"{a:.1f}")


if __name__ == "__main__":
    main()

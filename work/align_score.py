"""Force-align candidate words against a stretch and compare the scores.

PocketSphinx can be forced onto a given text with set_align_text(). The
resulting alignment carries a per-word score, so different candidate texts
can be compared directly instead of relying on which one the decoder
prefers.

    python work/align_score.py work/vid16.wav
"""
import os
import sys
import wave

import numpy as np
from pocketsphinx import Config, Decoder

MODEL = "/tmp/rup/ru_pocketsphinx-cmu-master"
LM = "/tmp/rup/lm.arpa"
DICT = "/tmp/rup/base_dictionary.txt"

CFG = dict(hmm=os.path.join(MODEL, "acoustic_model"), lm=LM, dict=DICT,
           samprate=16000, bestpath=True, remove_noise=True, logfn=os.devnull)


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def align(sr, x, text):
    """force alignment of text; returns (total score, [(word, score, start, end)])"""
    cfg = Config(**CFG)
    d = Decoder(cfg)
    d.set_align_text(text)
    d.start_utt()
    d.process_raw((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes(),
                  False, True)
    d.end_utt()
    h = d.hyp()
    total = h.score if h else -1e9
    words = []
    if h:
        a = d.get_alignment()
        for w in a:
            words.append((w.word, w.score, w.start_frame, w.end_frame))
    return total, words


def score_text(sr, x, text):
    """return the per-second normalised score of a forced alignment"""
    total, words = align(sr, x, text)
    return total, words


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "work/vid16.wav"
    a = float(sys.argv[2]) if len(sys.argv) > 2 else 8.25
    b = float(sys.argv[3]) if len(sys.argv) > 3 else 8.90
    texts = ["батька", "батя", "папа", "папаша", "отец", "дед", "дедушка",
             "бабушка", "мама", "брат", "сестра", "дядя", "тётя", "тетя"]
    sr, x = read_wav(path)
    seg = x[int(a * sr):int(b * sr)]
    print(f"segment {a}-{b} ({len(seg)/sr:.2f}s)")
    rows = []
    for t in texts:
        tot, ws = score_text(sr, seg, t)
        rows.append((tot, t, ws))
    rows.sort(reverse=True)
    for tot, t, ws in rows:
        d = " ".join(f"{w}[{sc:.0f} {s/100:.2f}-{e/100:.2f}]" for w, sc, s, e in ws)
        print(f"{tot:10.0f}  {t:12s} {d}")


if __name__ == "__main__":
    main()

"""Force-align every candidate phrase against every voiced stretch.

One decoder is built with a grammar that contains every candidate phrase,
so the phrases can be compared on exactly the same audio.  The ranking is
the acoustic evidence, not the language model's preference.

    python work/align_scan.py work/vid16.wav
"""
import os
import sys
import wave

import numpy as np
from pocketsphinx import Config, Decoder

MODEL = "/tmp/rup/ru_pocketsphinx-cmu-master"
DICT = "/tmp/rup/base_dictionary.txt"
GRAM = "/tmp/rup/scan.gram"

PHRASES = [
    "батька", "батя", "папа", "папаша", "отец", "дед", "дедушка",
    "мама", "бабушка", "брат", "сестра", "дядя", "тётя",
    "ага блять", "ага блядь", "ага", "угу", "блять", "блядь", "бля",
    "да", "нет", "не", "ну", "вот", "так", "ты", "вы", "кто", "что",
    "где", "как", "зачем", "почему", "уже", "все", "слышишь", "слышите",
    "смотри", "иди", "беги", "стой", "прячься", "убегай", "догоняй",
    "вернись", "возвращайся", "привет", "здарова", "пока", "давай",
    "работа", "деньги", "долг", "бизнес", "хватит", "тихо",
    "ебать", "нахуй", "сука", "пидор", "мудак", "чмо", "пиздец",
    "три голову", "сделал", "думать", "глаза", "то о чем", "уже вы",
    "что ты делаешь", "я не знаю", "ты кто такой", "иди нахуй",
]

SPANS = [(0.15, 0.96), (1.21, 2.07), (2.37, 2.79), (2.88, 3.96),
         (4.25, 5.20), (5.56, 6.40), (6.62, 7.27), (7.50, 8.57),
         (8.96, 10.00), (10.29, 12.62)]


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def dictionary_words():
    have = set()
    for line in open(DICT, encoding="utf-8"):
        have.add(line.split()[0])
    return {w for w in have if not w.endswith("(2)")}


def build_grammar(phrases, have):
    ok = []
    for p in phrases:
        toks = p.split()
        if all(t in have for t in toks):
            ok.append(p)
    open(GRAM, "w", encoding="utf-8").write(
        "#JSGF V1.0;\ngrammar root;\npublic <w> = (" +
        " | ".join(ok) + ");\n")
    return ok


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "work/vid16.wav"
    have = dictionary_words()
    phrases = build_grammar(PHRASES, have)
    print(f"{len(phrases)} phrases usable in the dictionary")
    sr, x = read_wav(path)
    cfg = Config(hmm=os.path.join(MODEL, "acoustic_model"), jsgf=GRAM,
                 dict=DICT, samprate=sr, bestpath=True, remove_noise=True,
                 logfn=os.devnull)
    dec = Decoder(cfg)
    for a, b in SPANS:
        seg = x[int(a * sr):int(b * sr)]
        pcm = (np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes()
        rows = []
        for p in phrases:
            dec.set_align_text(p)
            dec.start_utt()
            dec.process_raw(pcm, False, True)
            dec.end_utt()
            h = dec.hyp()
            if h is not None:
                rows.append((h.score, p, h.hypstr))
        rows.sort(reverse=True)
        print(f"=== {a:.2f}-{b:.2f} ({b-a:.2f}s)")
        for sc, p, hyp in rows[:6]:
            print(f"    {sc:9.1f}  {p:22s} -> {hyp}")
        print()


if __name__ == "__main__":
    main()

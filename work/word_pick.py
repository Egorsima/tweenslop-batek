"""Locate the target words with word level posteriors.

Every candidate is decoded against a grammar that holds all of them, and
the posterior the decoder reports for each word is compared.  This is far
more reliable than reading the top hypothesis, because the posteriors of
all the candidates come from the same search.

    python work/word_pick.py work/vid16.wav 4.10 5.10
"""
import os
import sys
import wave

import numpy as np
from pocketsphinx import Config, Decoder

MODEL = "/tmp/rup/ru_pocketsphinx-cmu-master"
LM = "/tmp/rup/lm.arpa"
DICT = "/tmp/rup/base_dictionary.txt"
GRAM = "/tmp/rup/pick2.gram"

CANDS = [
    "батька", "батя", "батко", "батенька", "папа", "папаша", "отец", "дед",
    "дедушка", "бабушка", "мама", "брат", "сестра", "дядя", "тётя", "тетя",
    "ага", "угу", "да", "нет", "не", "ну", "вот", "так", "ты", "вы", "кто",
    "что", "где", "как", "зачем", "почему", "уже", "все", "всё", "слышишь",
    "слышите", "смотри", "смотрите", "иди", "идите", "беги", "стой",
    "погоди", "прячься", "спрячься", "убегай", "догоняй", "вернись",
    "возвращайся", "прощай", "привет", "пока", "давай", "работа", "деньги",
    "долг", "бизнес", "хватит", "тихо", "телефон", "камера", "блять",
    "блядь", "бля", "ебать", "ебаный", "нахуй", "сука", "пидор", "мудак",
    "чмо", "долбоеб", "пиздец", "хуй", "охуй", "заебись", "короче", "типа",
    "вообще", "потому", "если", "когда", "потом", "сейчас", "сразу",
    "опять", "ещё", "еще", "ведь", "же", "конечно", "ладно", "заходи",
    "зайди", "сделал", "сделала", "говорю", "говоря", "тебя", "него", "мне",
    "нам", "вам", "себе", "там", "тут", "идиот", "дурак", "крыса", "мышь",
]


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def main():
    path = sys.argv[1]
    a = float(sys.argv[2])
    b = float(sys.argv[3])
    have = set()
    for line in open(DICT, encoding="utf-8"):
        have.add(line.split()[0])
    have = {w for w in have if not w.endswith("(2)")}
    words = [w for w in CANDS if w in have]
    open(GRAM, "w", encoding="utf-8").write(
        "#JSGF V1.0;\ngrammar root;\npublic <w> = (" + " | ".join(words) + ");\n")
    print(f"{len(words)} candidates")
    sr, x = read_wav(path)
    seg = x[int(a * sr):int(b * sr)]
    cfg = Config(hmm=os.path.join(MODEL, "acoustic_model"), jsgf=GRAM,
                 dict=DICT, samprate=sr, bestpath=True, remove_noise=True,
                 logfn=os.devnull)
    dec = Decoder(cfg)
    dec.start_utt()
    dec.process_raw((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes(),
                    False, True)
    dec.end_utt()
    rows = []
    for s in dec.seg():
        if s.word in ("<s>", "</s>", "<sil>"):
            continue
        rows.append((s.prob, s.word, s.start_frame / 100, s.end_frame / 100))
    rows.sort(reverse=True)
    print(f"segment {a}-{b}")
    for p, w, s0, s1 in rows:
        print(f"   p={p:.3f}  {w:14s} {s0+a:.2f}-{s1+a:.2f}")


if __name__ == "__main__":
    main()

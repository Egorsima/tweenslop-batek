"""Look for a set of candidate words in the clip and say when they were said.

    python work/asr_kws.py work/vid16.wav
"""
import os
import sys
import wave

import numpy as np
from pocketsphinx import Config, Decoder

MODEL = "/tmp/rup/ru_pocketsphinx-cmu-master"
LM = "/tmp/rup/lm.arpa"
DICT = "/tmp/rup/base_dictionary.txt"

CANDS = [
    "батька", "батя", "папа", "отец", "дед", "дедушка",
    "ага", "угу", "угу_угу", "да", "нет", "ура", "ау", "эй", "о", "а",
    "блядь", "бля", "ебать", "ебаный", "нахуй", "сука", "пидор", "мудак",
    "чмо", "дурак", "идиот", "убей", "убить",
    "привет", "здарова", "хай", "пока",
    "ты", "что", "как", "зачем", "почему", "кто", "где", "когда",
    "мне", "нам", "меня", "тебя", "сделал", "был", "было", "есть",
    "слышишь", "слышите", "погоди", "подожди", "стой", "иди", "беги",
    "догоняй", "догоняю", "убегаешь", "спрячься", "прячься",
    "возвращайся", "вернись", "прощай", "всем", "голос", "три", "голову",
    "давай", "пойдем", "пойдём", "короче", "типа", "кстати",
    "мама", "мать", "тетя", "дядя", "брат", "сестра", "сосед",
]


def read_wav(path):
    with wave.open(path, "rb") as w:
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).tobytes()


def main():
    path = sys.argv[1]
    have = set()
    for line in open(DICT, encoding="utf-8"):
        have.add(line.split()[0])
    have = {w for w in have if not w.endswith("(2)")}
    words = [w for w in CANDS if w in have]
    print("keywords:", len(words))
    kf = "/tmp/rup/kws.txt"
    with open(kf, "w", encoding="utf-8") as f:
        for w in words:
            f.write(f"{w} 10\n")

    config = Config(hmm=os.path.join(MODEL, "acoustic_model"),
                    lm=LM, dict=DICT, samprate=16000, bestpath=True,
                    remove_noise=True, logfn=os.devnull)
    dec = Decoder(config)
    dec.add_kws("kws", kf)
    dec.activate_search("kws")
    dec.start_utt()
    dec.process_raw(read_wav(path), False, True)
    dec.end_utt()
    kws = dec.get_kws()
    rows = []
    for k in kws:
        if isinstance(k, str):
            rows.append((0.0, 0.0, k))
        else:
            name = getattr(k, "prob_word", None) or getattr(k, "word", "")
            rows.append((k.start_frame / 100, k.end_frame / 100, str(name)))
    rows.sort()
    for a, b, w in rows:
        print(f"  {a:6.2f} - {b:6.2f}  {w}")

    print("\nN-best:")
    for i, h in enumerate(dec.nbest()):
        print(f"  {i}: {h.hypstr}")


if __name__ == "__main__":
    main()

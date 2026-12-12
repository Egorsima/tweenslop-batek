"""Pick the best word for every spoken stretch of the clip.

The clip is first split into the stretches where somebody talks, then each
stretch is decoded on its own against a list of candidate words, so the
recogniser has to choose one of them.

    python work/asr_pick.py work/vid16.wav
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
    "батька", "батя", "папа", "отец", "мама", "брат", "дед",
    "ага", "угу", "да", "нет", "ура", "а", "о", "ну", "на", "и", "или",
    "ты", "что", "как", "зачем", "почему", "кто", "где", "вы", "уже",
    "три", "голову", "было", "сделал", "думать", "глаза", "то", "им",
    "блядь", "бля", "ебать", "ебаный", "нахуй", "сука", "пидор", "мудак",
    "чмо", "дурак", "идиот", "иди", "беги", "стой", "погоди",
    "слышишь", "слышите", "спрячься", "прячься", "догоняй",
    "возвращайся", "вернись", "прощай", "всем",
    "привет", "здарова", "хай", "пока", "давай", "короче", "типа",
    "работа", "работать", "деньги", "долг", "бизнес", "папаша",
    "хватит", "тихо", "стойте", "снимите", "камера", "телефон",
]


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        data = w.readframes(w.getnframes())
    return sr, np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768


def segments(sr, x):
    """where somebody talks, found with the full language model"""
    config = Config(hmm=os.path.join(MODEL, "acoustic_model"),
                    lm=LM, dict=DICT, samprate=sr, bestpath=True,
                    remove_noise=True, logfn=os.devnull)
    dec = Decoder(config)
    dec.start_utt()
    dec.process_raw((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes(),
                    False, True)
    dec.end_utt()
    out = []
    for s in dec.seg():
        if s.word in ("<s>", "</s>", "<sil>"):
            continue
        out.append((s.start_frame / 100, s.end_frame / 100, s.word))
    return out


def pick(sr, x, a, b, words):
    """decode one stretch against the list of candidates"""
    gf = "/tmp/rup/pick.gram"
    open(gf, "w", encoding="utf-8").write(
        "#JSGF V1.0;\ngrammar root;\npublic <w> = (" +
        " | ".join(words) + ");\n")
    config = Config(hmm=os.path.join(MODEL, "acoustic_model"),
                    jsgf=gf, dict=DICT, samprate=sr, bestpath=True,
                    remove_noise=True, logfn=os.devnull)
    dec = Decoder(config)
    seg = x[int(a * sr):int(b * sr)]
    dec.start_utt()
    dec.process_raw((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes(),
                    False, True)
    dec.end_utt()
    best = [(s.start_frame / 100, s.end_frame / 100, s.word) for s in dec.seg()]
    return best


if __name__ == "__main__":
    path = sys.argv[1]
    sr, x = read_wav(path)
    have = set()
    for line in open(DICT, encoding="utf-8"):
        have.add(line.split()[0])
    have = {w for w in have if not w.endswith("(2)")}
    words = [w for w in CANDS if w in have]
    print("candidates:", len(words))
    segs = segments(sr, x)
    print(f"{'from':>7} {'to':>7}  {'heard':>14}  ->  guesses")
    for a, b, w in segs:
        guesses = pick(sr, x, max(0, a - 0.08), b + 0.10, words)
        g = " ".join(gg[2] for gg in guesses if gg[2] not in ("<s>", "</s>"))
        print(f"{a:7.2f} {b:7.2f}  {w:>14}  ->  {g}")

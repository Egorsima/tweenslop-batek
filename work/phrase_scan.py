"""Look for the two phrases with word level spans.

Each candidate phrase is given to the recogniser on its own and the spans
it reports are collected, so a phrase that really is in the clip shows one
tight, confident stretch, while a phrase that is not there has no span at
all or a very spread out one.

    python work/phrase_scan.py
"""
import json
import wave

import numpy as np
from scipy import signal

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"
SR = 16000

PHRASES = [
    "батька", "батя", "батко", "папа", "папаша", "отец", "дед", "дедушка",
    "бабушка", "мама", "брат", "сестра", "дядя",
    "а блять", "ага блять", "ага", "угу", "блять", "блядь", "бля",
    "да", "нет", "ну", "вот", "ты", "вы", "кто", "что", "где", "как",
    "зачем", "почему", "уже", "все", "слышишь", "смотри", "иди", "беги",
    "стой", "прячься", "убегай", "догоняй", "вернись", "возвращайся",
    "привет", "пока", "давай", "работа", "деньги", "долг", "бизнес",
    "хватит", "тихо", "телефон", "камера", "ебать", "нахуй", "сука",
    "пидор", "мудак", "чмо", "долбоеб", "пиздец", "хуй", "заебись",
    "короче", "типа", "вообще", "потому", "если", "когда", "потом",
    "сейчас", "сразу", "опять", "еще", "ведь", "же", "конечно", "ладно",
    "сделал", "сделала", "говорю", "тебя", "него", "мне", "нам", "вам",
    "себе", "там", "тут", "идиот", "дурак", "крыса", "мышь",
]


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def band(x, lo, hi, sr=SR):
    sos = signal.butter(4, [lo / (sr / 2), hi / (sr / 2)], btype="band", output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def scan(model, x, phrase, win, step=0.04):
    best = []
    a = 0.0
    dur = len(x) / SR
    while a + win <= dur:
        seg = x[int(a * SR):int((a + win) * SR)]
        rec = KaldiRecognizer(model, SR)
        rec.SetGrammar(json.dumps(phrase.split(), ensure_ascii=False))
        rec.SetWords(True)
        rec.AcceptWaveform((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes())
        r = json.loads(rec.FinalResult())
        words = r.get("result", [])
        if len(words) == len(phrase.split()):
            c = min(w["conf"] for w in words)
            span = (words[0]["start"] + a, words[-1]["end"] + a)
            tight = span[1] - span[0]
            best.append((c, -tight, a, span))
        a += step
    best.sort(reverse=True)
    return best


def main():
    SetLogLevel(-1)
    model = Model(MODEL_PATH)
    sr, x = read_wav("work/vid16.wav")
    xb = band(x, 200, 3400)

    for phrase in ("батька", "папа", "а блять", "ага блять", "блять", "а",
                   "батя", "брат", "ебать", "нахуй", "пидор"):
        for tag, sig in (("raw", x), ("band", xb)):
            win = 0.75 if len(phrase.split()) > 1 else 0.5
            res = scan(model, sig, phrase, win)
            if not res:
                print(f"  {phrase!r:12s} {tag:4s}  no fit")
                continue
            c, _, a, span = res[0]
            print(f"  {phrase!r:12s} {tag:4s}  conf {c:.2f}  span "
                  f"{span[0]:.2f}-{span[1]:.2f}  window {a:.2f}")


if __name__ == "__main__":
    main()

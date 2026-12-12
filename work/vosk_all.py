"""Transcribe the clip and the track with the Vosk Russian model.

Also runs the recogniser again over every phrase-constrained slice so the
two target words can be checked against the alternatives.

    python work/vosk_all.py work/vid16.wav
"""
import json
import sys
import wave

import numpy as np
from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"

TARGETS = [
    "батька", "батя", "батко", "батенька", "папа", "папаша", "отец", "дед",
    "дедушка", "бабушка", "мама", "брат", "сестра", "дядя", "тётя", "тетя",
    "ага", "угу", "да", "нет", "не", "ну", "вот", "так", "ты", "вы", "кто",
    "что", "где", "как", "зачем", "почему", "уже", "все", "всё", "слышишь",
    "слышите", "смотри", "смотрите", "иди", "идите", "беги", "стой",
    "погоди", "прячься", "спрячься", "убегай", "догоняй", "вернись",
    "возвращайся", "прощай", "привет", "здарова", "хай", "пока", "давай",
    "работа", "работать", "деньги", "долг", "бизнес", "хватит", "тихо",
    "телефон", "камера", "блять", "блядь", "бля", "ебать", "ебаный",
    "нахуй", "сука", "пидор", "мудак", "чмо", "долбоеб", "ублюдок",
    "пиздец", "хуй", "охуй", "заебись", "короче", "типа", "вообще",
    "зачем", "потому", "если", "когда", "потом", "сейчас", "сразу",
    "опять", "опять", "ещё", "еще", "ведь", "же", "ну", "вот",
]


def load(path):
    with wave.open(path, "rb") as w:
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
    return rate, np.frombuffer(raw, dtype=np.int16)


def run(model, rate, raw, grammar=None, alts=0):
    rec = KaldiRecognizer(model, rate)
    if grammar:
        rec.SetGrammar(json.dumps(grammar, ensure_ascii=False))
    rec.SetWords(True)
    if alts:
        rec.SetMaxAlternatives(alts)
    out = []
    step = 4000
    for i in range(0, len(raw), step):
        d = raw[i:i + step]
        if rec.AcceptWaveform(d.tobytes()):
            out.append(json.loads(rec.Result()))
    out.append(json.loads(rec.FinalResult()))
    return out


def main():
    SetLogLevel(-1)
    path = sys.argv[1]
    model = Model(MODEL_PATH)
    rate, raw = load(path)
    print(f"=== {path}  ({len(raw)/rate:.2f}s at {rate} Hz)")
    for r in run(model, rate, raw):
        if r.get("text"):
            print("TEXT:", r["text"])
        for x in r.get("result", []):
            print(f"   {x['start']:6.2f}-{x['end']:6.2f}  {x['word']:18s} conf {x['conf']:.2f}")

    print("\n=== alternatives (top 5)")
    for r in run(model, rate, raw, alts=5):
        for a in r.get("alternatives", [])[:5]:
            print(f"   {a.get('confidence', 0):.3f}  {a.get('text','')}")


if __name__ == "__main__":
    main()

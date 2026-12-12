"""Locate the words in both sources with a rich grammar.

A large candidate vocabulary is given to the recogniser for the track and
for the clip, and the words it reports with their times and confidences
are printed.  The band limited version is used as well, because it takes
the music out of the way.

    python work/locate_words.py
"""
import json
import wave

import numpy as np
from scipy import signal

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"
SR = 16000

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
    "убрался", "обратить", "горя", "допов", "из", "тот", "делал",
    "почистил", "какому", "либо", "растят", "тыкая", "сейчас", "пойду",
    "проверю", "найдется", "повреждает", "даже", "буроздят", "захотел",
]


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def band(x, lo, hi, sr=SR):
    sos = signal.butter(4, [lo / (sr / 2), hi / (sr / 2)], btype="band", output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def run(model, x, grammar, sr=SR):
    rec = KaldiRecognizer(model, sr)
    rec.SetGrammar(json.dumps(grammar, ensure_ascii=False))
    rec.SetWords(True)
    rec.AcceptWaveform((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return json.loads(rec.FinalResult())


def show(tag, r):
    print(f"--- {tag}")
    for w in r.get("result", []):
        print(f"    {w['start']:6.2f}-{w['end']:6.2f}  {w['word']:16s} {w['conf']:.2f}")


def main():
    SetLogLevel(-1)
    model = Model(MODEL_PATH)
    for path in ("work/mp316.wav", "work/vid16.wav"):
        sr, x = read_wav(path)
        print(f"\n================ {path}")
        for tag, sig in (("full", x), ("band", band(x, 200, 3400))):
            show(f"{path} {tag} free", run(model, sig, ["[unk]"]) if False else
                 _free(model, sig))
            show(f"{path} {tag} grammar", run(model, sig, CANDS))


def _free(model, x, sr=SR):
    rec = KaldiRecognizer(model, sr)
    rec.SetWords(True)
    rec.AcceptWaveform((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return json.loads(rec.FinalResult())


if __name__ == "__main__":
    main()

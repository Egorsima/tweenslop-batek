"""Score every candidate word against every stretch of the clip.

Each candidate is decoded on its own, with a grammar that contains only
that word.  The confidence the recogniser reports is then a direct measure
of how well the word fits the audio, so the candidates can be ranked.

    python work/vosk_word_score.py work/vid16.wav 4.20 5.00
"""
import json
import sys
import wave

import numpy as np
from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"

WORDS = [
    "батька", "батя", "батко", "батенька", "папа", "папаша", "отец", "дед",
    "дедушка", "бабушка", "мама", "брат", "сестра", "дядя", "тётя", "тетя",
    "ага", "угу", "да", "нет", "не", "ну", "вот", "так", "ты", "вы", "кто",
    "что", "где", "как", "зачем", "почему", "уже", "все", "всё", "слышишь",
    "слышите", "смотри", "смотрите", "иди", "идите", "беги", "стой",
    "погоди", "прячься", "спрячься", "убегай", "догоняй", "вернись",
    "возвращайся", "прощай", "привет", "пока", "давай", "работа", "деньги",
    "долг", "бизнес", "хватит", "тихо", "телефон", "камера", "блять",
    "блядь", "бля", "ебать", "нахуй", "сука", "пидор", "мудак", "чмо",
    "долбоеб", "пиздец", "хуй", "охуй", "заебись", "короче", "типа",
    "вообще", "потому", "если", "когда", "потом", "сейчас", "сразу",
    "опять", "ещё", "еще", "ведь", "же", "конечно", "ладно", "ладно",
    "вышел", "вышла", "заходи", "зайди", "сделал", "сделала", "говорю",
    "говоря", "тебя", "него", "мне", "нам", "вам", "себе", "там", "тут",
]


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def score_word(model, sr, seg, word):
    rec = KaldiRecognizer(model, sr)
    rec.SetGrammar(json.dumps([word], ensure_ascii=False))
    rec.SetWords(True)
    rec.AcceptWaveform((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes())
    r = json.loads(rec.FinalResult())
    txt = r.get("text", "")
    conf = 0.0
    for x in r.get("result", []):
        if x["word"] == word:
            conf = max(conf, x["conf"])
    if not conf and txt:
        conf = 0.001
    return txt, conf


def main():
    SetLogLevel(-1)
    path = sys.argv[1]
    a = float(sys.argv[2])
    b = float(sys.argv[3])
    sr, x = read_wav(path)
    model = Model(MODEL_PATH)
    seg = x[int(a * sr):int(b * sr)]
    seg = np.concatenate([seg, np.zeros(int(sr * 0.1), np.float32)])
    rows = []
    for w in WORDS:
        txt, c = score_word(model, sr, seg, w)
        rows.append((c, w, txt))
    rows.sort(reverse=True)
    print(f"segment {a:.2f}-{b:.2f} ({len(seg)/sr:.2f}s)")
    for c, w, txt in rows[:20]:
        print(f"   {c:6.3f}  {w:14s} -> {txt}")


if __name__ == "__main__":
    main()

"""Russian recognition with the Vosk small model, optionally grammar restricted.

    python work/vosk_grammar.py work/vid16.wav
"""
import json
import sys
import wave

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"

CANDS = [
    "батька", "батя", "батко", "папа", "папаша", "отец", "дед", "дедушка",
    "бабушка", "мама", "брат", "сестра", "дядя", "тётя", "тетя",
    "ага", "угу", "да", "нет", "не", "ну", "вот", "так", "ты", "вы", "кто",
    "что", "где", "как", "зачем", "почему", "уже", "все", "всё", "слышишь",
    "слышите", "смотри", "смотрите", "иди", "идите", "беги", "стой",
    "погоди", "прячься", "спрячься", "убегай", "догоняй", "вернись",
    "возвращайся", "прощай", "привет", "здарова", "хай", "пока", "давай",
    "работа", "работать", "деньги", "долг", "бизнес", "хватит", "тихо",
    "телефон", "камера", "блять", "блядь", "бля", "ебать", "ебаный",
    "нахуй", "сука", "пидор", "мудак", "чмо", "долбоеб", "ублюдок",
    "пиздец", "хуй", "охуй", "заебись",
]


def transcribe(path, grammar=None, words=True):
    model = Model(MODEL_PATH)
    out = []
    with wave.open(path, "rb") as w:
        rate = w.getframerate()
        rec = KaldiRecognizer(model, rate, json.dumps({"grammar": grammar})) if grammar \
            else KaldiRecognizer(model, rate)
        rec.SetWords(words)
        while True:
            data = w.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                out.append(json.loads(rec.Result()))
        out.append(json.loads(rec.FinalResult()))
    return out


def main():
    path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "free"
    if mode == "free":
        for r in transcribe(path):
            if r.get("text"):
                print("TEXT:", r["text"])
            for x in r.get("result", []):
                print(f"   {x['start']:6.2f}-{x['end']:6.2f}  {x['word']:16s} conf {x['conf']:.2f}")
    else:
        for r in transcribe(path, CANDS):
            for x in r.get("result", []):
                print(f"   {x['start']:6.2f}-{x['end']:6.2f}  {x['word']:16s} conf {x['conf']:.2f}")


if __name__ == "__main__":
    SetLogLevel(-1)
    main()

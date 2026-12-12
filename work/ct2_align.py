"""Score candidate phrases against the clip with forced alignment.

The Whisper encoder is run once over the clip, and then every candidate
phrase is forced onto the encoded audio.  The score the decoder gives the
forced tokens is compared between the candidates, so the phrase that is
really in the clip stands out.

    python work/ct2_align.py work/vid16.wav
"""
import sys
import wave

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.tokenizer import Tokenizer

MODEL_DIR = "/tmp/whisper_model/package"

CANDIDATES = [
    "батька", "батя", "батко", "папа", "папаша", "отец", "дед", "дедушка",
    "бабушка", "мама", "брат", "сестра", "дядя", "тётя",
    "а бля", "а блять", "а блядь", "ага", "угу", "блять", "блядь", "бля",
    "да", "нет", "ну", "вот", "ты", "вы", "кто", "что", "где", "как",
    "зачем", "почему", "уже", "все", "слышишь", "смотри", "иди", "беги",
    "стой", "прячься", "убегай", "догоняй", "вернись", "возвращайся",
    "привет", "пока", "давай", "работа", "деньги", "долг", "бизнес",
    "хватит", "тихо", "телефон", "камера", "ебать", "нахуй", "сука",
    "пидор", "мудак", "чмо", "долбоеб", "пиздец", "хуй", "заебись",
    "короче", "типа", "вообще", "потому", "если", "когда", "потом",
    "сейчас", "сразу", "опять", "еще", "ведь", "же", "конечно", "ладно",
    "сделал", "сделала", "говорю", "тебя", "него", "мне", "нам", "вам",
    "себе", "там", "тут", "идиот", "дурак", "крыса", "мышь", "сиди",
    "дворе", "убрался", "боросят", "чистю", "проверю", "пойду",
]


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "work/vid16.wav"
    sr, x = read_wav(path)
    wm = WhisperModel(MODEL_DIR, device="cpu", compute_type="int8",
                       cpu_threads=4)
    tok = Tokenizer(wm.hf_tokenizer, True, task="transcribe", language="ru")

    features = np.asarray(wm.feature_extractor(x), dtype=np.float32)
    n = features.shape[-1]
    enc = wm.model.encode(features, [n])
    print(f"features {features.shape}  encoder {enc.shape}")

    rows = []
    for cand in CANDIDATES:
        tokens = tok.encode(" " + cand)
        if not tokens:
            continue
        res = wm.model.align(enc, tok.sot_sequence, [tokens], [n])
        r = res[0]
        probs = list(r.text_token_probs)
        sc = float(np.mean(probs)) if probs else 0.0
        t0 = float(r.start_times[0]) * 0.02
        t1 = float(r.end_times[-1]) * 0.02
        rows.append((sc, cand, t0, t1))

    rows.sort(reverse=True)
    print("=== best fits")
    for sc, cand, t0, t1 in rows[:30]:
        print(f"   {sc:8.3f}  {cand:14s}  {t0:6.2f}-{t1:6.2f}s")


if __name__ == "__main__":
    main()

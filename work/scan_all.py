"""Discriminative sliding window test for each candidate word.

Every candidate word is given to the recogniser on its own, in a window
that slides across the clip.  A word that is really in the clip shows one
sharp peak, while a word that is not there stays flat.  Running the same
test for all the candidates therefore says which word fits which spot.

    python work/scan_all.py
"""
import json
import sys
import wave

import numpy as np
from scipy import signal

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"
SR = 16000

FAMILY = ["батька", "батя", "батко", "батенька", "папа", "папаша", "отец",
          "дед", "дедушка", "бабушка", "мама", "брат", "сестра", "дядя"]
SWEAR = ["блять", "блядь", "бля", "нахуй", "ебать", "ебаный", "хуй",
         "пидор", "чмо", "сука", "мудак", "долбоеб", "пиздец", "охуй"]
INTERJ = ["ага", "угу", "а", "угу", "ну", "вот", "да", "нет"]
TOTALS = ["тот", "делал", "сделал", "почистил", "убрался", "тебя", "горя",
          "пойду", "проверю", "сейчас", "какому", "либо", "растят",
          "повреждает", "даже", "ты", "вы", "не", "ну", "так", "вот"]


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def band(x, lo, hi, sr=SR):
    sos = signal.butter(4, [lo / (sr / 2), hi / (sr / 2)], btype="band", output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def score(model, seg, word):
    rec = KaldiRecognizer(model, SR)
    rec.SetGrammar(json.dumps([word], ensure_ascii=False))
    rec.SetWords(True)
    rec.AcceptWaveform((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes())
    r = json.loads(rec.FinalResult())
    best = 0.0
    span = None
    for w in r.get("result", []):
        if w["conf"] > best:
            best = w["conf"]
            span = (w["start"], w["end"])
    return best, span


def scan_group(model, x, words, win, step, label):
    print(f"\n===== {label}   (window {win}s)")
    rows = []
    for word in words:
        peak = 0.0
        peak_at = 0.0
        peak_span = None
        prof = []
        a = 0.0
        while a + win <= len(x) / SR:
            seg = x[int(a * SR):int((a + win) * SR)]
            c, span = score(model, seg, word)
            prof.append((c, a))
            if c > peak:
                peak = c
                peak_at = a
                peak_span = span
            a += step
        prof.sort(reverse=True)
        rows.append((peak, peak_at, word, peak_span))
        print(f"   {word:12s} peak {peak:.3f} at {peak_at:6.2f}s "
              f"span {peak_span}   next: "
              + " ".join(f"{c:.2f}@{a:.2f}" for c, a in prof[1:4]))
    rows.sort(reverse=True)
    print(f"   ranking: " + " > ".join(f"{w}({p:.2f}@{a:.2f})" for p, a, w, _ in rows[:6]))


def main():
    SetLogLevel(-1)
    model = Model(MODEL_PATH)
    sr, x = read_wav("work/vid16.wav")
    xb = band(x, 220, 3400)
    dur = len(x) / SR
    for label, sig in (("raw", x), ("band", xb)):
        scan_group(model, sig, FAMILY, 0.45, 0.05, f"{label} family")
        scan_group(model, sig, SWEAR, 0.45, 0.05, f"{label} swear")
        scan_group(model, sig, INTERJ, 0.35, 0.05, f"{label} interjections")


if __name__ == "__main__":
    main()

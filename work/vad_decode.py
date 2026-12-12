"""Precise voice-activity detection and per-segment Russian decoding.

The clip alternates between two speakers, so every voiced stretch is decoded
on its own: first with the full language model, then against a restricted
grammar so that the decoder has to choose between the target words.

    python work/vad_decode.py work/vid16.wav
"""
import os
import sys
import wave

import numpy as np
from scipy import ndimage, signal

from pocketsphinx import Config, Decoder

MODEL = "/tmp/rup/ru_pocketsphinx-cmu-master"
LM = "/tmp/rup/lm.arpa"
DICT = "/tmp/rup/base_dictionary.txt"

TARGETS = [
    "батька", "батя", "папа", "папаша", "отец", "дед", "дедушка", "бабушка",
    "мама", "брат", "сестра", "дядя", "тётя",
    "ага", "угу", "да", "нет", "не", "а", "ну", "о", "и", "вот", "так",
    "ты", "вы", "он", "она", "мы", "кто", "что", "где", "как", "зачем",
    "почему", "когда", "уже", "ещё", "еще", "всё", "все", "вот_теперь",
    "сделал", "сделала", "думать", "думаю", "глаза", "голову", "три",
    "слышишь", "слышите", "смотри", "смотрите", "иди", "идите", "беги",
    "стой", "погоди", "прячься", "спрячься", "убегай", "догоняй",
    "вернись", "возвращайся", "прощай", "привет", "здарова", "хай", "пока",
    "давай", "работа", "работать", "деньги", "долг", "бизнес", "хватит",
    "тихо", "телефон", "камера", "блять", "блядь", "бля", "ебать", "ебаный",
    "нахуй", "сука", "пидор", "мудак", "чмо", "долбоёб", "долбоеб",
    "ублюдок", "пиздец", "охуенно", "заебись", "охуй", "хуй",
]


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        d = w.readframes(n)
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def vad(sr, x):
    """energy + zero-crossing voice activity, smoothed"""
    win = int(sr * 0.02)
    e = np.sqrt(np.convolve(x ** 2, np.ones(win) / win, mode="same"))
    db = 20 * np.log10(e + 1e-8)
    floor = np.percentile(db, 10)
    thr = floor + 8.0
    act = db > thr
    act = ndimage.binary_dilation(act, iterations=int(sr * 0.03 / (sr / win)))
    act = ndimage.binary_closing(act, structure=np.ones(int(sr * 0.08)))
    # drop very short islands
    lab, n = ndimage.label(act)
    out = np.zeros_like(act)
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() / sr > 0.06:
            out |= m
    t = np.arange(len(x)) / sr
    segs = []
    idx = np.where(np.diff(out.astype(int)) != 0)[0]
    starts = list(idx[::2])
    ends = list(idx[1::2])
    if out[0]:
        starts = [0] + starts
    if out[-1]:
        ends = ends + [len(out) - 1]
    for a, b in zip(starts, ends):
        segs.append((a / sr, b / sr))
    return segs, db, thr, floor


def decode_free(sr, x):
    cfg = Config(hmm=os.path.join(MODEL, "acoustic_model"), lm=LM, dict=DICT,
                 samprate=sr, bestpath=True, remove_noise=True, logfn=os.devnull)
    d = Decoder(cfg)
    d.start_utt()
    d.process_raw((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes(),
                  False, True)
    d.end_utt()
    segs = [(s.start_frame / 100.0, s.end_frame / 100.0, s.word, s.prob)
            for s in d.seg()]
    return segs


def decode_pick(sr, x, words):
    gf = "/tmp/rup/pick.gram"
    open(gf, "w", encoding="utf-8").write(
        "#JSGF V1.0;\ngrammar root;\npublic <w> = (" +
        " | ".join(words) + ");\n")
    cfg = Config(hmm=os.path.join(MODEL, "acoustic_model"), jsgf=gf, dict=DICT,
                 samprate=sr, bestpath=True, remove_noise=True, logfn=os.devnull)
    d = Decoder(cfg)
    d.start_utt()
    d.process_raw((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes(),
                  False, True)
    d.end_utt()
    return [(s.start_frame / 100.0, s.end_frame / 100.0, s.word, s.prob)
            for s in d.seg()]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "work/vid16.wav"
    sr, x = read_wav(path)
    have = set()
    for line in open(DICT, encoding="utf-8"):
        have.add(line.split()[0])
    words = [w for w in TARGETS if w in have]
    print(f"{len(words)} candidate words in the dictionary")

    segs, db, thr, floor = vad(sr, x)
    print(f"floor {floor:.1f} dB thr {thr:.1f} dB -> {len(segs)} voiced stretches")
    for a, b in segs:
        print(f"  {a:6.2f}-{b:6.2f}  ({b-a:.2f}s)")

    print("\nper-stretch decoding")
    for a, b in segs:
        if b - a < 0.08:
            continue
        seg = x[int(a * sr):int(b * sr)]
        # pad a little so the decoder sees the onsets
        pad = np.concatenate([seg, np.zeros(int(0.10 * sr), np.float32)])
        free = decode_free(sr, pad)
        f = " ".join(f"{w}" for _, _, w, _ in free
                     if w not in ("<s>", "</s>", "<sil>"))
        pick = decode_pick(sr, pad, words)
        p = " ".join(f"{w}({pr:.0f})" for _, _, w, pr in pick
                     if w not in ("<s>", "</s>", "<sil>"))
        print(f"{a:6.2f}-{b:6.2f}  free: {f}")
        print(f"              pick: {p}")


if __name__ == "__main__":
    main()

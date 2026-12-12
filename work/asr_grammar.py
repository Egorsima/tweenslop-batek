"""Hunt for a spoken word in the clip with a constrained grammar.

PocketSphinx is given a small vocabulary of the words that could be in the
clip, so it has to pick one of them, and the segments show where each one
was heard.

    python work/asr_grammar.py work/vid16.wav
"""
import os
import sys
import wave

from pocketsphinx import Config, Decoder

MODEL = "/tmp/rup/ru_pocketsphinx-cmu-master"
LM = "/tmp/rup/lm.arpa"
DICT = "/tmp/rup/base_dictionary.txt"

WORDS = [
    "батька", "батя", "батко", "папа", "отец",
    "ага", "угу", "угу_угу", "да", "нет", "не_нет", "ура", "ау", "эй", "о",
    "блять", "блядь", "бля", "ебать", "ебаный", "ебанутый",
    "нахуй", "сука", "пидор", "мудак", "чмо", "дурак", "идиот",
    "привет", "здарова", "здарово", "здасть", "хай", "прив",
    "ты", "ты_какой", "что", "как", "зачем", "почему", "кто", "где",
    "мне", "нам", "меня", "тебя", "сделал", "сделал_и", "был", "было",
    "слышишь", "слышите", "погоди", "подожди", "стой", "иди", "беги",
    "догоняй", "догоняю", "убегаешь", "спрячься", "прячься",
    "возвращайся", "вернись", "прощай", "пока", "всем", "привет_всем",
    "голос", "голос_урал", "три", "голову", "три_голову",
]


def read_wav(path):
    with wave.open(path, "rb") as w:
        data = w.readframes(w.getnframes())
    import numpy as np
    return np.frombuffer(data, dtype=np.int16).tobytes()


def known():
    ws = set()
    for line in open(DICT, encoding="utf-8"):
        ws.add(line.split()[0])
    return {w for w in ws if not w.endswith("(2)")}


def main():
    path = sys.argv[1]
    have = known()
    global WORDS
    WORDS = [w for w in WORDS if w in have]
    print("words in the grammar:", len(WORDS))
    grammar = "#JSGF V1.0;\ngrammar root;\npublic <w> = (" + \
        " | ".join(WORDS) + ");\n"
    gf = "/tmp/rup/words.gram"
    open(gf, "w").write(grammar)

    config = Config(hmm=os.path.join(MODEL, "acoustic_model"),
                    jsgf=gf, dict=DICT, samprate=16000, bestpath=True,
                    remove_noise=True, logfn=os.devnull)
    dec = Decoder(config)
    dec.start_utt()
    dec.process_raw(read_wav(path), False, True)
    dec.end_utt()
    hyp = dec.hyp()
    print("FILE:", path)
    print("HYP:", hyp.hypstr if hyp else "(nothing)")
    print("segments:")
    for s in dec.seg():
        print(f"   {s.start_frame/100:6.2f} - {s.end_frame/100:6.2f}  {s.word}")


if __name__ == "__main__":
    main()

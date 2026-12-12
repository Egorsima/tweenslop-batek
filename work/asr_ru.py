"""Transcribe the supplied clip and the supplied track in Russian.

The Russian PocketSphinx profile by synesthesiam is used, with the acoustic
model, the dictionary and the language model from that repository.

    python work/asr_ru.py work/vid16.wav
"""
import os
import sys
import wave

from pocketsphinx import Config, Decoder

MODEL = "/tmp/rup/ru_pocketsphinx-cmu-master"
LM = "/tmp/rup/lm.arpa"
DICT = "/tmp/rup/base_dictionary.txt"


def setup():
    if not os.path.exists(LM):
        parts = sorted(f for f in os.listdir(MODEL)
                       if f.startswith("base_language_model.txt.gz.part-"))
        with open(LM + ".gz", "wb") as out:
            for p in parts:
                with open(os.path.join(MODEL, p), "rb") as f:
                    out.write(f.read())
        import gzip
        with gzip.open(LM + ".gz", "rb") as f, open(LM, "wb") as o:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                o.write(b)
    if not os.path.exists(DICT):
        import gzip
        with gzip.open(os.path.join(MODEL, "base_dictionary.txt.gz"), "rb") as f:
            open(DICT, "wb").write(f.read())


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2
        n = w.getnframes()
        data = w.readframes(n)
    import numpy as np
    return np.frombuffer(data, dtype=np.int16).tobytes()


def transcribe(path, show=False):
    setup()
    config = Config(hmm=os.path.join(MODEL, "acoustic_model"),
                    lm=LM, dict=DICT, samprate=16000, bestpath=True,
                    logfn=os.devnull)
    decoder = Decoder(config)
    data = read_wav(path)
    decoder.start_utt()
    decoder.process_raw(data, False, True)
    decoder.end_utt()
    hyp = decoder.hyp()
    segs = [(str(s.word), s.start_frame, s.end_frame) for s in decoder.seg()]
    return hyp, segs


if __name__ == "__main__":
    path = sys.argv[1]
    hyp, segs = transcribe(path)
    print("FILE:", path)
    print("HYP:", hyp.hypstr if hyp else "(nothing)")
    if hyp:
        print("hyp attrs:", [a for a in dir(hyp) if not a.startswith("_")])
    if hyp:
        print("prob", round(hyp.prob, 2))
    for s in segs:
        print("   seg", s)

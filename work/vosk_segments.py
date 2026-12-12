"""Decode the clip stretch by stretch with the Vosk Russian model.

Every voiced stretch of the clip is decoded on its own, with the N-best
list printed, so the target words can be located and the alternatives are
visible.

    python work/vosk_segments.py work/vid16.wav
"""
import json
import sys
import wave

import numpy as np
from scipy import ndimage

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def vad(sr, x):
    win = int(sr * 0.02)
    e = np.sqrt(np.convolve(x ** 2, np.ones(win) / win, mode="same"))
    db = 20 * np.log10(e + 1e-8)
    thr = np.percentile(db, 12) + 7.0
    act = db > thr
    act = ndimage.binary_closing(act, structure=np.ones(int(sr * 0.08)))
    act = ndimage.binary_dilation(act, iterations=int(sr * 0.02))
    lab, n = ndimage.label(act)
    out = np.zeros_like(act)
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() / sr > 0.07:
            out |= m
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
    return segs


def decode(model, sr, seg, alts=6):
    pcm = (np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes()
    rec = KaldiRecognizer(model, sr)
    rec.SetWords(True)
    rec.SetMaxAlternatives(alts)
    rec.AcceptWaveform(pcm)
    r = json.loads(rec.FinalResult())
    return r


def main():
    SetLogLevel(-1)
    path = sys.argv[1] if len(sys.argv) > 1 else "work/vid16.wav"
    sr, x = read_wav(path)
    model = Model(MODEL_PATH)
    segs = vad(sr, x)
    print(f"{len(segs)} voiced stretches")
    for a, b in segs:
        seg = x[int(a * sr):int(b * sr)]
        # pad with a little silence so the decoder closes the phrase
        pad = np.concatenate([seg, np.zeros(int(sr * 0.12), np.float32)])
        r = decode(model, sr, pad)
        alts = r.get("alternatives", [])
        print(f"--- {a:.2f}-{b:.2f} ({b-a:.2f}s)")
        for i, al in enumerate(alts[:6]):
            print(f"    {i} {al.get('confidence',0):8.1f}  {al.get('text','')}")


if __name__ == "__main__":
    main()

"""Decode a short slice of the clip on its own.

A short slice with the music taken out is much easier for the recogniser
than the whole clip, and it is how a single word can be pinned down.
"""
import os
import sys
import wave

import numpy as np
from pocketsphinx import Config, Decoder

MODEL = "/tmp/rup/ru_pocketsphinx-cmu-master"
LM = "/tmp/rup/lm.arpa"
DICT = "/tmp/rup/base_dictionary.txt"


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        data = w.readframes(w.getnframes())
    return sr, np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768


def hpss(x, sr):
    """keep the harmonic part, the voice, and drop the drums"""
    from scipy import signal
    nfft = 1024
    f, t, Z = signal.stft(x, fs=sr, nperseg=nfft, noverlap=nfft - 256,
                           window=np.hanning(nfft).astype(np.float32),
                           boundary=None, padded=False)
    mag = np.abs(Z)
    harm = ndmedian_f(mag, axis=0)
    perc = ndmedian_t(mag, axis=1)
    mask = harm ** 2 / np.maximum(harm ** 2 + perc ** 2, 1e-12)
    mask = np.clip(mask * 3.0, 0, 1)
    _, y = signal.istft(Z * mask, fs=sr, nperseg=nfft, noverlap=nfft - 256,
                        window=np.hanning(nfft).astype(np.float32), boundary=True)
    return y[:len(x)]


def ndmedian_f(mag, axis):
    from scipy import ndimage
    return ndimage.median_filter(mag, size=(15, 1))


def ndmedian_t(mag, axis):
    from scipy import ndimage
    return ndimage.median_filter(mag, size=(1, 17))


def decode(x, sr, tag):
    config = Config(hmm=os.path.join(MODEL, "acoustic_model"),
                    lm=LM, dict=DICT, samprate=sr, bestpath=True,
                    remove_noise=True, logfn=os.devnull)
    dec = Decoder(config)
    data = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    dec.start_utt()
    dec.process_raw(data, False, True)
    dec.end_utt()
    hyp = dec.hyp()
    segs = [(s.start_frame / 100, s.end_frame / 100, s.word) for s in dec.seg()]
    print(f"  [{tag}] {hyp.hypstr if hyp else '(nothing)'}")
    for a, b, w in segs:
        if w not in ("<s>", "</s>", "<sil>"):
            print(f"        {a:6.2f}-{b:6.2f}  {w}")
    return hyp


if __name__ == "__main__":
    path = sys.argv[1]
    a = float(sys.argv[2])
    b = float(sys.argv[3])
    sr, x = read_wav(path)
    seg = x[int(a * sr):int(b * sr)]
    print(f"slice {a}-{b}s")
    decode(seg, sr, "plain")
    decode(hpss(seg, sr), sr, "harmonic only")

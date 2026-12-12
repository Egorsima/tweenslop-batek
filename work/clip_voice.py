"""Pull the dialogue out of the clip by taking its music bed away.

The clip carries its own music under the two characters.  The music
repeats, so it is modelled bar by bar and subtracted, and what is left is
the dialogue.  The residue is decoded and the two target words are looked
for in it.

    python work/clip_voice.py
"""
import json
import subprocess
import wave

import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"
SR = 44100
VID = "SnapTik.Net_7712496468069862676_hd.mp4"


def video_audio():
    ff = open(".ffpath").read().strip()
    p = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-i", VID,
                        "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(SR),
                        "-ac", "1", "-"], capture_output=True)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def stft(x, nfft=2048, hop=512):
    win = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(x, fs=SR, window=win, nperseg=nfft,
                           noverlap=nfft - hop, boundary=None, padded=False)
    return f, t, Z


def istft(Z, nfft=2048, hop=512):
    win = np.hanning(nfft).astype(np.float32)
    _, y = signal.istft(Z, fs=SR, nperseg=nfft, noverlap=nfft - hop,
                        window=win, boundary=True)
    return y


def beat_model(Z, period_frames, half=8):
    n = Z.shape[-1]
    M = []
    b = np.arange(n) / period_frames
    bi = np.floor(b).astype(int)
    frac = b - bi
    for k in range(-half, half + 1):
        idx = (bi + k + frac) * period_frames
        i0 = np.floor(idx).astype(int)
        w = (idx - i0).astype(np.float32)
        i0c = np.clip(i0, 0, n - 1)
        i1c = np.clip(i0 + 1, 0, n - 1)
        M.append(Z[:, i0c] * (1 - w)[None, :] + Z[:, i1c] * w[None, :])
    return np.median(np.abs(np.stack(M, axis=0)), axis=0)


def decode(model, x, sr=16000, alts=6, grammar=None):
    rec = KaldiRecognizer(model, sr)
    if grammar:
        rec.SetGrammar(json.dumps(grammar, ensure_ascii=False))
    rec.SetWords(True)
    rec.SetMaxAlternatives(alts)
    rec.AcceptWaveform((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return json.loads(rec.FinalResult())


def main():
    SetLogLevel(-1)
    x = video_audio()
    print(f"clip {len(x)/SR:.3f}s")
    f, t, Z = stft(x)
    mag = np.abs(Z)

    # find the tempo of the bed by autocorrelation of the onset envelope
    diff = np.maximum(0, np.diff(mag, axis=1)).sum(axis=0)
    fps = SR / 512
    e = diff - diff.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    ac /= ac[0] + 1e-9
    lo, hi = int(fps * 60 / 220), int(fps * 60 / 60)
    lags = np.arange(lo, hi)
    best = lags[np.argsort(ac[lo:hi])[::-1]]
    used = []
    for l in best:
        bpm = 60.0 * fps / l
        if all(abs(bpm - u) > 4 for u in used):
            used.append(bpm)
            print(f"   tempo candidate {bpm:7.2f} bpm  (lag {l/fps:.4f}s)")
        if len(used) >= 5:
            break

    model = Model(MODEL_PATH)
    for bpm in used[:3]:
        period = (60.0 / bpm) * SR / 512
        M = beat_model(Z, period)
        R = np.maximum(mag - M, 0.0)
        lo_f = np.searchsorted(f, 180)
        hi_f = np.searchsorted(f, 4200)
        Y = np.zeros_like(Z)
        Y[lo_f:hi_f] = R[lo_f:hi_f] * np.exp(1j * np.angle(Z[lo_f:hi_f]))
        y = istft(Y)[:len(x)]
        b, a = signal.butter(3, 150.0 / (SR / 2), btype="lowpass")
        y = signal.lfilter(b, a, y)
        y = y / (np.abs(y).max() + 1e-9) * 0.85
        tag = f"{bpm:.1f}bpm"
        wavfile.write(f"work/clip_voice_{tag.replace('.', '_')}.wav", SR,
                      (np.clip(y, -1, 1) * 32767).astype(np.int16))
        y16 = signal.resample(y, int(len(y) * 16000 / SR)).astype(np.float32)
        r = decode(model, y16)
        print(f"=== {tag}")
        for al in r.get("alternatives", [])[:4]:
            print(f"    {al.get('confidence',0):8.1f} {al.get('text','')!r}")


if __name__ == "__main__":
    main()

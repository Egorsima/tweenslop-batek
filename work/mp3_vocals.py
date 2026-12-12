"""Find out what the supplied track contains.

Several enhanced versions of the track are decoded with the Russian
recogniser, and a formant track is drawn over the spectrogram so the
sung or spoken parts can be told apart from the instrumental ones.

    python work/mp3_vocals.py
"""
import json
import wave

import numpy as np
from scipy import signal, ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"
SR = 16000


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def spectral_subtract(x, over=8.0, floor=0.01, nfft=1024):
    w = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(x, fs=SR, nperseg=nfft, noverlap=nfft // 2,
                           window=w, boundary=None, padded=False)
    mag = np.abs(Z)
    noise = np.percentile(mag, 8, axis=1, keepdims=True)
    clean = np.maximum(mag - over * noise, floor * mag)
    Y = clean * np.exp(1j * np.angle(Z))
    _, y = signal.istft(Y, fs=SR, nperseg=nfft, noverlap=nfft // 2,
                        window=w, boundary=True)
    return y[:len(x)].astype(np.float32)


def band(x, lo, hi):
    sos = signal.butter(4, [lo / (SR / 2), hi / (SR / 2)], btype="band", output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def hpss_harm(x, nfft=1024):
    w = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(x, fs=SR, nperseg=nfft, noverlap=nfft // 2,
                           window=w, boundary=None, padded=False)
    mag = np.abs(Z)
    harm = ndimage.median_filter(mag, size=(31, 1))
    perc = ndimage.median_filter(mag, size=(1, 31))
    mask = harm ** 2 / np.maximum(harm ** 2 + perc ** 2, 1e-12)
    _, y = signal.istft(Z * mask, fs=SR, nperseg=nfft, noverlap=nfft // 2,
                        window=w, boundary=True)
    return y[:len(x)].astype(np.float32)


def vosk(model, x, alts=4):
    rec = KaldiRecognizer(model, SR)
    rec.SetWords(True)
    rec.SetMaxAlternatives(alts)
    rec.AcceptWaveform((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return json.loads(rec.FinalResult())


def main():
    SetLogLevel(-1)
    sr, x = read_wav("work/mp316.wav")
    m = Model(MODEL_PATH)
    variants = {
        "raw": x,
        "sub8": spectral_subtract(x, 8.0),
        "band_sub": band(spectral_subtract(x, 8.0), 180, 3600),
        "harm": hpss_harm(x),
        "harm_band": band(hpss_harm(x), 180, 3600),
    }
    for name, v in variants.items():
        r = vosk(m, v)
        alts = r.get("alternatives", [])
        print(f"=== {name}")
        for al in alts[:3]:
            print(f"    {al.get('confidence',0):8.1f} {al.get('text','')!r}")

    # spectrogram with the low band energy over the top
    f, t, S = signal.stft(x, fs=SR, nperseg=2048, noverlap=1792)
    D = 20 * np.log10(np.abs(S) + 1e-8)
    fig, ax = plt.subplots(2, 1, figsize=(18, 9), sharex=True)
    ax[0].imshow(D, aspect="auto", origin="lower", extent=[t[0], t[-1], 0, 4000],
                 cmap="magma", vmin=-85, vmax=-30)
    ax[0].set_title("track 0-4000 Hz")
    mid = (f > 300) & (f < 2500)
    e = D[mid].mean(axis=0)
    ax[1].plot(t, e, lw=0.8, color="cyan")
    ax[1].set_title("mean level 300-2500 Hz")
    plt.tight_layout()
    plt.savefig("work/mp3_vocals.png", dpi=95)
    print("wrote work/mp3_vocals.png")


if __name__ == "__main__":
    main()

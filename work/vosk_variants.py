"""Try several versions of the clip audio and report what Vosk hears.

The clip mixes speech with music, so the mid and side channels and a few
enhanced versions are decoded side by side to find the cleanest one.

    python work/vosk_variants.py
"""
import json
import subprocess
import wave

import numpy as np
from scipy import signal, ndimage

from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL_PATH = "/tmp/voskru/vosk-model-small-ru"
SR = 16000


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        d = w.readframes(w.getnframes())
    return sr, np.frombuffer(d, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav(path, x, sr=SR):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def stereo_of(path):
    ff = open(".ffpath").read().strip()
    p = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-i", path,
                        "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(SR),
                        "-ac", "2", "-"], capture_output=True)
    d = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return d.reshape(-1, 2)


def resample(x, sr_in, sr_out=SR):
    if sr_in == sr_out:
        return x
    return signal.resample(x, int(len(x) * sr_out / sr_in)).astype(np.float32)


def spectral_subtract(x, sr=SR, nfft=1024, over=6.0, floor=0.02):
    """subtract a stationary noise estimate measured from the quietest frames"""
    w = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(x, fs=sr, nperseg=nfft, noverlap=nfft // 2,
                           window=w, boundary=None, padded=False)
    mag = np.abs(Z)
    # noise estimate: percentile over time per bin
    noise = np.percentile(mag, 12, axis=1, keepdims=True)
    clean = np.maximum(mag - over * noise, floor * mag)
    phase = np.angle(Z)
    Y = clean * np.exp(1j * phase)
    _, y = signal.istft(Y, fs=sr, nperseg=nfft, noverlap=nfft // 2,
                        window=w, boundary=True)
    return y[:len(x)].astype(np.float32)


def band(x, lo, hi, sr=SR):
    sos = signal.butter(4, [lo / (sr / 2), hi / (sr / 2)], btype="band", output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def hpss(x, sr=SR, nfft=1024):
    w = np.hanning(nfft).astype(np.float32)
    f, t, Z = signal.stft(x, fs=sr, nperseg=nfft, noverlap=nfft // 2,
                           window=w, boundary=None, padded=False)
    mag = np.abs(Z)
    harm = ndimage.median_filter(mag, size=(25, 1))
    perc = ndimage.median_filter(mag, size=(1, 31))
    mask = harm ** 2 / np.maximum(harm ** 2 + perc ** 2, 1e-12)
    _, y = signal.istft(Z * mask, fs=sr, nperseg=nfft, noverlap=nfft // 2,
                        window=w, boundary=True)
    return y[:len(x)].astype(np.float32)


def vosk(model, x, sr=SR):
    rec = KaldiRecognizer(model, sr)
    rec.SetWords(True)
    rec.AcceptWaveform((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    r = json.loads(rec.FinalResult())
    return r


def main():
    SetLogLevel(-1)
    model = Model(MODEL_PATH)
    st = stereo_of("SnapTik.Net_7712496468069862676_hd.mp4")
    L, R = st[:, 0], st[:, 1]
    mid = (L + R) / 2
    side = (L - R) / 2
    mono = read_wav("work/vid16.wav")[1]

    variants = {
        "mono16k": mono,
        "mid": mid,
        "side": side,
        "mid_sub": spectral_subtract(mid),
        "side_sub": spectral_subtract(side),
        "mono_sub": spectral_subtract(mono),
        "mono_band": band(mono, 200, 3400),
        "mono_hpss": hpss(mono),
        "mid_hpss_sub": spectral_subtract(hpss(mid)),
    }
    for name, x in variants.items():
        r = vosk(model, x)
        txt = r.get("text", "")
        print(f"=== {name}")
        print(f"    TEXT: {txt}")
        for w in r.get("result", []):
            print(f"      {w['start']:6.2f}-{w['end']:6.2f}  {w['word']:16s} {w['conf']:.2f}")


if __name__ == "__main__":
    main()

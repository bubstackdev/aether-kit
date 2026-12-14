"""Records the audio preprocessing known answers (MANIFEST.md §2.5, `preprocess.audio`) from SciPy, librosa and
Transformers' feature extractors, for the hermetic Swift suite (Tests/AetherRuntimeTests/AudioPreprocessTests.swift).
No model is loaded.

    Forge/.venv/bin/python -I Forge/audio/fixtures_preprocess.py Tests/AetherRuntimeTests/Fixtures/audio

Writes, into the directory (replacing what is there):
- `preprocess.json`:
  - `resamples`: seeded speech-like signals at common rates and `scipy.signal.resample_poly(x, up, down)` of each
    (default Kaiser window, the rates reduced by their GCD), computed in float64 and stored as float32;
    `AudioResampler` must match to float32 rounding.
  - `filterbanks`: librosa's `filters.mel` (slaney and htk scales, slaney and no area normalization) and Transformers'
    `mel_filter_bank` (Whisper's), with the `preprocess.audio` block that asks for each.
  - `features`: whole `preprocess.audio` blocks with Transformers' `ParakeetFeatureExtractor` (NeMo's recipe:
    pre-emphasis, symmetric Hann 400 in a 512-point FFT, constant padding, ln(x + 2^-24), per-feature normalization
    over `samples // hop` valid frames) and `WhisperFeatureExtractor` (periodic Hann, reflect padding, log10 clamped
    to 1e-10, the last frame dropped, `max − 8`, `(x + 4) / 4`; `padding="longest"`, so no 30 s pad) outputs, frame-major.
  - `pipelines`: stereo input at 44.1 kHz through the whole path an `AudioInput` takes: the channels' float32 mean,
    `resample_poly` to 16 kHz, then Parakeet's features.
- `stereo-22050.wav`: 16-bit stereo PCM and, in `preprocess.json`'s `wav`, its samples as float (`int16 / 32768`, as
  Core Audio converts them).

Byte arrays are base64 (float32 little-endian).
"""
import base64
import json
import math
import shutil
import sys
import wave
from pathlib import Path

sys.dont_write_bytecode = True
import librosa
import numpy as np
import scipy
from scipy.signal import resample_poly
import transformers
from transformers import ParakeetFeatureExtractor, WhisperFeatureExtractor
from transformers.audio_utils import mel_filter_bank

rng = np.random.default_rng(20261214)


def b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode()


def speech_like(rate: int, seconds: float) -> np.ndarray:
    """Voiced harmonics on a gliding pitch, a noise burst and a short silence: every bin has energy somewhere, and the
    silence exercises the log guard."""
    n = int(round(rate * seconds))
    t = np.arange(n) / rate
    f0 = 110 + 60 * np.sin(2 * np.pi * 1.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / rate
    voiced = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 30) if k * 170 < rate / 2)
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * t)
    x = 0.25 * envelope * voiced
    burst = slice(int(0.55 * n), int(0.7 * n))
    x[burst] += 0.08 * rng.standard_normal(burst.stop - burst.start)
    x[int(0.8 * n):int(0.85 * n)] = 0
    x += 1e-4 * rng.standard_normal(n)
    return x.astype(np.float32)


def resample(x: np.ndarray, source: int, target: int) -> np.ndarray:
    g = math.gcd(source, target)
    return resample_poly(x.astype(np.float64), target // g, source // g).astype(np.float32)


PARAKEET = {
    "sampleRate": 16000, "nFFT": 512, "windowLength": 400, "hop": 160, "periodic": False, "padMode": "constant",
    "preemphasis": 0.97, "nMels": 128, "log": "ln", "logGuard": "add", "logEpsilon": 2.0 ** -24,
    "normalize": "perFeature", "validFrames": "samplesOverHop",
}
WHISPER = {
    "sampleRate": 16000, "nFFT": 400, "hop": 160, "periodic": True, "padMode": "reflect", "nMels": 80, "log": "log10",
    "logGuard": "clamp", "logEpsilon": 1e-10, "dropLastFrame": True, "dynamicRange": 8.0, "offset": 4.0, "scale": 0.25,
}


def parakeet(x: np.ndarray, mels: int) -> tuple[np.ndarray, int]:
    extractor = ParakeetFeatureExtractor(feature_size=mels)
    out = extractor(x, sampling_rate=16000, return_tensors="np", return_attention_mask=True)
    return out["input_features"][0].astype(np.float32), int(out["attention_mask"][0].sum())


def whisper(x: np.ndarray, mels: int) -> np.ndarray:
    extractor = WhisperFeatureExtractor(feature_size=mels)
    out = extractor(x, sampling_rate=16000, padding="longest", return_tensors="np")
    return out["input_features"][0].T.astype(np.float32)  # [mels, frames] -> frame-major


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    resamples = []
    for source, target, seconds in [(8000, 16000, 0.12), (11025, 16000, 0.1), (22050, 16000, 0.1), (24000, 16000, 0.1),
                                    (44100, 16000, 0.1), (48000, 16000, 0.1), (16000, 24000, 0.1), (44101, 16000, 0.02)]:
        x = speech_like(source, seconds)
        resamples.append({"sourceRate": source, "targetRate": target, "input": b64(x),
                          "expected": b64(resample(x, source, target))})

    filterbanks = []
    for config, bank in [
        ({**PARAKEET}, librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0.0, fmax=8000.0, norm="slaney")),
        ({**PARAKEET, "nMels": 80}, librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmin=0.0, fmax=8000.0, norm="slaney")),
        ({**PARAKEET, "nMels": 64, "fMin": 20.0, "fMax": 7600.0, "melScale": "htk", "melNorm": "none"},
         librosa.filters.mel(sr=16000, n_fft=512, n_mels=64, fmin=20.0, fmax=7600.0, htk=True, norm=None)),
        ({**WHISPER}, mel_filter_bank(201, 80, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney").T),
        ({**WHISPER, "nMels": 128}, mel_filter_bank(201, 128, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney").T),
    ]:
        filterbanks.append({"preprocess": config, "shape": list(bank.shape), "expected": b64(bank)})

    features = []
    for seconds in [0.37, 1.0, 2.5]:
        x = speech_like(16000, seconds)
        for mels in [128, 80]:
            values, valid = parakeet(x, mels)
            features.append({"name": f"parakeet-{mels}-{seconds}s", "preprocess": {**PARAKEET, "nMels": mels},
                             "input": b64(x), "frames": values.shape[0], "validFrames": valid, "expected": b64(values)})
    for seconds in [1.0, 2.5]:
        x = speech_like(16000, seconds)
        for mels in [80, 128]:
            values = whisper(x, mels)
            features.append({"name": f"whisper-{mels}-{seconds}s", "preprocess": {**WHISPER, "nMels": mels},
                             "input": b64(x), "frames": values.shape[0], "validFrames": values.shape[0],
                             "expected": b64(values)})

    pipelines = []
    left, right = speech_like(44100, 0.6), speech_like(44100, 0.6)[::-1].copy()
    mono = ((left + right) / np.float32(2)).astype(np.float32)
    values, valid = parakeet(resample(mono, 44100, 16000), 128)
    pipelines.append({"name": "stereo-44100-parakeet", "sampleRate": 44100, "channels": [b64(left), b64(right)],
                      "preprocess": PARAKEET, "frames": values.shape[0], "validFrames": valid, "expected": b64(values)})

    pcm = (rng.standard_normal((1103, 2)) * 6000).clip(-32768, 32767).astype("<i2")
    pcm[0] = [-32768, 32767]
    with wave.open(str(out / "stereo-22050.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(pcm.tobytes())
    samples = pcm.astype(np.float32) / np.float32(32768)
    wav = {"file": "stereo-22050.wav", "sampleRate": 22050, "channels": [b64(samples[:, 0]), b64(samples[:, 1])]}

    versions = {"numpy": np.__version__, "scipy": scipy.__version__, "librosa": librosa.__version__,
                "transformers": transformers.__version__}
    fixture = {"versions": versions, "resamples": resamples, "filterbanks": filterbanks, "features": features,
               "pipelines": pipelines, "wav": wav}
    (out / "preprocess.json").write_text(json.dumps(fixture, indent=1) + "\n")
    print(f"wrote {out}: {len(resamples)} resamples, {len(filterbanks)} filterbanks, {len(features)} feature cases")


if __name__ == "__main__":
    main()

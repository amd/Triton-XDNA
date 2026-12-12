"""Host-side preprocessing (CPU, numpy/PIL): image patches and audio log-mel.

Mirrors the checkpoint's processors (Qwen2VLImageProcessor, WhisperFeatureExtractor
with 128 mel bins); tests/test_encoders.py compares against them.
"""

import math
import os

import numpy as np
import torch
from PIL import Image

# what setup/install.sh downloads: sample images and audio, and a text corpus
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")

PATCH, MERGE, TEMPORAL = 16, 2, 2
MIN_PIXELS, MAX_PIXELS = 3136, 12845056
SR, N_FFT, HOP, N_MELS = 16000, 400, 160, 128


def smart_resize(
    h, w, factor=PATCH * MERGE, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
):
    hb = round(h / factor) * factor
    wb = round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def image_patches(img, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS):
    """PIL image -> (patches [t*h*w, 3*2*16*16] fp32, (t, h, w) patch grid)."""
    img = img.convert("RGB")
    rh, rw = smart_resize(
        img.height, img.width, min_pixels=min_pixels, max_pixels=max_pixels
    )
    x = np.asarray(img.resize((rw, rh), Image.BICUBIC), dtype=np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = x.transpose(2, 0, 1)[None].repeat(TEMPORAL, 0)  # [T, C, H, W]
    gt, gh, gw = 1, rh // PATCH, rw // PATCH
    x = x.reshape(gt, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return torch.from_numpy(np.ascontiguousarray(x.reshape(gt * gh * gw, -1))), (
        gt,
        gh,
        gw,
    )


def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    mel = 3.0 * f / 200.0
    log_region = f >= 1000.0
    mel = np.where(
        log_region,
        15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) * (27.0 / np.log(6.4)),
        mel,
    )
    return mel


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f = 200.0 * m / 3.0
    return np.where(m >= 15.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (m - 15.0)), f)


def mel_filters(n_freq=N_FFT // 2 + 1, n_mels=N_MELS, fmin=0.0, fmax=8000.0, sr=SR):
    """Slaney-scale, slaney-normalized triangular filters [n_freq, n_mels]."""
    fft_freqs = np.linspace(0, sr // 2, n_freq)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    filt_freqs = _mel_to_hz(mel_pts)
    diff = np.diff(filt_freqs)
    slopes = filt_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0, np.minimum(down, up))
    enorm = 2.0 / (filt_freqs[2 : n_mels + 2] - filt_freqs[:n_mels])
    return fb * enorm[None, :]


_FILTERS = None


def log_mel(audio):
    """16 kHz mono float waveform -> log-mel [128, n_samples // 160] fp32."""
    global _FILTERS
    if _FILTERS is None:
        _FILTERS = mel_filters()
    a = np.asarray(audio, dtype=np.float64)
    pad = N_FFT // 2
    a = np.pad(a, (pad, pad), mode="reflect")
    n = 1 + (len(a) - N_FFT) // HOP
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic hann
    frames = np.lib.stride_tricks.as_strided(
        a, (n, N_FFT), (a.strides[0] * HOP, a.strides[0])
    )
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2  # [n, 201]
    mel = spec @ _FILTERS  # [n, 128]
    logm = np.log10(np.maximum(mel, 1e-10)).T[:, :-1]
    logm = np.maximum(logm, logm.max() - 8.0)
    return torch.from_numpy(((logm + 4.0) / 4.0).astype(np.float32))


def audio_tokens(n_frames, n_window=50):
    """Number of audio tokens the encoder emits for n_frames mel frames."""
    chunk = n_window * 2
    rem = n_frames % chunk
    f = (rem - 1) // 2 + 1
    return ((f - 1) // 2 + 1 - 1) // 2 + 1 + (n_frames // chunk) * 13

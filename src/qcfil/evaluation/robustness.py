"""Documented audio perturbations for Experiment E5 (Robustness, Section 9.1)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt


def add_white_noise_snr(signal: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    """Add Gaussian white noise at a specified Signal-to-Noise Ratio (dB)."""
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(signal ** 2))
    if sig_power <= 1e-12:
        return signal.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape).astype(np.float32)
    return (signal + noise).astype(np.float32)


def apply_gain_db(signal: np.ndarray, gain_db: float) -> np.ndarray:
    """Scale signal amplitude by gain_db and clip softly to [-1, 1]."""
    factor = 10.0 ** (gain_db / 20.0)
    return np.clip(signal * factor, -1.0, 1.0).astype(np.float32)


def resample_degrade(signal: np.ndarray, orig_sr: int = 16000, intermediate_sr: int = 8000) -> np.ndarray:
    """Downsample to intermediate_sr and upsample back to orig_sr to simulate bandwidth loss."""
    if intermediate_sr >= orig_sr:
        return signal.copy()
    gcd1 = int(np.gcd(orig_sr, intermediate_sr))
    down = resample_poly(signal, up=intermediate_sr // gcd1, down=orig_sr // gcd1)
    up = resample_poly(down, up=orig_sr // gcd1, down=intermediate_sr // gcd1)
    if len(up) >= len(signal):
        return up[: len(signal)].astype(np.float32)
    padded = np.zeros_like(signal, dtype=np.float32)
    padded[: len(up)] = up
    return padded


def bandlimit_codec_proxy(
    signal: np.ndarray,
    sr: int = 16000,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
) -> np.ndarray:
    """Telephony bandpass filter proxy (300–3400 Hz) for codec/channel degradation tests."""
    sos = butter(4, [low_hz, min(high_hz, sr / 2.0 - 50.0)], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, signal).astype(np.float32)

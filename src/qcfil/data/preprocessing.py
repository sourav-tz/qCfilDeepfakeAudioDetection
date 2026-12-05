"""Reproducible audio loading, resampling, and segmentation (Section 5.2).

Policy notes:
- Never overwrite or discard original files.
- Do NOT apply aggressive denoising or silence removal that may erase forensic cues.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


@dataclass
class AudioMetadata:
    file_id: str
    file_path: str
    orig_sr: int
    orig_duration: float
    orig_channels: int


def read_audio_raw(file_path: str | Path, file_id: str | None = None) -> tuple[np.ndarray, AudioMetadata]:
    """Read audio using soundfile without modifying the original file on disk."""
    path = Path(file_path)
    waveform, sr = sf.read(str(path), dtype="float32", always_2d=True)
    n_samples, n_channels = waveform.shape
    meta = AudioMetadata(
        file_id=file_id or path.stem,
        file_path=str(path),
        orig_sr=int(sr),
        orig_duration=float(n_samples / sr) if sr > 0 else 0.0,
        orig_channels=int(n_channels),
    )
    return waveform, meta


def load_and_standardize_audio(
    file_path: str | Path,
    target_sr: int = 16000,
    mono: bool = True,
    peak_target: float = 0.95,
    file_id: str | None = None,
) -> tuple[np.ndarray, AudioMetadata]:
    """Load audio, optionally convert to mono, resample to 16 kHz, and peak-normalize."""
    waveform, meta = read_audio_raw(file_path, file_id=file_id)

    if mono and waveform.shape[1] > 1:
        signal = np.mean(waveform, axis=1)
    else:
        signal = waveform[:, 0]

    if meta.orig_sr != target_sr and len(signal) > 0:
        gcd = int(np.gcd(meta.orig_sr, target_sr))
        up = target_sr // gcd
        down = meta.orig_sr // gcd
        signal = resample_poly(signal, up=up, down=down).astype(np.float32)

    # Consistent amplitude policy (peak scaling only; preserves relative dynamics and silence)
    max_abs = float(np.max(np.abs(signal))) if len(signal) > 0 else 0.0
    if max_abs > 1e-8 and peak_target is not None:
        signal = (signal / max_abs) * float(peak_target)

    return signal.astype(np.float32), meta


def segment_audio(
    signal: np.ndarray,
    sample_rate: int = 16000,
    segment_duration_sec: float = 3.0,
    short_policy: str = "repeat_pad",
    long_policy: str = "fixed_chunks",
) -> list[np.ndarray]:
    """Split or pad a 1D waveform into fixed-duration segments."""
    target_len = int(round(sample_rate * segment_duration_sec))
    if target_len <= 0:
        raise ValueError("segment_duration_sec * sample_rate must be positive.")

    n = len(signal)
    if n == 0:
        return [np.zeros(target_len, dtype=np.float32)]

    if n < target_len:
        if short_policy == "zero_pad":
            padded = np.zeros(target_len, dtype=np.float32)
            padded[:n] = signal
            return [padded]
        if short_policy == "repeat_pad":
            reps = int(np.ceil(target_len / n))
            return [np.tile(signal, reps)[:target_len].astype(np.float32)]
        raise ValueError(f"Unknown short_policy: {short_policy}")

    if n == target_len:
        return [signal.astype(np.float32)]

    if long_policy == "center_chunk":
        start = (n - target_len) // 2
        return [signal[start : start + target_len].astype(np.float32)]

    if long_policy == "fixed_chunks":
        chunks = []
        for start in range(0, n, target_len):
            chunk = signal[start : start + target_len]
            if len(chunk) < target_len:
                if short_policy == "zero_pad":
                    buf = np.zeros(target_len, dtype=np.float32)
                    buf[: len(chunk)] = chunk
                    chunk = buf
                else:
                    reps = int(np.ceil(target_len / len(chunk)))
                    chunk = np.tile(chunk, reps)[:target_len]
            chunks.append(chunk.astype(np.float32))
        return chunks

    raise ValueError(f"Unknown long_policy: {long_policy}")

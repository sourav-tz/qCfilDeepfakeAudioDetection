"""Multi-view feature extraction: Spectral, Phase-related, Temporal/prosodic (Section 5.3)."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.fft import dct


@dataclass
class MultiViewResult:
    vector: np.ndarray
    names: list[str]
    groups: list[str]  # "spectral" | "phase" | "temporal"

    def group_indices(self, group_name: str) -> list[int]:
        return [i for i, g in enumerate(self.groups) if g == group_name]


def _summarize_frames(arr: np.ndarray, prefix: str, group: str) -> tuple[list[float], list[str], list[str]]:
    """Aggregate 1D or 2D (D x T) frame features into mean, std, 10th/90th percentiles."""
    mat = np.atleast_2d(arr)
    vals: list[float] = []
    names: list[str] = []
    groups: list[str] = []
    for idx in range(mat.shape[0]):
        row = mat[idx]
        finite = row[np.isfinite(row)]
        if len(finite) == 0:
            stats = (0.0, 0.0, 0.0, 0.0)
        else:
            stats = (
                float(np.mean(finite)),
                float(np.std(finite)),
                float(np.percentile(finite, 10)),
                float(np.percentile(finite, 90)),
            )
        suffix = f"_{idx}" if mat.shape[0] > 1 else ""
        for stat_name, val in zip(("mean", "std", "p10", "p90"), stats):
            vals.append(val)
            names.append(f"{prefix}{suffix}_{stat_name}")
            groups.append(group)
    return vals, names, groups


def _compute_lfcc(
    signal: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_lfcc: int,
    n_filters: int = 20,
) -> np.ndarray:
    """Compute Linear Frequency Cepstral Coefficients (LFCC) using linearly spaced filters."""
    stft = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    power = np.abs(stft) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Linear triangular filterbank across [0, sr/2]
    edges = np.linspace(0.0, sr / 2.0, n_filters + 2)
    fb = np.zeros((n_filters, len(freqs)), dtype=np.float32)
    for m in range(1, n_filters + 1):
        left, center, right = edges[m - 1], edges[m], edges[m + 1]
        up = (freqs - left) / max(center - left, 1e-8)
        down = (right - freqs) / max(right - center, 1e-8)
        fb[m - 1] = np.maximum(0.0, np.minimum(up, down))

    filter_energies = np.maximum(fb @ power, 1e-10)
    log_energies = np.log(filter_energies)
    lfcc = dct(log_energies, type=2, axis=0, norm="ortho")[:n_lfcc]
    return lfcc


class MultiViewExtractor:
    """Extract compact, reproducible Spectral, Phase-related, and Temporal descriptors."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 40,
        n_lfcc: int = 20,
        views: tuple[str, ...] = ("spectral", "phase", "temporal"),
    ) -> None:
        self.sr = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.n_lfcc = n_lfcc
        self.views = tuple(views)

    def extract_spectral(self, signal: np.ndarray) -> tuple[list[float], list[str], list[str]]:
        vals: list[float] = []
        names: list[str] = []
        groups: list[str] = []

        mel = librosa.feature.melspectrogram(
            y=signal,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.n_mels,
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)
        # Compact band summaries across low/mid/high mel bands + full LFCC
        band_means = np.array([
            np.mean(log_mel[:13], axis=0),
            np.mean(log_mel[13:26], axis=0),
            np.mean(log_mel[26:], axis=0),
        ])
        lfcc = _compute_lfcc(
            signal, self.sr, self.n_fft, self.hop_length, self.win_length, n_lfcc=min(self.n_lfcc, 12)
        )
        centroid = librosa.feature.spectral_centroid(
            y=signal, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length
        )
        rolloff = librosa.feature.spectral_rolloff(
            y=signal, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length
        )
        bandwidth = librosa.feature.spectral_bandwidth(
            y=signal, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length
        )

        for feat, prefix in (
            (band_means, "logmel_band"),
            (lfcc, "lfcc"),
            (centroid, "spec_centroid"),
            (rolloff, "spec_rolloff"),
            (bandwidth, "spec_bandwidth"),
        ):
            v, n, g = _summarize_frames(feat, prefix, "spectral")
            vals.extend(v)
            names.extend(n)
            groups.extend(g)
        return vals, names, groups

    def extract_phase(self, signal: np.ndarray) -> tuple[list[float], list[str], list[str]]:
        """Extract unwrapped phase-derivative (instantaneous frequency & group delay) statistics."""
        vals: list[float] = []
        names: list[str] = []
        groups: list[str] = []

        stft = librosa.stft(signal, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length)
        mag = np.abs(stft)
        phase = np.angle(stft)

        # Instantaneous frequency proxy: wrapped phase difference along time frames
        dphase_dt = np.angle(np.exp(1j * np.diff(phase, axis=1, prepend=phase[:, :1])))
        # Group delay proxy: negative phase difference along frequency bins
        dphase_df = -np.angle(np.exp(1j * np.diff(phase, axis=0, prepend=phase[:1, :])))

        # Weight by magnitude to suppress noisy near-zero bins
        weights = mag / (np.sum(mag, axis=0, keepdims=True) + 1e-8)
        inst_freq_mean = np.sum(weights * dphase_dt, axis=0, keepdims=True)
        group_delay_mean = np.sum(weights * dphase_df, axis=0, keepdims=True)
        group_delay_std = np.std(dphase_df, axis=0, keepdims=True)

        for feat, prefix in (
            (inst_freq_mean, "phase_inst_freq"),
            (group_delay_mean, "phase_group_delay"),
            (group_delay_std, "phase_gd_spread"),
        ):
            v, n, g = _summarize_frames(feat, prefix, "phase")
            vals.extend(v)
            names.extend(n)
            groups.extend(g)
        return vals, names, groups

    def extract_temporal(self, signal: np.ndarray) -> tuple[list[float], list[str], list[str]]:
        """Extract F0/pitch, voiced ratio, RMS energy dynamics, and ZCR."""
        vals: list[float] = []
        names: list[str] = []
        groups: list[str] = []

        rms = librosa.feature.rms(y=signal, frame_length=self.win_length, hop_length=self.hop_length)
        rms_delta = np.diff(rms, axis=1, prepend=rms[:, :1])
        zcr = librosa.feature.zero_crossing_rate(y=signal, frame_length=self.win_length, hop_length=self.hop_length)

        f0, voiced_flag, _ = librosa.pyin(
            signal,
            fmin=50.0,
            fmax=500.0,
            sr=self.sr,
            frame_length=max(self.win_length, 1024),
            hop_length=self.hop_length,
        )
        voiced_ratio = float(np.mean(voiced_flag)) if len(voiced_flag) > 0 else 0.0
        voiced_f0 = f0[voiced_flag & np.isfinite(f0)] if len(f0) > 0 else np.array([], dtype=np.float32)

        for feat, prefix in (
            (rms, "temp_rms"),
            (rms_delta, "temp_rms_delta"),
            (zcr, "temp_zcr"),
        ):
            v, n, g = _summarize_frames(feat, prefix, "temporal")
            vals.extend(v)
            names.extend(n)
            groups.extend(g)

        f0_stats = (
            (float(np.mean(voiced_f0)), float(np.std(voiced_f0)), float(np.median(voiced_f0)))
            if len(voiced_f0) > 0
            else (0.0, 0.0, 0.0)
        )
        vals.extend([voiced_ratio, *f0_stats, float(len(signal) / self.sr)])
        names.extend(["temp_voiced_ratio", "temp_f0_mean", "temp_f0_std", "temp_f0_median", "temp_duration_sec"])
        groups.extend(["temporal"] * 5)
        return vals, names, groups

    def extract(self, signal: np.ndarray) -> MultiViewResult:
        """Extract selected views and preserve feature-group provenance."""
        vals: list[float] = []
        names: list[str] = []
        groups: list[str] = []

        extractors = {
            "spectral": self.extract_spectral,
            "phase": self.extract_phase,
            "temporal": self.extract_temporal,
        }
        for view in self.views:
            if view not in extractors:
                raise ValueError(f"Unsupported feature view: {view}")
            v, n, g = extractors[view](signal)
            vals.extend(v)
            names.extend(n)
            groups.extend(g)

        return MultiViewResult(
            vector=np.asarray(vals, dtype=np.float32),
            names=names,
            groups=groups,
        )

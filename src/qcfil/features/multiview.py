"""Multi-view feature extraction: Spectral, Temporal, Prosodic, and Semantic views (Step 1 & Section 5.3)."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.fft import dct


@dataclass
class MultiViewResult:
    vector: np.ndarray
    names: list[str]
    groups: list[str]  # "spectral" | "temporal" | "prosodic" | "semantic" (or "phase")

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

    edges = np.linspace(0.0, sr / 2.0, n_filters + 2)
    fb = np.zeros((n_filters, len(freqs)), dtype=np.float32)
    for m in range(1, n_filters + 1):
        left, center, right = edges[m - 1], edges[m], edges[m + 1]
        up = (freqs - left) / max(center - left, 1e-8)
        down = (right - freqs) / max(right - center, 1e-8)
        fb[m - 1] = np.maximum(0.0, np.minimum(up, down))

    filter_energies = np.maximum(fb @ power, 1e-10)
    log_energies = np.log(filter_energies)
    return dct(log_energies, type=2, axis=0, norm="ortho")[:n_lfcc]


class MultiViewExtractor:
    """Extract compact, reproducible multi-view acoustic descriptors.

    Supports both the 4-view workflow (spectral, temporal, prosodic, semantic)
    and legacy 3-view ablations (spectral, phase, temporal).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 40,
        n_lfcc: int = 20,
        views: tuple[str, ...] = ("spectral", "temporal", "prosodic", "semantic"),
        include_phase_in_spectral: bool = True,
    ) -> None:
        self.sr = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.n_lfcc = n_lfcc
        self.views = tuple(views)
        self.include_phase_in_spectral = include_phase_in_spectral

    def extract_spectral(self, signal: np.ndarray) -> tuple[list[float], list[str], list[str]]:
        """Log-Mel bands, LFCC, spectral shape descriptors, and optional phase-stability cues."""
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

        if self.include_phase_in_spectral and "phase" not in self.views:
            pv, pn, _ = self.extract_phase(signal)
            vals.extend(pv)
            names.extend(pn)
            groups.extend(["spectral"] * len(pv))

        return vals, names, groups

    def extract_phase(self, signal: np.ndarray) -> tuple[list[float], list[str], list[str]]:
        """Extract unwrapped phase-derivative (instantaneous frequency & group delay) statistics."""
        vals: list[float] = []
        names: list[str] = []
        groups: list[str] = []

        stft = librosa.stft(signal, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length)
        mag = np.abs(stft)
        phase = np.angle(stft)

        dphase_dt = np.angle(np.exp(1j * np.diff(phase, axis=1, prepend=phase[:, :1])))
        dphase_df = -np.angle(np.exp(1j * np.diff(phase, axis=0, prepend=phase[:1, :])))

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
        """Extract short-time energy, energy dynamics, zero-crossing rate, and envelope flux."""
        vals: list[float] = []
        names: list[str] = []
        groups: list[str] = []

        rms = librosa.feature.rms(y=signal, frame_length=self.win_length, hop_length=self.hop_length)
        rms_delta = np.diff(rms, axis=1, prepend=rms[:, :1])
        rms_accel = np.diff(rms_delta, axis=1, prepend=rms_delta[:, :1])
        zcr = librosa.feature.zero_crossing_rate(y=signal, frame_length=self.win_length, hop_length=self.hop_length)
        onset_env = librosa.onset.onset_strength(y=signal, sr=self.sr, hop_length=self.hop_length)[None, :]

        for feat, prefix in (
            (rms, "temp_rms"),
            (rms_delta, "temp_rms_delta"),
            (rms_accel, "temp_rms_accel"),
            (zcr, "temp_zcr"),
            (onset_env, "temp_onset_env"),
        ):
            v, n, g = _summarize_frames(feat, prefix, "temporal")
            vals.extend(v)
            names.extend(n)
            groups.extend(g)

        vals.append(float(len(signal) / self.sr))
        names.append("temp_duration_sec")
        groups.append("temporal")
        return vals, names, groups

    def extract_prosodic(self, signal: np.ndarray) -> tuple[list[float], list[str], list[str]]:
        """Extract F0/pitch contour statistics, voiced/unvoiced ratio, and pitch dynamics."""
        vals: list[float] = []
        names: list[str] = []
        groups: list[str] = []

        frame_len = max(self.win_length, 1024)
        f0 = librosa.yin(
            signal,
            fmin=50.0,
            fmax=500.0,
            sr=self.sr,
            frame_length=frame_len,
            hop_length=self.hop_length,
        )
        rms = librosa.feature.rms(y=signal, frame_length=self.win_length, hop_length=self.hop_length)[0]
        n_frames = min(len(f0), len(rms))
        f0 = f0[:n_frames]
        rms = rms[:n_frames]

        energy_thresh = max(1e-4, 0.25 * float(np.median(rms))) if n_frames > 0 else 1e-4
        voiced_flag = (rms > energy_thresh) & np.isfinite(f0) & (f0 > 55.0) & (f0 < 495.0)
        voiced_ratio = float(np.mean(voiced_flag)) if n_frames > 0 else 0.0
        voiced_f0 = f0[voiced_flag] if n_frames > 0 else np.array([], dtype=np.float32)

        if len(voiced_f0) > 1:
            f0_delta = np.diff(voiced_f0)
            f0_stats = (
                float(np.mean(voiced_f0)),
                float(np.std(voiced_f0)),
                float(np.median(voiced_f0)),
                float(np.percentile(voiced_f0, 90) - np.percentile(voiced_f0, 10)),
                float(np.mean(np.abs(f0_delta))),
            )
        elif len(voiced_f0) == 1:
            val = float(voiced_f0[0])
            f0_stats = (val, 0.0, val, 0.0, 0.0)
        else:
            f0_stats = (0.0, 0.0, 0.0, 0.0, 0.0)

        transitions = int(np.sum(np.abs(np.diff(voiced_flag.astype(int))))) if n_frames > 1 else 0
        duration_sec = max(len(signal) / self.sr, 1e-6)
        rms_voiced_ratio = float(np.mean(rms[voiced_flag]) / (np.mean(rms) + 1e-8)) if np.any(voiced_flag) else 0.0

        vals.extend([voiced_ratio, *f0_stats, transitions / duration_sec, rms_voiced_ratio])
        names.extend([
            "pros_voiced_ratio",
            "pros_f0_mean",
            "pros_f0_std",
            "pros_f0_median",
            "pros_f0_iqr",
            "pros_f0_abs_delta_mean",
            "pros_voiced_transitions_per_sec",
            "pros_voiced_energy_ratio",
        ])
        groups.extend(["prosodic"] * len(vals))
        return vals, names, groups

    def extract_semantic(self, signal: np.ndarray) -> tuple[list[float], list[str], list[str]]:
        """Extract articulatory-phonetic & syllabic-modulation descriptors for the Semantic view.

        Uses MFCC formant/articulation trajectories, spectral contrast/flatness, and
        2-8 Hz syllabic envelope modulation energy ratio (offline & deterministic).
        """
        vals: list[float] = []
        names: list[str] = []
        groups: list[str] = []

        mfcc = librosa.feature.mfcc(
            y=signal,
            sr=self.sr,
            n_mfcc=13,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
        )
        mfcc_delta = librosa.feature.delta(mfcc) if mfcc.shape[1] >= 9 else np.zeros_like(mfcc)
        contrast = librosa.feature.spectral_contrast(
            y=signal, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length
        )
        flatness = librosa.feature.spectral_flatness(
            y=signal, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length
        )

        for feat, prefix in (
            (mfcc[:8], "sem_mfcc"),
            (mfcc_delta[:8], "sem_mfcc_delta"),
            (contrast, "sem_contrast"),
            (flatness, "sem_flatness"),
        ):
            v, n, g = _summarize_frames(feat, prefix, "semantic")
            vals.extend(v)
            names.extend(n)
            groups.extend(g)

        # Syllabic modulation rate (2-8 Hz) over frame-rate RMS envelope (~100 Hz frame rate)
        rms = librosa.feature.rms(y=signal, frame_length=self.win_length, hop_length=self.hop_length)[0]
        frame_rate = self.sr / float(self.hop_length)
        if len(rms) >= 8:
            centered = rms - np.mean(rms)
            mod_spec = np.abs(np.fft.rfft(centered)) ** 2
            mod_freqs = np.fft.rfftfreq(len(centered), d=1.0 / frame_rate)
            total_mod = float(np.sum(mod_spec)) + 1e-10
            syllabic_mask = (mod_freqs >= 2.0) & (mod_freqs <= 8.0)
            syllabic_ratio = float(np.sum(mod_spec[syllabic_mask]) / total_mod)
            p_mod = mod_spec / total_mod
            mod_entropy = float(-np.sum(p_mod * np.log(p_mod + 1e-12)))
        else:
            syllabic_ratio, mod_entropy = 0.0, 0.0

        vals.extend([syllabic_ratio, mod_entropy])
        names.extend(["sem_syllabic_mod_ratio", "sem_mod_entropy"])
        groups.extend(["semantic", "semantic"])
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
            "prosodic": self.extract_prosodic,
            "semantic": self.extract_semantic,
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

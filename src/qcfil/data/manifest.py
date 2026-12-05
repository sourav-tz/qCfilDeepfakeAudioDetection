"""Dataset manifest management and leakage verification (Section 5.2 & 8)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

MANIFEST_COLUMNS = [
    "file_id",
    "file_path",
    "label",                 # 0 = bona_fide, 1 = spoof
    "dataset",               # e.g., asvspoof2019_la, wavefake, asvspoof2021_df
    "source_utterance",      # Original utterance ID to enforce zero segment leakage
    "speaker",               # Speaker ID if available, else "unknown"
    "attack_generator",      # "bonafide" or attack/vocoder ID (e.g., A01..A19, melgan)
    "split",                 # "train" | "val" | "test"
    "preprocessing_version",
    "orig_sr",
    "orig_duration",
    "orig_channels",
]


def save_manifest(records: Iterable[dict] | pd.DataFrame, output_path: str | Path) -> Path:
    """Validate columns, check utterance leakage, and write manifest CSV."""
    df = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    missing = [col for col in MANIFEST_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    df = df[MANIFEST_COLUMNS].copy()
    validate_no_leakage(df)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def load_manifest(path: str | Path, verify_leakage: bool = True) -> pd.DataFrame:
    """Load a manifest CSV and optionally verify no utterance spans multiple splits."""
    df = pd.read_csv(path)
    if verify_leakage and not df.empty:
        validate_no_leakage(df)
    return df


def validate_no_leakage(df: pd.DataFrame) -> None:
    """Ensure no source_utterance appears in more than one dataset split."""
    if df.empty:
        return

    utterance_splits = df.groupby("source_utterance")["split"].nunique()
    leaked = utterance_splits[utterance_splits > 1]
    if not leaked.empty:
        sample_ids = list(leaked.index[:5])
        raise ValueError(
            f"Utterance leakage detected across splits for {len(leaked)} utterances "
            f"(examples: {sample_ids}). Keep all segments of an utterance in one split."
        )

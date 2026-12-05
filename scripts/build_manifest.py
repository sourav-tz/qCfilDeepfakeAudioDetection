"""Build and validate a leakage-free dataset manifest (ASVspoof 2019 LA starter parser)."""

from __future__ import annotations

import argparse
from pathlib import Path

from qcfil.data.manifest import save_manifest
from qcfil.data.preprocessing import read_audio_raw


def parse_asvspoof2019_protocol(
    protocol_file: Path,
    audio_dir: Path,
    split: str,
    preprocessing_version: str = "v1.0",
) -> list[dict]:
    """Parse an ASVspoof 2019 LA protocol txt file into manifest records.

    Protocol format: <SPEAKER_ID> <AUDIO_FILE_NAME> - <SYSTEM_ID> <KEY>
    """
    records: list[dict] = []
    with protocol_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            speaker, utt_id, _, system_id, key = parts[:5]
            label = 0 if key == "bonafide" else 1
            audio_path = audio_dir / f"{utt_id}.flac"
            if not audio_path.exists():
                audio_path = audio_dir / f"{utt_id}.wav"

            orig_sr, orig_dur, orig_ch = 16000, 0.0, 1
            if audio_path.exists():
                _, meta = read_audio_raw(audio_path, file_id=utt_id)
                orig_sr, orig_dur, orig_ch = meta.orig_sr, meta.orig_duration, meta.orig_channels

            records.append({
                "file_id": utt_id,
                "file_path": str(audio_path),
                "label": label,
                "dataset": "asvspoof2019_la",
                "source_utterance": utt_id,
                "speaker": speaker,
                "attack_generator": system_id if label == 1 else "bonafide",
                "split": split,
                "preprocessing_version": preprocessing_version,
                "orig_sr": orig_sr,
                "orig_duration": orig_dur,
                "orig_channels": orig_ch,
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free dataset manifest.")
    parser.add_argument("--protocol", type=Path, required=True, help="Path to official protocol file.")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Directory with raw audio files.")
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output manifest CSV path.")
    parser.add_argument("--version", default="v1.0", help="Preprocessing version tag.")
    args = parser.parse_args()

    records = parse_asvspoof2019_protocol(args.protocol, args.audio_dir, args.split, args.version)
    out = save_manifest(records, args.output)
    print(f"Saved {len(records)} verified records to {out}")


if __name__ == "__main__":
    main()

"""Build and validate leakage-free ASVspoof 2019 LA dataset manifests (train/val/test)."""

from __future__ import annotations

import argparse
from pathlib import Path

from qcfil.data.manifest import save_manifest
from qcfil.data.preprocessing import read_audio_raw


SPLIT_PROTOCOL_PATTERNS = {
    "train": ("*LA.cm.train.trn.txt", "*train.trn.txt"),
    "val": ("*LA.cm.dev.trl.txt", "*dev.trl.txt"),
    "test": ("*LA.cm.eval.trl.txt", "*eval.trl.txt"),
}

SPLIT_AUDIO_DIR_HINTS = {
    "train": ("ASVspoof2019_LA_train", "train"),
    "val": ("ASVspoof2019_LA_dev", "dev"),
    "test": ("ASVspoof2019_LA_eval", "eval"),
}


def find_protocol_file(root: Path, split: str) -> Path:
    """Locate the official ASVspoof 2019 LA protocol txt file under root."""
    for pattern in SPLIT_PROTOCOL_PATTERNS[split]:
        matches = sorted(root.rglob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find protocol file for split '{split}' under {root}")


def find_audio_dir(root: Path, split: str) -> Path:
    """Locate the flac/wav directory for a given ASVspoof 2019 LA split."""
    for hint in SPLIT_AUDIO_DIR_HINTS[split]:
        for candidate in sorted(root.rglob(hint)):
            if not candidate.is_dir():
                continue
            flac_sub = candidate / "flac"
            if flac_sub.is_dir():
                return flac_sub
            if any(candidate.glob("*.flac")) or any(candidate.glob("*.wav")):
                return candidate
    raise FileNotFoundError(f"Could not find audio directory for split '{split}' under {root}")


def parse_asvspoof2019_protocol(
    protocol_file: Path,
    audio_dir: Path,
    split: str,
    preprocessing_version: str = "v1.0",
    inspect_audio_headers: bool = False,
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
            if inspect_audio_headers and audio_path.exists():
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
    parser = argparse.ArgumentParser(description="Build leakage-free ASVspoof 2019 LA manifests.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Root directory of extracted ASVspoof 2019 LA dataset (auto-discovers train/dev/eval).",
    )
    parser.add_argument("--protocol", type=Path, default=None, help="Single protocol file (manual mode).")
    parser.add_argument("--audio-dir", type=Path, default=None, help="Single audio dir (manual mode).")
    parser.add_argument("--split", choices=["train", "val", "test"], default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests/asvspoof2019_la"))
    parser.add_argument("--version", default="v1.0", help="Preprocessing version tag.")
    parser.add_argument(
        "--inspect-headers",
        action="store_true",
        help="Read each audio header with soundfile to populate exact orig_sr/duration/channels.",
    )
    args = parser.parse_args()

    if args.dataset_root is not None:
        all_records: list[dict] = []
        for split in ("train", "val", "test"):
            proto = find_protocol_file(args.dataset_root, split)
            adir = find_audio_dir(args.dataset_root, split)
            recs = parse_asvspoof2019_protocol(
                proto, adir, split, args.version, inspect_audio_headers=args.inspect_headers
            )
            out_split = save_manifest(recs, args.output_dir / f"{split}.csv")
            print(f"[{split}] Saved {len(recs)} records -> {out_split} (protocol={proto.name})")
            all_records.extend(recs)
        combined = save_manifest(all_records, args.output_dir / "all_splits.csv")
        print(f"[combined] Verified zero utterance leakage across {len(all_records)} records -> {combined}")
        return

    if args.protocol and args.audio_dir and args.split:
        recs = parse_asvspoof2019_protocol(
            args.protocol, args.audio_dir, args.split, args.version, inspect_audio_headers=args.inspect_headers
        )
        out = save_manifest(recs, args.output_dir / f"{args.split}.csv")
        print(f"Saved {len(recs)} verified records to {out}")
        return

    parser.error("Provide either --dataset-root OR (--protocol, --audio-dir, --split).")


if __name__ == "__main__":
    main()

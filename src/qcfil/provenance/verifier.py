"""Step 2: Provenance-Conditioned Metadata Verification.

Verifies device authentication, cryptographic HMAC/signature validity,
timestamp consistency, and audio payload integrity without introducing
synthetic ground-truth label leakage during benchmark evaluation.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

ProvenanceStatus = Literal["Valid", "Invalid", "Unverified"]


@dataclass
class ProvenanceMetadata:
    """Container & cryptographic provenance metadata attached to an audio segment/recording."""

    device_id: str | None = None
    certificate_id: str | None = None
    signature_hex: str | None = None
    timestamp_utc: float | None = None
    expected_sha256: str | None = None
    mode: Literal["verified", "neutral"] = "neutral"


@dataclass
class ProvenanceResult:
    """Structured outcome of Step 2 metadata verification."""

    status: ProvenanceStatus
    device_authenticated: bool
    signature_valid: bool
    timestamp_consistent: bool
    payload_hash_valid: bool
    confidence: float                   # in [0.0, 1.0]; 0.5 = neutral/unverified
    conditioning_vector: np.ndarray     # shape (4,) -> [device, sig, time, hash]
    reasons: list[str] = field(default_factory=list)


def compute_audio_sha256(signal: np.ndarray) -> str:
    """Compute a deterministic SHA-256 digest of a float32 waveform."""
    arr = np.asarray(signal, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def sign_provenance_payload(
    secret_key: bytes,
    device_id: str,
    certificate_id: str,
    timestamp_utc: float,
    audio_sha256: str,
) -> str:
    """Generate an HMAC-SHA256 provenance signature for an authenticated recording."""
    message = f"{device_id}|{certificate_id}|{timestamp_utc:.3f}|{audio_sha256}".encode("utf-8")
    return hmac.new(secret_key, message, hashlib.sha256).hexdigest()


class ProvenanceVerifier:
    """Verify metadata signals and emit provenance status + conditioning vector."""

    def __init__(
        self,
        trusted_device_keys: dict[str, bytes] | None = None,
        valid_certificates: set[str] | None = None,
        max_clock_skew_sec: float = 300.0,
        min_valid_timestamp: float = 1_500_000_000.0,
    ) -> None:
        self.trusted_device_keys = trusted_device_keys or {}
        self.valid_certificates = valid_certificates or set()
        self.max_clock_skew_sec = max_clock_skew_sec
        self.min_valid_timestamp = min_valid_timestamp

    def verify(
        self,
        metadata: ProvenanceMetadata | None,
        signal: np.ndarray | None = None,
        reference_now_utc: float | None = None,
    ) -> ProvenanceResult:
        """Evaluate device auth, signature, timestamp, and payload hash.

        When metadata is None or metadata.mode == 'neutral' (standard for benchmark datasets
        such as ASVspoof 2019 LA without cryptographic headers), emits 'Unverified' with neutral
        conditioning [0.5, 0.5, 0.5, 0.5] so acoustic learning remains completely unbiased.
        """
        if metadata is None or metadata.mode == "neutral":
            return ProvenanceResult(
                status="Unverified",
                device_authenticated=False,
                signature_valid=False,
                timestamp_consistent=False,
                payload_hash_valid=False,
                confidence=0.5,
                conditioning_vector=np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
                reasons=["No cryptographic provenance metadata present (neutral acoustic-only mode)."],
            )

        reasons: list[str] = []
        now_utc = reference_now_utc if reference_now_utc is not None else time.time()

        # 1. Device & certificate authentication
        dev_ok = (
            metadata.device_id is not None
            and metadata.device_id in self.trusted_device_keys
            and (not self.valid_certificates or (metadata.certificate_id in self.valid_certificates))
        )
        if not dev_ok:
            reasons.append("Device ID or certificate not in trusted registry.")

        # 2. Timestamp consistency
        ts_ok = (
            metadata.timestamp_utc is not None
            and metadata.timestamp_utc >= self.min_valid_timestamp
            and metadata.timestamp_utc <= (now_utc + self.max_clock_skew_sec)
        )
        if not ts_ok:
            reasons.append("Timestamp missing, pre-epoch, or exceeds allowed future clock skew.")

        # 3. Payload SHA-256 integrity
        actual_hash = compute_audio_sha256(signal) if signal is not None else metadata.expected_sha256
        hash_ok = (
            metadata.expected_sha256 is not None
            and actual_hash is not None
            and hmac.compare_digest(metadata.expected_sha256, actual_hash)
        )
        if not hash_ok:
            reasons.append("Audio payload SHA-256 hash mismatch or missing.")

        # 4. Cryptographic HMAC signature check
        sig_ok = False
        if dev_ok and metadata.signature_hex and metadata.timestamp_utc is not None and actual_hash is not None:
            secret = self.trusted_device_keys[metadata.device_id]  # type: ignore[index]
            expected_sig = sign_provenance_payload(
                secret_key=secret,
                device_id=metadata.device_id or "",
                certificate_id=metadata.certificate_id or "",
                timestamp_utc=metadata.timestamp_utc,
                audio_sha256=actual_hash,
            )
            sig_ok = hmac.compare_digest(expected_sig, metadata.signature_hex)
        if not sig_ok:
            reasons.append("Cryptographic provenance signature invalid or missing.")

        checks = [dev_ok, sig_ok, ts_ok, hash_ok]
        cond_vec = np.array([1.0 if c else 0.0 for c in checks], dtype=np.float32)
        confidence = float(np.mean(cond_vec))
        status: ProvenanceStatus = "Valid" if all(checks) else "Invalid"

        return ProvenanceResult(
            status=status,
            device_authenticated=dev_ok,
            signature_valid=sig_ok,
            timestamp_consistent=ts_ok,
            payload_hash_valid=hash_ok,
            confidence=confidence,
            conditioning_vector=cond_vec,
            reasons=reasons,
        )

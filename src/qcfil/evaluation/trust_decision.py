"""Step 5 & Step 6: Four-Level Trust Decision and Segment/Recording Trust Reports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

from qcfil.evaluation.uncertainty import UncertaintyEstimate
from qcfil.provenance.verifier import ProvenanceStatus


class TrustLevel(str, Enum):
    TRUSTED = "Trusted"
    UNTRUSTED = "Untrusted"
    CONFIRMED_DEEPFAKE = "Confirmed DeepFake"
    UNCERTAIN_UNKNOWN = "Uncertain / Unknown"


@dataclass
class SegmentTrustReport:
    segment_id: str
    source_utterance: str
    p_spoof: float
    disagreement: float
    ood_distance: float
    uncertainty_score: float
    is_uncertain: bool
    provenance_status: ProvenanceStatus
    trust_level: str
    rationale: str


@dataclass
class RecordingTrustReport:
    source_utterance: str
    n_segments: int
    mean_p_spoof: float
    max_p_spoof: float
    segment_disagreement: float
    mean_uncertainty_score: float
    max_ood_distance: float
    provenance_status: ProvenanceStatus
    trust_level: str
    rationale: str
    segments: list[SegmentTrustReport] = field(default_factory=list)


def decide_trust_level(
    p_spoof: float,
    uncertainty: UncertaintyEstimate | bool,
    provenance_status: ProvenanceStatus = "Unverified",
    tau_low: float = 0.35,
    tau_high: float = 0.65,
) -> tuple[TrustLevel, str]:
    """Step 5: Combine acoustic prediction, uncertainty, and provenance into 4 trust levels.

    Rules:
    1. Confirmed DeepFake: high spoof confidence (p_spoof >= tau_high) and not uncertain,
       OR moderate/high spoof with Invalid provenance.
    2. Uncertain / Unknown: flagged uncertain (high disagreement or OOD),
       OR borderline acoustic score (tau_low <= p_spoof < tau_high) without invalid provenance.
    3. Untrusted: acoustic looks bona fide (< tau_low) or borderline, but Provenance is Invalid,
       OR acoustic is bona fide while Provenance is Unverified (cannot certify hardware/signature origin).
    4. Trusted: bona fide acoustic prediction (p_spoof < tau_low), low uncertainty, AND Valid provenance.
    """
    is_uncertain = uncertainty.is_uncertain if isinstance(uncertainty, UncertaintyEstimate) else bool(uncertainty)

    if p_spoof >= tau_high and (not is_uncertain or provenance_status == "Invalid"):
        return (
            TrustLevel.CONFIRMED_DEEPFAKE,
            f"Strong synthetic acoustic evidence (p_spoof={p_spoof:.3f} >= {tau_high:.2f}; provenance={provenance_status}).",
        )

    if is_uncertain:
        return (
            TrustLevel.UNCERTAIN_UNKNOWN,
            f"High predictive disagreement or OOD signal detected (p_spoof={p_spoof:.3f}; provenance={provenance_status}).",
        )

    if provenance_status == "Invalid":
        return (
            TrustLevel.UNTRUSTED,
            f"Provenance verification failed (Invalid metadata/signature) despite p_spoof={p_spoof:.3f}.",
        )

    if tau_low <= p_spoof < tau_high:
        return (
            TrustLevel.UNCERTAIN_UNKNOWN,
            f"Borderline acoustic score ({p_spoof:.3f} in [{tau_low:.2f}, {tau_high:.2f})); deferred for review.",
        )

    # p_spoof < tau_low and not uncertain
    if provenance_status == "Valid":
        return (
            TrustLevel.TRUSTED,
            f"Bona fide acoustic prediction (p_spoof={p_spoof:.3f}) corroborated by Valid provenance.",
        )

    return (
        TrustLevel.UNTRUSTED,
        f"Acoustic appears bona fide (p_spoof={p_spoof:.3f}), but provenance is Unverified.",
    )


def build_trust_reports(
    segment_records: list[SegmentTrustReport],
    tau_low: float = 0.35,
    tau_high: float = 0.65,
) -> list[RecordingTrustReport]:
    """Step 6: Aggregate segment-level reports into recording-level trust reports."""
    by_utt: dict[str, list[SegmentTrustReport]] = {}
    for seg in segment_records:
        by_utt.setdefault(seg.source_utterance, []).append(seg)

    reports: list[RecordingTrustReport] = []
    for utt_id, segs in by_utt.items():
        probs = np.array([s.p_spoof for s in segs], dtype=float)
        unc_scores = np.array([s.uncertainty_score for s in segs], dtype=float)
        ood_dists = np.array([s.ood_distance for s in segs], dtype=float)

        mean_p = float(np.mean(probs))
        max_p = float(np.max(probs))
        seg_dis = float(np.std(probs)) if len(probs) > 1 else 0.0
        any_uncertain = any(s.is_uncertain for s in segs) or (seg_dis >= 0.15)

        statuses = {s.provenance_status for s in segs}
        if "Invalid" in statuses:
            prov_status: ProvenanceStatus = "Invalid"
        elif statuses == {"Valid"}:
            prov_status = "Valid"
        else:
            prov_status = "Unverified"

        trust_level, rationale = decide_trust_level(
            p_spoof=mean_p,
            uncertainty=any_uncertain,
            provenance_status=prov_status,
            tau_low=tau_low,
            tau_high=tau_high,
        )
        reports.append(
            RecordingTrustReport(
                source_utterance=utt_id,
                n_segments=len(segs),
                mean_p_spoof=mean_p,
                max_p_spoof=max_p,
                segment_disagreement=seg_dis,
                mean_uncertainty_score=float(np.mean(unc_scores)),
                max_ood_distance=float(np.max(ood_dists)),
                provenance_status=prov_status,
                trust_level=trust_level.value,
                rationale=rationale,
                segments=segs,
            )
        )
    return reports


def export_trust_reports(
    reports: list[RecordingTrustReport],
    json_path: str | Path,
    csv_path: str | Path | None = None,
) -> None:
    """Save recording-level and segment-level trust reports to JSON (and optional flat CSV)."""
    jpath = Path(json_path)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text(json.dumps([asdict(r) for r in reports], indent=2), encoding="utf-8")

    if csv_path is not None:
        cpath = Path(csv_path)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "source_utterance": r.source_utterance,
                "n_segments": r.n_segments,
                "mean_p_spoof": round(r.mean_p_spoof, 4),
                "max_p_spoof": round(r.max_p_spoof, 4),
                "segment_disagreement": round(r.segment_disagreement, 4),
                "mean_uncertainty_score": round(r.mean_uncertainty_score, 4),
                "max_ood_distance": round(r.max_ood_distance, 4),
                "provenance_status": r.provenance_status,
                "trust_level": r.trust_level,
                "rationale": r.rationale,
            }
            for r in reports
        ]
        pd.DataFrame(rows).to_csv(cpath, index=False)

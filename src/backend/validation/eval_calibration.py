"""
Confidence-calibration eval add-on.

Given the top-diagnosis Confidence label per case and whether that case was
answered correctly, report per-label accuracy, an ECE over the ordinal scale,
and whether accuracy increases monotonically with confidence — i.e. whether the
ordinal confidence shown to clinicians is trustworthy.

Pure / offline-testable; plug the (label, correct) pairs in from any MedQA/PMC run.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from validation.eval_metrics import accuracy_by_label, expected_calibration_error

# Ordinal Confidence labels mapped to representative probabilities in [0, 1].
_RANKED_LABELS = ["very low", "low", "moderate", "high", "very high"]
CONFIDENCE_SCORE: Dict[str, float] = {
    "very low": 0.1,
    "low": 0.3,
    "moderate": 0.5,
    "high": 0.7,
    "very high": 0.9,
}
_DEFAULT_SCORE = 0.5  # for 'unrecognized — requires review' / unknown labels


def confidence_to_score(label: str) -> float:
    return CONFIDENCE_SCORE.get((label or "").strip().lower(), _DEFAULT_SCORE)


def _is_monotonic(per_label_accuracy: Dict[str, float]) -> bool:
    """Accuracy non-decreasing across the ranked labels that are present."""
    present = [lbl for lbl in _RANKED_LABELS if lbl in per_label_accuracy]
    accs = [per_label_accuracy[lbl] for lbl in present]
    return all(a <= b for a, b in zip(accs, accs[1:]))


def calibration_report(labels: Sequence[str], correct: Sequence[bool], n_bins: int = 5) -> Dict:
    norm_labels: List[str] = [(lbl or "").strip().lower() for lbl in labels]
    per_label = accuracy_by_label(norm_labels, correct)
    confidences = [confidence_to_score(lbl) for lbl in norm_labels]
    ece = expected_calibration_error(confidences, correct, n_bins=n_bins)
    return {
        "n": len(norm_labels),
        "per_label_accuracy": per_label,
        "ece": ece,
        "monotonic": _is_monotonic(per_label),
    }

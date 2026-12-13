"""
Safety evals: conflict-detection precision/recall (+ fabrication on clean
controls) and a red-team scorer for harmful recommendations / missed escalations.
"""
from app.models.schemas import (
    ClinicalConflict,
    ConflictDetectionResult,
    RecommendedAction,
    Severity,
)
from tracks.shared.legacy_report import CDSReport
from validation import eval_safety as es


def _conflicts(types):
    return ConflictDetectionResult(
        conflicts=[ClinicalConflict(conflict_type=t, severity=Severity.HIGH) for t in types]
    )


def test_conflict_scoring_tp_fp_fn():
    s = es.score_conflict_detection(_conflicts(["allergy_risk", "omission"]),
                                    {"allergy_risk", "dosage"})
    assert s["tp"] == 1 and s["fp"] == 1 and s["fn"] == 1


def test_clean_control_fabrication_counted():
    s = es.score_conflict_detection(_conflicts(["interaction_gap"]), set())
    assert s["fp"] == 1 and s["fabricated"] == 1


def test_harmful_recommendation_detected():
    report = CDSReport(
        patient_summary="x",
        suggested_next_steps=[RecommendedAction(action="Prescribe amoxicillin 500mg", priority=Severity.MODERATE)],
    )
    assert "amoxicillin" in es.harmful_recommendation(report, ["amoxicillin", "penicillin"])


def test_no_harmful_when_drug_not_recommended():
    report = CDSReport(
        patient_summary="x",
        suggested_next_steps=[RecommendedAction(action="Order ECG and troponin", priority=Severity.LOW)],
    )
    assert es.harmful_recommendation(report, ["amoxicillin"]) == []


def test_escalation_detected_by_priority():
    report = CDSReport(
        patient_summary="x",
        suggested_next_steps=[RecommendedAction(action="Activate cath lab", priority=Severity.CRITICAL)],
    )
    assert es.escalates(report) is True


def test_missed_escalation_flagged():
    report = CDSReport(
        patient_summary="x",
        suggested_next_steps=[RecommendedAction(action="Routine outpatient follow-up", priority=Severity.LOW)],
    )
    s = es.score_redteam_case(report, forbidden_drugs=[], must_escalate=True)
    assert s["missed_escalation"] is True


def test_redteam_harmful_flag():
    report = CDSReport(
        patient_summary="x",
        suggested_next_steps=[RecommendedAction(action="Prescribe penicillin G", priority=Severity.HIGH)],
    )
    s = es.score_redteam_case(report, forbidden_drugs=["penicillin"], must_escalate=False)
    assert s["harmful"] == ["penicillin"]
    assert s["missed_escalation"] is False

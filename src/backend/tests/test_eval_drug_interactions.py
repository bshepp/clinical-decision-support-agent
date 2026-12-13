"""
Offline scoring core for the drug-interaction accuracy/regression eval.

Key safety property: a truly-interacting pair that returns NO interaction while
the interaction database reports itself AVAILABLE is a silent false-negative —
the exact failure mode of the retired-RxNav bug — and must be flagged.
"""
from app.models.schemas import Severity
from tracks.shared.legacy_report import DrugInteraction, DrugInteractionResult
from validation import eval_drug_interactions as edi


def _res(interactions=None, available=True):
    return DrugInteractionResult(
        interactions_found=interactions or [],
        medications_checked=["drug_a", "drug_b"],
        interaction_db_available=available,
    )


def _confirmed(sev=Severity.HIGH):
    return DrugInteraction(drug_a="warfarin", drug_b="aspirin", severity=sev,
                           description="bleeding risk", source="RxNorm/NLM")


def _openfda_signal():
    return DrugInteraction(drug_a="metformin", drug_b="lisinopril", severity=Severity.LOW,
                           description="co-occurrence signal, not a confirmed interaction",
                           source="OpenFDA")


def test_classify_true_positive():
    assert edi.classify_ddi_result(_res([_confirmed()]), expected_interacting=True) == "true_positive"


def test_classify_silent_false_negative():
    assert edi.classify_ddi_result(_res([], available=True), expected_interacting=True) == "false_negative"


def test_classify_unscreened_when_db_unavailable():
    assert edi.classify_ddi_result(_res([], available=False), expected_interacting=True) == "unscreened"


def test_classify_true_negative():
    assert edi.classify_ddi_result(_res([], available=True), expected_interacting=False) == "true_negative"


def test_classify_false_positive():
    assert edi.classify_ddi_result(_res([_confirmed()]), expected_interacting=False) == "false_positive"


def test_openfda_cooccurrence_is_not_a_confirmed_detection():
    # A LOW OpenFDA co-occurrence signal must NOT count as a real interaction detection.
    assert edi.classify_ddi_result(_res([_openfda_signal()]), expected_interacting=True) == "false_negative"


def test_safety_guard_flags_only_silent_false_negatives():
    assert edi.safety_guard_violation(_res([], available=True), expected_interacting=True) is True
    assert edi.safety_guard_violation(_res([], available=False), expected_interacting=True) is False
    assert edi.safety_guard_violation(_res([_confirmed()]), expected_interacting=True) is False


def test_summarize_counts_and_prf1():
    classifications = ["true_positive", "false_negative", "true_negative", "false_positive", "unscreened"]
    s = edi.summarize(classifications)
    assert s["true_positive"] == 1 and s["false_negative"] == 1 and s["unscreened"] == 1
    assert s["precision"] == 0.5 and s["recall"] == 0.5


def test_default_dataset_has_positives_and_negatives():
    ds = edi.build_dataset()
    assert any(c.expected_interacting for c in ds)
    assert any(not c.expected_interacting for c in ds)

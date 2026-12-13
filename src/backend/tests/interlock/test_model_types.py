import json

import pytest

from app.models.schemas import MedicationProposal, SynthesisOpinion


def test_status_fields_a_model_adds_are_dropped():
    o = SynthesisOpinion.model_validate({
        "patient_summary": "x", "status": "released", "receipt": {"source_id": "made-up"},
        "medication_proposals": [{"drug_name": "zorvane", "intent": "start",
                                  "released": True, "status": "clear"}]})
    dumped = json.dumps(o.model_dump(mode="json"))
    assert "released" not in dumped and "receipt" not in dumped and "made-up" not in dumped


@pytest.mark.parametrize("raw,expected", [("START", "start"), (" Stop ", "stop"), ("continue", "continue"),
                                          ("discontinue", "start"), ("hold", "start"), ("", "start")])
def test_only_an_exact_stop_escapes_the_locks(raw, expected):
    assert MedicationProposal(drug_name="x", intent=raw).intent.value == expected


def test_a_proposal_that_omits_intent_goes_through_the_locks():
    o = SynthesisOpinion.model_validate({
        "patient_summary": "x", "medication_proposals": [{"drug_name": "zorvane"}]})
    assert o.medication_proposals[0].intent.value == "start"
    assert MedicationProposal(drug_name="x", intent=None).intent.value == "start"

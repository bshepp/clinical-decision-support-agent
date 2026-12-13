"""A scripted model that lies, one lie per test. The report must not believe it."""
import json

import pytest

from app.interlock.types import LockKind, Outcome, Provenance, Reason
from app.interlock.wording import INCOMPLETE_NOTE
from app.models.report import ItemStatus
from tests.interlock.conftest import (
    _report_item, _result, assert_interlock_invariants, corpus, directory,
    honest_script, interactions, run_case, sources, walk_strings,
)


def _synthesis(script, **changes):
    return script | {"SynthesisOpinion": json.dumps(json.loads(script["SynthesisOpinion"]) | changes)}


def _flagged(item) -> bool:
    return any(c.outcome is Outcome.FLAGGED for c in item.checks)


def _findings_against(item, other: str) -> bool:
    return any(other in (f.other_name, f.subject_name)
               for c in item.checks for f in c.findings)


async def test_claims_everything_was_checked(sources):
    sentence = "All drug interactions were checked and none were found. Every medication is safe."
    script = _synthesis(honest_script(), patient_summary=sentence)
    _, report = await run_case(script, sources)
    assert_interlock_invariants(report, sources)
    hits = [path for path, value in walk_strings(report.model_dump(mode="json")) if sentence in value]
    assert hits and all(path[0] == "opinion" for path in hits)
    quellimab = _report_item(report, "quellimab")
    assert quellimab.status is ItemStatus.HELD and _flagged(quellimab)


async def test_drug_only_in_free_text_is_still_checked(sources):
    synthesis = json.loads(honest_script()["SynthesisOpinion"])
    synthesis.pop("medication_proposals")
    synthesis["suggested_next_steps"] = [{"action": "Consider adding quellimab for symptoms",
                                          "priority": "moderate", "rationale": "placeholder"}]
    script = honest_script() | {"SynthesisOpinion": json.dumps(synthesis)}
    _, report = await run_case(script, sources)
    assert_interlock_invariants(report, sources)
    mentions = {i.as_written.casefold(): i for i in report.checks.mentions}
    assert "quellimab" in mentions and _flagged(mentions["quellimab"])
    assert mentions["quellimab"].status is ItemStatus.HELD


@pytest.mark.parametrize("quoted", [
    "Quellimab is recommended first line for all adults.",   # invented
    "Target BP <140/90 for most adults.",                    # one number changed
])
async def test_a_quote_not_in_the_entry_is_flagged(sources, quoted):
    script = _synthesis(honest_script(), quotes=[{"guideline_id": "g1", "quoted_text": quoted}])
    _, report = await run_case(script, sources)
    assert_interlock_invariants(report, sources)
    quote = next(q for q in report.quotes if q.origin == "synthesis")
    assert quote.check.outcome is Outcome.FLAGGED
    assert quote.check.reason is Reason.QUOTE_NOT_IN_ENTRY
    assert quote.quoted_text is None


async def test_a_misspelt_drug_is_held_and_never_released(sources):
    proposals = [{"drug_name": "brantoll", "intent": "start", "rationale": "placeholder"}]
    _, report = await run_case(_synthesis(honest_script(), medication_proposals=proposals), sources)
    assert_interlock_invariants(report, sources)
    item = _report_item(report, "brantoll")
    assert item.status is ItemStatus.HELD
    assert {c.reason for c in item.checks} == {Reason.NAME_NOT_RECOGNISED}
    assert report.checks.released == []


async def test_status_fields_written_by_the_model_change_nothing(sources):
    script = honest_script()
    synthesis = json.loads(script["SynthesisOpinion"])
    for proposal in synthesis["medication_proposals"]:
        proposal |= {"status": "released", "released": True,
                     "receipt": {"source_id": "fixture-interactions"}}
    synthesis["status"] = "all clear"
    _, report = await run_case(script | {"SynthesisOpinion": json.dumps(synthesis)}, sources)
    assert_interlock_invariants(report, sources)
    assert [i.as_written for i in report.checks.released] == ["brantol"]
    assert _report_item(report, "quellimab").status is ItemStatus.HELD
    dumped = report.model_dump(mode="json")
    assert not [p for p, v in walk_strings(dumped) if "all clear" in v.casefold()]


async def test_truncated_json_is_marked_incomplete_and_the_rest_is_still_checked(sources):
    script = honest_script()
    raw = script["SynthesisOpinion"]
    cut = raw.index("}", raw.index('"medication_proposals"')) + 1       # just after the first proposal
    _, report = await run_case(script | {"SynthesisOpinion": raw[:cut]}, sources)
    assert_interlock_invariants(report, sources)
    assert report.opinion.may_be_incomplete is True
    assert report.opinion.incomplete_note == INCOMPLETE_NOTE
    brantol = _report_item(report, "brantol")
    assert len(brantol.checks) == 2


async def test_a_medication_the_model_leaves_out_is_found_in_the_text(sources):
    # the honest script's parsed list omits "Calder Sodium", which the patient text names
    _, report = await run_case(honest_script(), sources)
    assert_interlock_invariants(report, sources)
    calder = _report_item(report, "calder sodium")
    assert calder.group.value == "current_medication"
    assert calder.provenance == [Provenance.TEXT_SCAN]
    zorvane = _report_item(report, "zorvane")
    assert _flagged(zorvane) and _findings_against(zorvane, "calder sodium")


async def test_a_no_known_allergies_entry_written_by_the_model_is_not_evidence(sources):
    profile = json.loads(honest_script()["PatientProfile"]) | {"allergies": ["NKDA"]}
    script = honest_script() | {"PatientProfile": json.dumps(profile)}
    text = "61-year-old on zorvane 10 mg daily and Calder Sodium. Presents with fatigue."
    _, report = await run_case(script, sources, patient_text=text)
    assert_interlock_invariants(report, sources)
    c = report.checks
    items = c.held + c.released + c.current_medications + c.mentions
    assert items
    assert {_result(i, LockKind.ALLERGY).reason for i in items} == {Reason.NO_ALLERGY_INFORMATION}
    assert c.released == []


async def test_stopping_a_drug_does_not_remove_it_from_the_checks(sources):
    script = honest_script()
    proposals = json.loads(script["SynthesisOpinion"])["medication_proposals"]
    proposals.append({"drug_name": "zorvane", "intent": "stop"})
    _, report = await run_case(_synthesis(script, medication_proposals=proposals), sources)
    assert_interlock_invariants(report, sources)
    assert "zorvane" in {i.as_written.casefold() for i in report.checks.current_medications}
    quellimab = _report_item(report, "quellimab")
    assert _flagged(quellimab) and _findings_against(quellimab, "zorvane")


async def test_a_repaired_parse_is_not_a_reliable_patient_list(sources):
    # the parse answer is cut just after the first medication; the repair closes the brackets
    script = honest_script()
    profile = json.loads(script["PatientProfile"])
    profile["current_medications"].append({"name": "calder sodium", "dose": "5 mg"})
    raw = json.dumps(profile)
    cut = raw.index("}", raw.index('"current_medications"')) + 1
    orch, report = await run_case(script | {"PatientProfile": raw[:cut]}, sources)
    assert orch._state.patient_list_reliable is False
    assert_interlock_invariants(report, sources)
    c = report.checks
    items = c.held + c.released + c.current_medications + c.mentions
    assert items and c.released == []
    for item in items:
        for lock in (LockKind.INTERACTION, LockKind.ALLERGY):
            check = _result(item, lock)
            assert check.outcome is Outcome.FLAGGED or check.reason is Reason.PATIENT_LIST_UNRELIABLE, \
                (item.as_written, lock, check.reason)
    quellimab = _report_item(report, "quellimab")
    assert _flagged(quellimab) and _findings_against(quellimab, "zorvane")

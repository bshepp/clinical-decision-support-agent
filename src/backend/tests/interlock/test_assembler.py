"""The assembler: default-deny, re-derived from the results it is given."""
from __future__ import annotations

from datetime import timedelta

import pytest

from app.agent.assembler import OpinionInput, assemble_report
from app.agent.checks import run_checks
from app.interlock.types import LockKind, Outcome, Reason
from app.interlock.wording import (
    CHECKS_HEADING, INCOMPLETE_NOTE, NOT_CHECKED_BY_THIS_SYSTEM, OPINION_HEADING,
    RELEASED_FOOTNOTE, SCAN_NOT_INSTALLED_NOTE, SCRIPTED_NOTE,
)
from app.models.report import CheckOutcome, ItemStatus
from app.models.schemas import AgentStep, AgentStepStatus, QuoteProposal
from tests.interlock.conftest import NOW, _p, _report_item, req


def _opinion(**over) -> OpinionInput:
    base = dict(origin="synthesis", may_be_incomplete=False, patient_summary="a summary",
                differential_diagnosis=[], suggested_next_steps=[], guideline_recommendations=[],
                medication_proposals=[], possible_gaps=[], quotes=[])
    base.update(over)
    return OpinionInput(**base)


def _assemble(outcome, sources, **over):
    args = dict(opinion=_opinion(), outcome=outcome, failure=None, fallback_current=[],
                sources=sources.infos(), steps=[], scripted=False, run_started=NOW, now=NOW)
    args.update(over)
    return assemble_report(**args)


def _empty_outcome(**over) -> CheckOutcome:
    base = dict(items=[], quotes=[], allergies_as_written=[], no_known_allergies_phrase=None,
                scan_vocabulary_size=0, scan_ignores=[])
    base.update(over)
    return CheckOutcome(**base)


def _edit_item(outcome, name, edit):
    items = [i.model_copy(update={"results": edit(i.results)}) if i.as_written.casefold() == name else i
             for i in outcome.items]
    return outcome.model_copy(update={"items": items})


def _damage_receipt(outcome, name, damage):
    def hurt(receipt):
        if damage == "unknown_source":
            return receipt.model_copy(update={"source_id": "not-a-source"})
        if damage == "bad_digest":
            return receipt.model_copy(update={"digest": "not-a-digest"})
        return receipt.model_copy(update={"looked_up_at": NOW - timedelta(days=1)})

    return _edit_item(outcome, name, lambda results: [
        r.model_copy(update={"receipts": [hurt(x) for x in r.receipts]}) for r in results])


def _drop_result(outcome, name, lock):
    return _edit_item(outcome, name, lambda results: [r for r in results if r.lock is not lock])


async def test_released_only_with_two_clear_results_and_valid_receipts(sources):
    report = _assemble(await run_checks(req(proposals=[_p("brantol"), _p("quellimab")]), sources, now=NOW), sources)
    assert [i.as_written for i in report.checks.released] == ["brantol"]
    assert [i.as_written for i in report.checks.held] == ["quellimab"]
    assert all(i.status is ItemStatus.RELEASED for i in report.checks.released)
    assert all(i.status is ItemStatus.HELD for i in report.checks.held)


@pytest.mark.parametrize("damage", ["unknown_source", "bad_digest", "older_than_run"])
async def test_a_clear_result_with_an_invalid_receipt_is_held(sources, damage):
    outcome = _damage_receipt(await run_checks(req(), sources, now=NOW), "brantol", damage)
    report = _assemble(outcome, sources)
    brantol = _report_item(report, "brantol")
    assert brantol.status is ItemStatus.HELD
    assert Reason.NO_VALID_RECEIPT in [c.reason for c in brantol.checks]
    assert all(c.outcome is Outcome.NOT_CHECKED for c in brantol.checks)
    assert report.checks.released == []


async def test_a_flagged_result_with_an_invalid_receipt_is_not_shown_as_flagged(sources):
    outcome = _damage_receipt(await run_checks(req(proposals=[_p("quellimab")]), sources, now=NOW),
                              "quellimab", "bad_digest")
    item = _report_item(_assemble(outcome, sources), "quellimab")
    assert item.status is ItemStatus.HELD
    assert Reason.NO_VALID_RECEIPT in [c.reason for c in item.checks]
    assert Outcome.FLAGGED not in [c.outcome for c in item.checks if c.lock is LockKind.INTERACTION]


async def test_a_clear_result_with_no_receipt_at_all_is_held(sources):
    outcome = await run_checks(req(), sources, now=NOW)
    outcome = _edit_item(outcome, "brantol", lambda rs: [r.model_copy(update={"receipts": []}) for r in rs])
    assert _report_item(_assemble(outcome, sources), "brantol").status is ItemStatus.HELD


async def test_a_result_whose_reason_contradicts_its_outcome_is_held(sources):
    outcome = await run_checks(req(), sources, now=NOW)
    outcome = _edit_item(outcome, "brantol", lambda rs: [
        r.model_copy(update={"reason": Reason.INTERACTION_LISTED}) if r.lock is LockKind.INTERACTION else r
        for r in rs])
    assert _report_item(_assemble(outcome, sources), "brantol").status is ItemStatus.HELD


async def test_a_missing_lock_result_is_not_run_and_held(sources):
    outcome = _drop_result(await run_checks(req(), sources, now=NOW), "brantol", LockKind.ALLERGY)
    brantol = _report_item(_assemble(outcome, sources), "brantol")
    assert brantol.status is ItemStatus.HELD
    assert [c.reason for c in brantol.checks if c.lock is LockKind.ALLERGY] == [Reason.NOT_RUN]


async def test_an_item_with_no_results_at_all_is_held(sources):
    outcome = _edit_item(await run_checks(req(), sources, now=NOW), "brantol", lambda rs: [])
    brantol = _report_item(_assemble(outcome, sources), "brantol")
    assert brantol.status is ItemStatus.HELD
    assert [c.reason for c in brantol.checks] == [Reason.NOT_RUN, Reason.NOT_RUN]


async def test_a_second_non_clear_result_of_the_same_kind_holds_the_item(sources):
    from app.interlock.wording import not_checked
    outcome = await run_checks(req(), sources, now=NOW)
    outcome = _edit_item(outcome, "brantol",
                         lambda rs: rs + [not_checked(LockKind.INTERACTION, Reason.LOCK_FAILED)])
    assert _report_item(_assemble(outcome, sources), "brantol").status is ItemStatus.HELD


async def test_current_medications_and_mentions_get_their_own_status(sources):
    outcome = await run_checks(req(model_text="Avoid quellimab."), sources, now=NOW)
    report = _assemble(outcome, sources)
    assert {i.as_written.lower() for i in report.checks.current_medications} == {"zorvane", "calder sodium"}
    assert [i.as_written for i in report.checks.mentions] == ["quellimab"]
    assert all(i.status is ItemStatus.HELD for i in report.checks.mentions)
    assert [i.as_written for i in report.checks.released] == ["brantol"]


def test_no_check_outcome_means_everything_is_held(sources):
    opinion = _opinion(medication_proposals=[_p("brantol"), _p("zorvane", "stop")],
                       quotes=[QuoteProposal(guideline_id="g1", quoted_text="five words are needed here")])
    report = assemble_report(opinion=opinion, outcome=None, failure=Reason.LOCK_FAILED,
                             fallback_current=["zorvane"], sources=sources.infos(), steps=[],
                             scripted=False, run_started=NOW, now=NOW)
    assert report.checks.released == []
    assert [i.as_written for i in report.checks.held] == ["brantol"]
    assert {c.reason for i in report.checks.held + report.checks.current_medications for c in i.checks} == {Reason.LOCK_FAILED}
    assert report.quotes[0].check.reason is Reason.LOCK_FAILED and report.quotes[0].quoted_text is None


def test_no_check_outcome_with_an_unusable_failure_reason_still_holds(sources):
    # a reason that needs a template parameter, and one that is not a not-checked reason at all
    for failure in (Reason.DRUG_NOT_IN_SOURCE, Reason.NO_ALLERGY_MATCH):
        report = assemble_report(opinion=_opinion(medication_proposals=[_p("brantol")]), outcome=None,
                                 failure=failure, fallback_current=[], sources=sources.infos(), steps=[],
                                 scripted=False, run_started=NOW, now=NOW)
        assert report.checks.released == []
        assert all(c.outcome is Outcome.NOT_CHECKED for i in report.checks.held for c in i.checks)


def test_no_check_outcome_covers_gap_quotes_too(sources):
    from app.models.schemas import ConflictType, PossibleGap, Severity
    gap = PossibleGap(gap_type=ConflictType.OMISSION if hasattr(ConflictType, "OMISSION") else list(ConflictType)[0],
                      severity=Severity.MODERATE if hasattr(Severity, "MODERATE") else list(Severity)[0],
                      quote=QuoteProposal(guideline_id="g2", quoted_text="a gap quote with enough words"))
    opinion = _opinion(quotes=[QuoteProposal(guideline_id="g1", quoted_text="a first quote with enough words")],
                       possible_gaps=[gap])
    report = assemble_report(opinion=opinion, outcome=None, failure=None, fallback_current=[],
                             sources=sources.infos(), steps=[], scripted=False, run_started=NOW, now=NOW)
    assert [(q.quote_id, q.origin, q.cited_id_as_written) for q in report.quotes] == [
        ("q1", "synthesis", "g1"), ("q2", "gap", "g2")]
    assert {q.check.reason for q in report.quotes} == {Reason.LOCK_FAILED}


def test_every_section_is_present_when_there_is_nothing_to_show(sources):
    report = assemble_report(opinion=_opinion(), outcome=_empty_outcome(), failure=None, fallback_current=[],
                             sources=sources.infos(), steps=[], scripted=True, run_started=NOW, now=NOW)
    c = report.checks
    assert (c.held, c.released, c.current_medications, c.mentions, report.quotes) == ([], [], [], [], [])
    assert c.heading == CHECKS_HEADING and c.released_footnote == RELEASED_FOOTNOTE
    assert c.not_checked_by_this_system == NOT_CHECKED_BY_THIS_SYSTEM
    assert c.scan_note == SCAN_NOT_INSTALLED_NOTE          # _empty_outcome has scan_vocabulary_size == 0
    assert report.opinion.heading == OPINION_HEADING and report.scripted_note == SCRIPTED_NOTE
    assert report.generated_at == NOW


async def test_a_working_scan_has_no_scan_note_and_no_scripted_note(sources):
    report = _assemble(await run_checks(req(), sources, now=NOW), sources)
    assert report.checks.scan_note is None and report.scripted_note is None


async def test_held_items_list_flagged_before_not_checked(sources):
    outcome = await run_checks(req(proposals=[_p("nembrocin"), _p("quellimab")]), sources, now=NOW)
    report = _assemble(outcome, sources)
    assert [i.as_written for i in report.checks.held] == ["quellimab", "nembrocin"]


async def test_unmatched_quote_text_never_leaves_the_opinion_section(sources):
    good = QuoteProposal(guideline_id="g1", quoted_text="Target BP <130/80 for most adults.")
    bad = QuoteProposal(guideline_id="g1", quoted_text="Everyone must take a statin every single day")
    outcome = await run_checks(req(quotes=[("synthesis", good), ("synthesis", bad)]), sources, now=NOW)
    # even if the text were put back on the flagged quote, the assembler drops it
    tampered = outcome.model_copy(update={"quotes": [
        outcome.quotes[0], outcome.quotes[1].model_copy(update={"quoted_text": bad.quoted_text})]})
    report = _assemble(tampered, sources, opinion=_opinion(quotes=[good, bad]))
    clear, flagged = report.quotes
    assert clear.check.outcome is Outcome.CLEAR and clear.quoted_text == good.quoted_text
    assert flagged.check.outcome is Outcome.FLAGGED and flagged.quoted_text is None
    outside = report.checks.model_dump_json() + "".join(q.model_dump_json() for q in report.quotes)
    assert bad.quoted_text not in outside
    assert bad in report.opinion.quotes


async def test_a_clear_quote_with_an_invalid_receipt_loses_its_text(sources):
    good = QuoteProposal(guideline_id="g1", quoted_text="Target BP <130/80 for most adults.")
    outcome = await run_checks(req(quotes=[("synthesis", good)]), sources, now=NOW)
    q = outcome.quotes[0]
    hurt = q.check.model_copy(update={"receipts": [q.check.receipts[0].model_copy(update={"digest": "x"})]})
    tampered = outcome.model_copy(update={"quotes": [q.model_copy(update={"check": hurt})]})
    report = _assemble(tampered, sources)
    assert report.quotes[0].check.reason is Reason.NO_VALID_RECEIPT
    assert report.quotes[0].quoted_text is None


def test_incomplete_opinion_is_marked_by_code(sources):
    report = _assemble(_empty_outcome(), sources, opinion=_opinion(may_be_incomplete=True))
    assert report.opinion.may_be_incomplete is True
    assert report.opinion.incomplete_note == INCOMPLETE_NOTE
    assert _assemble(_empty_outcome(), sources).opinion.incomplete_note is None


def test_pipeline_notes_come_from_the_fixed_table(sources):
    steps = [
        AgentStep(step_id="s1", step_name="Parse", status=AgentStepStatus.COMPLETED),
        AgentStep(step_id="s2", step_name="Reason", status=AgentStepStatus.FAILED,
                  error="ValueError: <model text>", timed_out=False),
        AgentStep(step_id="s3", step_name="Check", status=AgentStepStatus.FAILED,
                  error="TimeoutError: <more model text>", timed_out=True),
        AgentStep(step_id="s4", step_name="Synth", status=AgentStepStatus.SKIPPED),
    ]
    report = _assemble(_empty_outcome(), sources, steps=steps)
    assert [(p.step_id, p.status, p.note) for p in report.pipeline] == [
        ("s1", AgentStepStatus.COMPLETED, "ok"), ("s2", AgentStepStatus.FAILED, "failed"),
        ("s3", AgentStepStatus.FAILED, "timed out"), ("s4", AgentStepStatus.SKIPPED, "skipped")]
    dumped = report.model_dump_json()
    assert "model text" not in dumped and "Error" not in dumped


def test_collect_model_text_gathers_every_string_under_the_opinion():
    from app.agent.assembler import collect_model_text
    from app.models.schemas import DiagnosisCandidate
    text = collect_model_text(_opinion(
        patient_summary="alpha", guideline_recommendations=["beta"],
        differential_diagnosis=[DiagnosisCandidate(diagnosis="gamma", likelihood="high", reasoning="delta")],
        medication_proposals=[_p("epsilon")]))
    for word in ("alpha", "beta", "gamma", "delta", "epsilon"):
        assert word in text


def test_opinion_from_reasoning_uses_the_profile_and_workup():
    from app.agent.assembler import opinion_from_reasoning
    from app.models.schemas import ClinicalReasoningResult, PatientProfile, RecommendedAction, Severity
    step = RecommendedAction(action="order an ECG", priority=list(Severity)[0])
    result = ClinicalReasoningResult(recommended_workup=[step], medication_proposals=[_p("brantol")])
    op = opinion_from_reasoning(result, PatientProfile(chief_complaint="chest pain"), [], True)
    assert (op.origin, op.patient_summary, op.suggested_next_steps, op.quotes) == (
        "reasoning", "chest pain", [step], [])
    assert op.may_be_incomplete is True and op.medication_proposals == result.medication_proposals

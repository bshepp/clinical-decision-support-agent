"""The lock pass: which drugs are checked, and what the locks say about each."""
from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from app.agent.checks import render_checks_for_model, run_checks
from app.config import settings
from app.interlock.types import LockKind, Outcome, Provenance, Reason
from app.models.report import ItemGroup
from app.models.schemas import QuoteProposal
from tests.interlock.conftest import NOW, SpyDirectory, _item, _p, _result, req


def _raises(error: Exception):
    def _fn(*args, **kwargs):
        raise error
    return _fn


async def test_scan_adds_a_medication_the_model_left_out(sources):
    out = await run_checks(req(), sources, now=NOW)
    current = {i.as_written.lower(): i for i in out.items if i.group is ItemGroup.CURRENT_MEDICATION}
    assert set(current) == {"zorvane", "calder sodium"}
    assert current["calder sodium"].provenance == [Provenance.TEXT_SCAN]
    assert set(current["zorvane"].provenance) == {Provenance.MODEL_EXTRACTED, Provenance.TEXT_SCAN}
    assert _result(current["zorvane"], LockKind.INTERACTION).outcome is Outcome.FLAGGED


async def test_a_clean_proposal_gets_two_clear_results_with_receipts(sources):
    out = await run_checks(req(), sources, now=NOW)
    brantol = _item(out, "brantol")
    assert [r.outcome for r in brantol.results] == [Outcome.CLEAR, Outcome.CLEAR]
    assert all(r.receipts for r in brantol.results)
    assert _result(brantol, LockKind.ALLERGY).reason is Reason.NO_KNOWN_DRUG_ALLERGIES
    assert brantol.group is ItemGroup.PROPOSAL and brantol.provenance == [Provenance.PROPOSAL]
    assert brantol.normalised_names == ["brantol"]


async def test_a_drug_only_mentioned_in_model_text_is_checked(sources):
    out = await run_checks(req(model_text="Avoid quellimab in this patient."), sources, now=NOW)
    q = _item(out, "quellimab")
    assert q.group is ItemGroup.MENTION
    assert _result(q, LockKind.INTERACTION).outcome is Outcome.FLAGGED


async def test_a_mention_of_a_drug_already_in_the_list_adds_no_item(sources):
    out = await run_checks(req(model_text="Brantol and zorvane again."), sources, now=NOW)
    assert [i for i in out.items if i.group is ItemGroup.MENTION] == []


async def test_a_stop_proposal_removes_nothing(sources):
    out = await run_checks(req(proposals=[_p("zorvane", "stop")]), sources, now=NOW)
    assert [i.group for i in out.items if i.as_written.lower() == "zorvane"] == [ItemGroup.CURRENT_MEDICATION]


async def test_same_drug_under_two_names_is_not_compared_with_itself(sources):   # Review Focus 2
    out = await run_checks(req(patient_text="On Zorvex. NKDA.", extracted_medications=["Zorvex"],
                               proposals=[_p("zorvane", "continue")]), sources, now=NOW)
    assert {(i.group, i.as_written) for i in out.items} == {
        (ItemGroup.CURRENT_MEDICATION, "Zorvex"), (ItemGroup.PROPOSAL, "zorvane")}
    assert all(_result(i, LockKind.INTERACTION).reason is Reason.NOTHING_TO_COMPARE for i in out.items)


async def test_names_are_distinct_by_stripped_casefolded_text(sources):
    out = await run_checks(req(extracted_medications=["Zorvane", " zorvane "], proposals=[]), sources, now=NOW)
    zorvane = [i for i in out.items if i.normalised_names == ["zorvane"]]
    assert [i.as_written for i in zorvane] == ["Zorvane"]


async def test_listed_allergy_beats_nkda_in_the_same_note(sources):              # Review Focus 4
    out = await run_checks(req(patient_text="On zorvane. NKDA. Allergic to tessaline.",
                               proposals=[_p("tessaline", "start")]), sources, now=NOW)
    proposal = _item(out, "tessaline", ItemGroup.PROPOSAL)
    assert _result(proposal, LockKind.ALLERGY).outcome is Outcome.FLAGGED
    assert out.allergies_as_written == ["tessaline"]
    # the scan also finds "tessaline" in the note, so it is in the comparison list too:
    assert _item(out, "tessaline", ItemGroup.CURRENT_MEDICATION).provenance == [Provenance.TEXT_SCAN]


async def test_turned_off_makes_no_lookups(sources):
    spy = SpyDirectory(sources.directory)
    out = await run_checks(req(drug_check_enabled=False), replace(sources, directory=spy), now=NOW)
    assert spy.calls == 0
    assert out.items
    assert all(r.reason is Reason.TURNED_OFF for i in out.items for r in i.results)
    assert all(len(i.results) == 2 for i in out.items)


async def test_a_lock_that_raises_becomes_lock_failed(sources, monkeypatch):
    monkeypatch.setattr("app.agent.checks.interaction_lock", _raises(RuntimeError("boom")))
    out = await run_checks(req(), sources, now=NOW)
    assert all(_result(i, LockKind.INTERACTION).reason is Reason.LOCK_FAILED for i in out.items)
    assert _result(_item(out, "brantol"), LockKind.ALLERGY).outcome is Outcome.CLEAR


async def test_an_allergy_lock_that_raises_becomes_lock_failed(sources, monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr("app.agent.checks.allergy_lock", boom)
    out = await run_checks(req(), sources, now=NOW)
    assert all(_result(i, LockKind.ALLERGY).reason is Reason.LOCK_FAILED for i in out.items)


async def test_a_directory_that_times_out_leaves_the_names_unchecked(sources, monkeypatch):
    class Sleepy(SpyDirectory):
        async def resolve(self, name):
            await asyncio.sleep(5)

    monkeypatch.setattr(settings, "source_timeout_seconds", 0.05)
    out = await run_checks(req(), replace(sources, directory=Sleepy(sources.directory)), now=NOW)
    assert out.items
    for item in out.items:
        assert item.normalised_names == []
        assert _result(item, LockKind.INTERACTION).reason is Reason.SOURCE_ERROR
        assert _result(item, LockKind.ALLERGY).outcome is Outcome.NOT_CHECKED


async def test_quote_reasons_follow_the_request_flags(sources):
    quote = ("synthesis", QuoteProposal(guideline_id="g1", quoted_text="Target BP <130/80 for most adults."))
    for over, reason in [({}, Reason.QUOTE_MATCHES), ({"retrieval_ok": False}, Reason.RETRIEVAL_FAILED),
                         ({"guidelines_enabled": False}, Reason.TURNED_OFF)]:
        out = await run_checks(req(quotes=[quote], **over), sources, now=NOW)
        assert out.quotes[0].check.reason is reason


async def test_quote_text_and_title_are_set_only_from_trusted_sides(sources):
    good = QuoteProposal(guideline_id="g1", quoted_text="Target BP <130/80 for most adults.")
    bad = QuoteProposal(guideline_id="g1", quoted_text="Everyone must take a statin every single day")
    out = await run_checks(req(quotes=[("synthesis", good), ("gap", bad)]), sources, now=NOW)
    first, second = out.quotes
    assert (first.quote_id, first.origin, first.cited_id_as_written) == ("q1", "synthesis", "g1")
    assert first.check.outcome is Outcome.CLEAR and first.quoted_text == good.quoted_text
    assert first.entry_title == "Fixture Guideline"
    assert (second.quote_id, second.origin) == ("q2", "gap")
    assert second.check.outcome is Outcome.FLAGGED and second.quoted_text is None
    assert second.entry_title == "Fixture Guideline"


async def test_a_corpus_that_fails_leaves_the_title_empty_without_raising(sources):
    class Broken:
        info = sources.corpus.info

        def get(self, entry_id):
            raise RuntimeError("boom")

    quote = ("synthesis", QuoteProposal(guideline_id="g1", quoted_text="Target BP <130/80 for most adults."))
    out = await run_checks(req(quotes=[quote]), replace(sources, corpus=Broken()), now=NOW)
    assert out.quotes[0].entry_title is None
    assert out.quotes[0].check.outcome is Outcome.NOT_CHECKED
    assert out.quotes[0].quoted_text is None


async def test_scan_facts_are_carried_into_the_outcome(sources):
    out = await run_checks(req(), sources, now=NOW)
    assert out.scan_vocabulary_size == sources.scanner.vocabulary_size > 0
    assert out.scan_ignores == sources.scanner.ignored


def test_text_for_the_model_never_says_clear_when_nothing_ran():
    assert render_checks_for_model(None) == "Source checks did not run. Treat every medication as not checked."


async def test_render_lists_each_item_with_its_outcome_label(sources):
    text = render_checks_for_model(await run_checks(req(), sources, now=NOW))
    assert "brantol: CLEAR" in text
    assert "zorvane: FLAGGED" in text

    off = await run_checks(req(drug_check_enabled=False), sources, now=NOW)
    lines = render_checks_for_model(off).splitlines()
    assert lines
    assert all("NOT CHECKED" in line for line in lines)
    assert "CLEAR" not in "\n".join(lines)


async def test_render_never_prints_the_written_name(sources):
    out = await run_checks(req(extracted_medications=["ZORVEX"], proposals=[_p("Unknownium")]),
                           sources, now=NOW)
    text = render_checks_for_model(out)
    assert "ZORVEX" not in text and "Unknownium" not in text
    assert "unrecognised name: NOT CHECKED" in text


async def test_proposals_merge_on_the_name_only_never_on_keys(sources):
    out = await run_checks(req(proposals=[_p("zorvane"), _p("Zorvex"), _p(" ZORVANE ")]), sources, now=NOW)
    proposals = [i for i in out.items if i.group is ItemGroup.PROPOSAL]
    assert [i.as_written for i in proposals] == ["zorvane", "Zorvex"]
    assert [i.keys for i in proposals] == [["k1"], ["k1"]]


async def test_every_checked_result_names_the_item_keys_as_its_subject(sources):
    out = await run_checks(req(proposals=[_p("Duobrant")]), sources, now=NOW)
    item = _item(out, "Duobrant")
    assert item.keys == ["k3", "k4"]
    assert all(r.receipts and all(x.subject == ("k3", "k4") for x in r.receipts) for r in item.results
               if r.outcome is not Outcome.NOT_CHECKED)

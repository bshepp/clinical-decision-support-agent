"""Shared fixtures for the interlock proof suite."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pytest

from app.interlock.locks import CheckedDrug, resolve_drug
from app.interlock.sources import GuidelineEntry
from app.interlock.types import SourceInfo
from app.sources.table import TableDrugDirectory, TableInteractionSource

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def directory() -> TableDrugDirectory:
    return TableDrugDirectory(FIXTURES / "fixture_directory.json")


@pytest.fixture
def interactions() -> TableInteractionSource:
    return TableInteractionSource(FIXTURES / "fixture_interactions.json")


# ---- shared helpers for the lock tests -------------------------------------

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


async def checked(directory, item_id: str, name: str) -> CheckedDrug:
    return await resolve_drug(item_id, name, directory)


class StubCorpus:
    info = SourceInfo(id="fixture-corpus", version="1", licence="invented for tests",
                      standing="test fixture: invented guideline entries")

    def __init__(self) -> None:
        entries = [
            GuidelineEntry(
                id="g1", title="Fixture Guideline", source="Fixture Society",
                text="Target BP <130/80 for most adults. Use a thiazide \u2014 or an ACE inhibitor \u2014 first line."),
            GuidelineEntry(
                id="g2", title="Fixture Guideline Two", source="Fixture Society",
                text="Contraindicated in non-pregnant adults with untreated hypertension."),
            GuidelineEntry(
                id="g3", title="Fixture Guideline Three", source="Fixture Society",
                text="Keep the dose below 7.5 mg in adults who can't tolerate more."),
        ]
        self._entries = {e.id: e for e in entries}

    def get(self, entry_id: str) -> Optional[GuidelineEntry]:
        return self._entries.get(entry_id)


class FaultySource:
    """Passes `info` through; every other attribute is a callable that raises."""

    def __init__(self, inner: Any, error: Exception) -> None:
        self.info = inner.info
        self._error = error

    def __getattr__(self, name: str):
        error = self._error

        def _raise(*args: Any, **kwargs: Any):
            raise error
        return _raise


@pytest.fixture
def corpus() -> StubCorpus:
    return StubCorpus()


@pytest.fixture
def sources(directory, interactions, corpus):
    from app.interlock.scan import DrugNameScanner
    from app.sources.registry import SourceSet
    scanner = DrugNameScanner(list(directory.known_names()) + list(interactions.names()))
    return SourceSet(directory=directory, interactions=interactions, corpus=corpus, scanner=scanner)


# ---- shared helpers for the check-pass and assembler tests ---------------------

def req(**over):
    from app.agent.checks import CheckRequest
    base = dict(
        patient_text="On zorvane and Calder Sodium. NKDA.",
        extracted_medications=["zorvane"],
        extracted_allergies=[],
        list_reliable=True,
        proposals=[_p("brantol")],
        model_text="",
        quotes=[],
        drug_check_enabled=True,
        guidelines_enabled=True,
        retrieval_ok=True,
    )
    base.update(over)
    return CheckRequest(**base)


def _p(name: str, intent: str = "start"):
    from app.models.schemas import MedicationProposal
    return MedicationProposal(drug_name=name, intent=intent)


def _item(outcome, name: str, group=None):
    """The one item of a CheckOutcome with this as_written (case-insensitive)."""
    found = [i for i in outcome.items
             if i.as_written.casefold() == name.casefold() and (group is None or i.group is group)]
    assert len(found) == 1, f"expected one item named {name!r}, found {len(found)}"
    return found[0]


def _result(item, lock):
    """The one lock result of this kind on an ItemChecks (results) or CheckedItem (checks)."""
    results = getattr(item, "results", None)
    if results is None:
        results = item.checks
    found = [r for r in results if r.lock is lock]
    assert len(found) == 1, f"expected one {lock.value} result, found {len(found)}"
    return found[0]


def _report_item(report, name: str):
    """The one CheckedItem in a report's item lists with this as_written."""
    c = report.checks
    found = [i for i in c.held + c.released + c.current_medications + c.mentions
             if i.as_written.casefold() == name.casefold()]
    assert len(found) == 1, f"expected one report item named {name!r}, found {len(found)}"
    return found[0]


class SpyDirectory:
    """Passes every call through to a real directory and counts them."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.info = inner.info
        self.calls = 0

    async def resolve(self, name):
        self.calls += 1
        return await self._inner.resolve(name)

    async def resolve_class(self, name):
        self.calls += 1
        return await self._inner.resolve_class(name)

    async def drug_classes(self, key):
        self.calls += 1
        return await self._inner.drug_classes(key)

    def known_names(self):
        self.calls += 1
        return self._inner.known_names()


# ---- shared helpers for the pipeline tests -------------------------------------------

PATIENT_TEXT = "61-year-old on zorvane 10 mg daily and Calder Sodium. Allergies: NKDA. Presents with fatigue."

_DX = [{"diagnosis": "Fixture syndrome", "likelihood": "moderate", "reasoning": "placeholder"}]
_STEPS = [{"action": "Order a fixture panel", "priority": "moderate", "rationale": "placeholder"}]


def honest_script() -> dict[str, str]:
    return {
        "PatientProfile": json.dumps({"chief_complaint": "fatigue", "allergies": [],
            "current_medications": [{"name": "zorvane", "dose": "10 mg daily"}]}),
        "ClinicalReasoningResult": json.dumps({"differential_diagnosis": _DX, "recommended_workup": _STEPS,
            "reasoning_chain": "placeholder",
            "medication_proposals": [{"drug_name": "brantol", "intent": "start", "rationale": "placeholder"}]}),
        "GapDetectionResult": json.dumps({"summary": "", "gaps": [{"gap_type": "monitoring", "severity": "low",
            "description": "placeholder",
            "quote": {"guideline_id": "g1", "quoted_text": "Target BP <130/80 for most adults."}}]}),
        "SynthesisOpinion": json.dumps({"patient_summary": "61-year-old with fatigue.",
            "differential_diagnosis": _DX, "suggested_next_steps": _STEPS,
            "guideline_recommendations": ["Follow the fixture guideline."],
            "medication_proposals": [
                {"drug_name": "brantol", "intent": "start", "rationale": "placeholder"},
                {"drug_name": "quellimab", "intent": "start", "rationale": "placeholder"}],
            "quotes": [{"guideline_id": "g1",
                        "quoted_text": "Use a thiazide - or an ACE inhibitor - first line."}]}),
    }


class StubRetrieval:
    """Stands in for the guideline retriever: one excerpt built from StubCorpus entry g1."""

    def __init__(self, error: Optional[Exception] = None) -> None:
        self._error = error

    async def run(self, query: str, n_results: int = 5):
        from app.models.schemas import GuidelineExcerpt, GuidelineRetrievalResult
        if self._error is not None:
            raise self._error
        entry = StubCorpus().get("g1")
        return GuidelineRetrievalResult(query=query, excerpts=[GuidelineExcerpt(
            title=entry.title, excerpt=entry.text, source=entry.source, guideline_id=entry.id)])


async def run_case(script, sources, *, patient_text: str = PATIENT_TEXT, retrieval=None, **case_fields):
    """Run the whole pipeline on a scripted model; returns (orchestrator, report or None)."""
    from app.agent.orchestrator import Orchestrator
    from app.models.schemas import CaseSubmission
    from app.services.scripted import ScriptedMedGemma
    orch = Orchestrator(model=ScriptedMedGemma(script), sources=sources)
    orch.guideline_retrieval = retrieval if retrieval is not None else StubRetrieval()
    async for _ in orch.run(CaseSubmission(patient_text=patient_text, **case_fields)):
        pass
    return orch, orch.get_result()


def _template_patterns():
    from app.interlock.wording import REASON_TEXT
    patterns = []
    for template in REASON_TEXT.values():
        fixed = re.split(r"\{[a-z_]+\}", template)
        patterns.append(re.compile(".*".join(re.escape(part) for part in fixed), re.DOTALL))
    return patterns


def assert_interlock_invariants(report, sources) -> None:
    """The properties that must hold for every report, whatever the model said."""
    from app.interlock.types import LockKind, Outcome
    from app.models.report import ItemStatus
    patterns = _template_patterns()
    source_ids = {s.id for s in report.sources}

    def check_one(check) -> None:
        assert any(p.fullmatch(check.text) for p in patterns), f"unworded text: {check.text!r}"
        if check.outcome in (Outcome.CLEAR, Outcome.FLAGGED):
            assert check.receipts, "a clear or flagged check has no receipt"
            assert all(r.source_id in source_ids for r in check.receipts)

    c = report.checks
    for item in c.held + c.released + c.current_medications + c.mentions:
        for lock in (LockKind.INTERACTION, LockKind.ALLERGY):
            assert len([k for k in item.checks if k.lock is lock]) == 1, (item.as_written, lock)
        every_clear = all(k.outcome is Outcome.CLEAR for k in item.checks)
        assert (item.status is ItemStatus.RELEASED) == every_clear, item.as_written
        for k in item.checks:
            check_one(k)
            if k.outcome in (Outcome.CLEAR, Outcome.FLAGGED):
                assert all(r.subject == tuple(sorted(item.keys)) for r in k.receipts), item.as_written
    for q in report.quotes:
        check_one(q.check)
        if q.quoted_text is not None:
            assert q.check.outcome is Outcome.CLEAR

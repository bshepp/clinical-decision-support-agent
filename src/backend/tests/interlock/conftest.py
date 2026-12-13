"""Shared fixtures for the interlock proof suite."""
from __future__ import annotations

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

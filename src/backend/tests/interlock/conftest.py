"""Shared fixtures for the interlock proof suite."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.sources.table import TableDrugDirectory, TableInteractionSource

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def directory() -> TableDrugDirectory:
    return TableDrugDirectory(FIXTURES / "fixture_directory.json")


@pytest.fixture
def interactions() -> TableInteractionSource:
    return TableInteractionSource(FIXTURES / "fixture_interactions.json")


# ---- shared helpers for the lock tests -------------------------------------
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Optional  # noqa: E402

from app.interlock.sources import GuidelineEntry  # noqa: E402
from app.interlock.types import SourceInfo  # noqa: E402

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


async def checked(directory, item_id: str, name: str):
    from app.interlock.locks import resolve_drug
    return await resolve_drug(item_id, name, directory)


class StubCorpus:
    info = SourceInfo(id="fixture-corpus", version="1", licence="invented for tests",
                      standing="test fixture: one invented guideline entry")

    def __init__(self) -> None:
        self._entry = GuidelineEntry(
            id="g1", title="Fixture Guideline", source="Fixture Society",
            text="Target BP <130/80 for most adults. Use a thiazide — or an ACE inhibitor — first line.",
        )

    def get(self, entry_id: str) -> Optional[GuidelineEntry]:
        return self._entry if entry_id == self._entry.id else None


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

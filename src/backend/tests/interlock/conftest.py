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

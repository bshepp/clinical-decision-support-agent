"""Test isolation: no test reads the installed sources or reaches the network by default."""
from __future__ import annotations

import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def _empty_sources_dir(tmp_path, monkeypatch):
    """Point the sources folder at an empty one and keep RxNav offline. A test that needs
    sources builds or passes its own."""
    empty = tmp_path / "no-sources"
    empty.mkdir()
    monkeypatch.setattr(settings, "sources_dir", str(empty))
    monkeypatch.setattr(settings, "sources_offline", True)

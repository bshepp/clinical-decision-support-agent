"""
How long the in-memory case store keeps a case.

In privacy mode a case is dropped once it is older than case_ttl_seconds. A run that
outlives that limit must not put its case back when it finishes.
"""
import asyncio
import gc
from types import SimpleNamespace

import pytest

from app.api import cases
from app.config import settings
from app.models.schemas import CaseSubmission


class SlowOrchestrator:
    """Creates its state at once, then runs until it is released."""

    def __init__(self, case_id: str):
        self._id = case_id
        self.state = None
        self.release = asyncio.Event()
        self.finished = False

    async def run(self, case):
        self.state = SimpleNamespace(case_id=self._id)
        yield "started"
        await self.release.wait()
        self.finished = True


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(cases, "_cases", {})
    monkeypatch.setattr(cases, "_case_timestamps", {})
    monkeypatch.setattr(settings, "privacy_mode", True)
    return cases


async def _submit(monkeypatch, orchestrator):
    monkeypatch.setattr(cases.runtime, "build_orchestrator", lambda case: orchestrator)
    return await cases.submit_case(CaseSubmission(patient_text="A synthetic patient case."))


async def test_an_expired_case_does_not_come_back_when_its_run_finishes(store, monkeypatch):
    slow = SlowOrchestrator("slow")
    await _submit(monkeypatch, slow)
    store._case_timestamps["slow"] -= settings.case_ttl_seconds + 1

    other = SlowOrchestrator("other")
    await _submit(monkeypatch, other)       # a later submission evicts the expired case
    assert "slow" not in store._cases

    slow.release.set()
    await asyncio.sleep(0.05)
    assert slow.finished
    assert "slow" not in store._cases
    other.release.set()


async def test_every_stored_case_has_a_timestamp(store, monkeypatch):
    done = SlowOrchestrator("done")
    done.release.set()
    await _submit(monkeypatch, done)
    await asyncio.sleep(0.05)
    assert set(store._cases) == set(store._case_timestamps) == {"done"}


async def test_the_running_task_is_referenced_until_it_finishes(store, monkeypatch):
    # The event loop keeps only weak references to tasks, so an unreferenced one can be
    # garbage-collected before it is done.
    slow = SlowOrchestrator("slow")
    await _submit(monkeypatch, slow)
    gc.collect()
    assert len(store._running) == 1
    slow.release.set()
    await asyncio.sleep(0.05)
    assert slow.finished
    assert not store._running

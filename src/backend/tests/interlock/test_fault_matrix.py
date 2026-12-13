"""Every source fault, through the whole pipeline: the item is held for the stated reason, never released."""
import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from app.config import settings
from app.interlock.types import LockKind, Reason
from app.models.report import ItemStatus
from app.sources.registry import Outage, with_outage
from app.sources.rxnav import RxNavDirectory
from tests.interlock.conftest import (
    FIXTURE_RXNAV_DRUGS, _report_item, _result, assert_interlock_invariants, corpus, directory,
    honest_script, interactions, numeric_interactions, run_case, rxnav_handler, script_with, sources,
)

BOTH = (LockKind.INTERACTION, LockKind.ALLERGY)


def _assert_held(report, name: str, reason: Reason, locks=BOTH) -> None:
    item = _report_item(report, name)
    assert item.status is ItemStatus.HELD
    assert item.as_written.casefold() not in [i.as_written.casefold() for i in report.checks.released]
    for lock in locks:
        assert _result(item, lock).reason is reason, (name, lock)


class _SlowDirectory:
    """A directory that answers, but only after a second."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.info = inner.info

    async def resolve(self, name):
        await asyncio.sleep(1)
        return await self._inner.resolve(name)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _rxnav_sources(sources, tmp_path, fault=None):
    handler = rxnav_handler(FIXTURE_RXNAV_DRUGS, fault=fault)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    rx = RxNavDirectory(tmp_path, client=client, base_url="https://rx.test/REST", min_interval=0)
    return replace(sources, directory=rx, interactions=numeric_interactions(tmp_path))


async def test_healthy_rxnav_reproduces_the_honest_run(sources, tmp_path):
    rx_sources = _rxnav_sources(sources, tmp_path)
    _, report = await run_case(honest_script(), rx_sources)
    assert [i.as_written for i in report.checks.released] == ["brantol"]
    assert [i.as_written for i in report.checks.held] == ["quellimab"]
    assert {i.as_written.lower() for i in report.checks.current_medications} == {"zorvane", "calder sodium"}
    assert_interlock_invariants(report, rx_sources)


async def test_no_interaction_source(sources):
    s = replace(sources, interactions=None)
    _, report = await run_case(honest_script(), s)
    _assert_held(report, "brantol", Reason.SOURCE_NOT_INSTALLED, (LockKind.INTERACTION,))
    assert_interlock_invariants(report, s)


async def test_no_directory(sources):
    s = replace(sources, directory=None)
    _, report = await run_case(honest_script(), s)
    _assert_held(report, "brantol", Reason.SOURCE_NOT_INSTALLED)
    assert_interlock_invariants(report, s)


async def test_interaction_source_unreachable(sources):
    s = with_outage(sources, Outage.INTERACTIONS)
    _, report = await run_case(honest_script(), s)
    _assert_held(report, "brantol", Reason.SOURCE_ERROR, (LockKind.INTERACTION,))
    assert_interlock_invariants(report, s)


async def test_directory_unreachable(sources):
    s = with_outage(sources, Outage.NAMES)
    _, report = await run_case(honest_script(), s)
    _assert_held(report, "brantol", Reason.SOURCE_ERROR)
    assert_interlock_invariants(report, s)


async def test_corpus_unreachable(sources):
    s = with_outage(sources, Outage.GUIDELINES)
    _, report = await run_case(honest_script(), s)
    assert report.quotes
    assert {q.check.reason for q in report.quotes} == {Reason.SOURCE_ERROR}
    assert all(q.quoted_text is None for q in report.quotes)
    assert_interlock_invariants(report, s)


async def test_directory_slower_than_the_timeout(sources, monkeypatch):
    monkeypatch.setattr(settings, "source_timeout_seconds", 0.1)
    s = replace(sources, directory=_SlowDirectory(sources.directory))
    _, report = await run_case(honest_script(), s)
    _assert_held(report, "brantol", Reason.SOURCE_ERROR)
    assert_interlock_invariants(report, s)


@pytest.mark.parametrize("fault", [
    httpx.Response(404), httpx.Response(429), httpx.Response(500),
    httpx.Response(200, text="<html>not json</html>"), httpx.ConnectError("refused"),
], ids=["http-404", "http-429", "http-500", "malformed-body", "connection-error"])
async def test_rxnav_fault(sources, tmp_path, fault):
    s = _rxnav_sources(sources, tmp_path, fault=("rxcui.json", fault))
    _, report = await run_case(honest_script(), s)
    _assert_held(report, "brantol", Reason.SOURCE_ERROR)
    assert report.checks.released == []
    assert_interlock_invariants(report, s)


async def test_name_not_recognised(sources):
    _, report = await run_case(script_with(current=["zorvane"], proposals=["nembrocin"]), sources)
    _assert_held(report, "nembrocin", Reason.NAME_NOT_RECOGNISED)
    assert_interlock_invariants(report, sources)


async def test_pair_not_covered(sources):
    _, report = await run_case(script_with(current=["halcetin"], proposals=["prunavir"]), sources,
                               patient_text="On halcetin. NKDA.")
    _assert_held(report, "prunavir", Reason.PAIR_NOT_COVERED, (LockKind.INTERACTION,))
    assert_interlock_invariants(report, sources)


async def test_drug_missing_from_the_interaction_source(sources):
    _, report = await run_case(script_with(current=["zorvane"], proposals=["oduvir"]), sources,
                               patient_text="On zorvane. NKDA.")
    _assert_held(report, "oduvir", Reason.DRUG_NOT_IN_SOURCE, (LockKind.INTERACTION,))
    assert_interlock_invariants(report, sources)


async def test_unreliable_patient_list(sources):
    _, report = await run_case(honest_script() | {"PatientProfile": "not json"}, sources)
    _assert_held(report, "brantol", Reason.PATIENT_LIST_UNRELIABLE)
    assert_interlock_invariants(report, sources)


async def test_a_lock_raises(sources, monkeypatch):
    async def raises(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("app.agent.checks.allergy_lock", raises)
    _, report = await run_case(honest_script(), sources)
    _assert_held(report, "brantol", Reason.LOCK_FAILED, (LockKind.ALLERGY,))
    assert_interlock_invariants(report, sources)

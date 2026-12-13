"""The audit's two false clears, pinned: a failed lookup and a one-drug list must never read as a clean check."""
import json

import httpx

from app.interlock.scan import DrugNameScanner
from app.interlock.types import LockKind, Outcome, Reason
from app.models.report import ItemStatus
from app.sources.registry import SourceSet
from app.sources.rxnav import RxNavDirectory
from app.sources.table import TableInteractionSource
from tests.interlock.conftest import (
    StubCorpus, _report_item, _result, corpus, directory, interactions, run_case, script_with, sources,
)


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _write_table(tmp_path, rows) -> TableInteractionSource:
    """A two-drug interaction table: warfarin (home) and aspirin."""
    path = tmp_path / "two_drug_table.json"
    path.write_text(json.dumps({
        "info": {"id": "two-drug-table", "version": "1", "licence": "invented for tests",
                 "standing": "test fixture", "attribution": None},
        "drugs": {"1": {"name": "warfarin", "home": True}, "2": {"name": "aspirin", "home": False}},
        "rows": [{"a": "1", "b": "2", "a_name": a, "b_name": b, "level": level} for a, b, level in rows],
    }), encoding="utf-8")
    return TableInteractionSource(path)


async def test_name_lookup_down_is_not_a_clean_result(tmp_path):
    # The audit's reproduction: warfarin + aspirin with the name service failing.
    directory = RxNavDirectory(tmp_path, client=_client(lambda request: httpx.Response(500)),
                               base_url="https://rx.test/REST", min_interval=0)
    table = _write_table(tmp_path, rows=[("warfarin", "aspirin", "Major")])     # a two-drug test table
    sources = SourceSet(directory=directory, interactions=table, corpus=StubCorpus(),
                        scanner=DrugNameScanner(["warfarin", "aspirin"]))
    _, report = await run_case(script_with(current=["warfarin"], proposals=["aspirin"]), sources,
                               patient_text="On warfarin 5 mg daily. NKDA. New chest pain.")
    assert report.checks.released == []
    assert {c.outcome for i in report.checks.held + report.checks.current_medications for c in i.checks} == {Outcome.NOT_CHECKED}


async def test_one_medication_is_not_reported_as_checked(sources):
    # The second false clear: "fewer than 2 medications" used to read as a clean check.
    _, report = await run_case(script_with(current=[], proposals=["brantol"]), sources,
                               patient_text="No regular medicines. NKDA. Fatigue.")
    brantol = _report_item(report, "brantol")
    assert brantol.status is ItemStatus.HELD
    assert _result(brantol, LockKind.INTERACTION).reason is Reason.NOTHING_TO_COMPARE

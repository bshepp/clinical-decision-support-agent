"""Shared fixtures for the interlock proof suite."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Optional, Sequence

import httpx
import pytest

from app.interlock.locks import CheckedDrug, resolve_drug
from app.interlock.sources import GuidelineEntry
from app.interlock.types import SourceInfo
from app.sources.table import TableDrugDirectory, TableInteractionSource

if TYPE_CHECKING:
    from app.agent.orchestrator import Orchestrator
    from app.models.report import InterlockedReport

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


async def run_case(script, sources, *, patient_text: str = PATIENT_TEXT, retrieval=None,
                   **case_fields) -> tuple[Orchestrator, Optional[InterlockedReport]]:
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
    everything = c.held + c.released + c.current_medications + c.mentions
    for item in everything:
        for k in item.checks:
            if k.lock is LockKind.INTERACTION and k.outcome is Outcome.CLEAR:
                for other in everything:
                    if other is item:
                        continue
                    if set(other.keys) - set(item.keys):
                        assert other.item_id in k.compared_item_ids, (item.as_written, other.as_written)
                    elif not other.keys:
                        assert not other.as_written.strip(), (item.as_written, other.as_written)
    for item in everything:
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


# ---- shared helpers for the proof suite ------------------------------------------------

def walk_strings(obj: Any, path: tuple[str | int, ...] = ()) -> Iterator[tuple[tuple[str | int, ...], str]]:
    """Every string value in a dumped report, with the path of keys and indexes that leads to it."""
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from walk_strings(value, path + (key,))
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            yield from walk_strings(value, path + (index,))


def script_with(current: list[str], proposals: list[str], allergies: Sequence[str] = ()) -> dict[str, str]:
    """The honest script with these parsed medications, parsed allergies and start-proposals
    (in both model steps), and no quotes or gaps."""
    script = honest_script()
    profile = json.loads(script["PatientProfile"])
    profile["current_medications"] = [{"name": n} for n in current]
    profile["allergies"] = list(allergies)
    script["PatientProfile"] = json.dumps(profile)
    wanted = [{"drug_name": n, "intent": "start", "rationale": "placeholder"} for n in proposals]
    reasoning = json.loads(script["ClinicalReasoningResult"])
    reasoning["medication_proposals"] = wanted
    script["ClinicalReasoningResult"] = json.dumps(reasoning)
    script["GapDetectionResult"] = json.dumps({"summary": "", "gaps": []})
    synthesis = json.loads(script["SynthesisOpinion"])
    synthesis["medication_proposals"] = wanted
    synthesis["quotes"] = []
    script["SynthesisOpinion"] = json.dumps(synthesis)
    return script


# RxNav ingredient ids are digits, so the fixture drugs get the ids 1..9 here (k1..k9 in the tables).
FIXTURE_RXNAV_DRUGS: dict[str, list[tuple[str, str]]] = {
    "zorvane": [("1", "zorvane")], "quellimab": [("2", "quellimab")], "brantol": [("3", "brantol")],
    "mivarex": [("4", "mivarex")], "tessaline": [("5", "tessaline")], "oduvir": [("6", "oduvir")],
    "halcetin": [("7", "halcetin")], "prunavir": [("8", "prunavir")],
    "calder sodium": [("9", "calder sodium")],
}


def numeric_interactions(directory_path: Path) -> TableInteractionSource:
    """The fixture interaction table with its keys k1..k9 written as 1..9, to match RxNav ids."""
    text = re.sub(r'"k(\d)"', r'"\1"', (FIXTURES / "fixture_interactions.json").read_text(encoding="utf-8"))
    path = directory_path / "numeric_interactions.json"
    path.write_text(text, encoding="utf-8")
    return TableInteractionSource(path)


def _rxnav_json(body: Any) -> httpx.Response:
    return httpx.Response(200, content=json.dumps(body).encode("utf-8"),
                          headers={"content-type": "application/json"})


def rxnav_handler(drugs: dict[str, list[tuple[str, str]]],
                  fault: Optional[tuple[str, httpx.Response | Exception]] = None):
    """An httpx.MockTransport handler that answers the RxNav endpoints the directory uses, for these
    drugs (name -> [(ingredient id, ingredient name)]), in RxNav's JSON shape. A request whose URL
    contains fault[0] gets the fault instead: an exception is raised, a response is returned."""
    by_id = {pairs[0][0]: pairs for pairs in drugs.values()}
    by_name = {name.casefold(): pairs for name, pairs in drugs.items()}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if fault is not None and fault[0] in url:
            if isinstance(fault[1], Exception):
                raise fault[1]
            return httpx.Response(fault[1].status_code, content=fault[1].content,
                                  headers=fault[1].headers)
        path = request.url.path
        if path.endswith("/rxcui.json"):
            pairs = by_name.get(request.url.params.get("name", "").casefold())
            return _rxnav_json({"idGroup": {"rxnormId": [pairs[0][0]]} if pairs else {}})
        if path.endswith("/related.json"):
            pairs = by_id.get(path.split("/")[-2], [])
            return _rxnav_json({"relatedGroup": {"conceptGroup": [{"tty": "IN", "conceptProperties": [
                {"rxcui": k, "name": n} for k, n in pairs]}]}})
        if path.endswith("/byRxcui.json"):
            key = request.url.params.get("rxcui", "")
            return _rxnav_json({"rxclassDrugInfoList": {"rxclassDrugInfo": [
                {"rxclassMinConceptItem": {"classId": f"CLS{key}", "className": f"Class {key}"}}]}})
        raise AssertionError(f"unrouted request {url}")

    return handler

"""The whole pipeline on a scripted model and the fixture sources: no network, no GPU."""
from fastapi.testclient import TestClient

from app.agent.checks import run_checks
from app.agent.orchestrator import Orchestrator
from app.api import runtime
from app.interlock.types import Outcome, Reason
from app.interlock.wording import SCRIPTED_NOTE
from app.main import app
from app.models.report import ItemStatus
from app.models.schemas import AgentStepStatus
from app.services.scripted import ScriptedMedGemma
from tests.interlock.conftest import (
    PATIENT_TEXT, StubRetrieval, _report_item, assert_interlock_invariants, corpus, directory,
    honest_script, interactions, run_case, sources,
)


def _step(orch, step_id):
    return next(s for s in orch.state.steps if s.step_id == step_id)


def _scripted_orchestrator(script, sources):
    orch = Orchestrator(model=ScriptedMedGemma(script), sources=sources)
    orch.guideline_retrieval = StubRetrieval()
    return orch


def _drain(ws):
    messages = []
    while True:
        message = ws.receive_json()
        messages.append(message)
        if message["type"] in ("complete", "error"):
            return messages


async def test_honest_run(sources):
    orch, report = await run_case(honest_script(), sources)
    assert [s.step_id for s in orch.state.steps] == [
        "parse", "reason", "drugs", "guidelines", "conflicts", "synthesize", "final_checks"]
    assert [i.as_written for i in report.checks.released] == ["brantol"]
    assert [i.as_written for i in report.checks.held] == ["quellimab"]
    assert {i.as_written.lower() for i in report.checks.current_medications} == {"zorvane", "calder sodium"}
    assert [q.check.outcome for q in report.quotes] == [Outcome.CLEAR, Outcome.CLEAR]
    assert report.opinion.origin == "synthesis" and report.scripted_note == SCRIPTED_NOTE
    assert_interlock_invariants(report, sources)


async def test_final_checks_use_the_last_model_output_not_the_first(sources):
    # the reasoning step proposes only brantol; quellimab appears only in synthesis and must be locked
    _, report = await run_case(honest_script(), sources)
    assert _report_item(report, "quellimab").status is ItemStatus.HELD


async def test_report_survives_a_failed_synthesis(sources):
    script = honest_script() | {"SynthesisOpinion": {"raise": "boom"}}
    orch, report = await run_case(script, sources)
    assert _step(orch, "synthesize").status is AgentStepStatus.FAILED
    assert report.opinion.origin == "reasoning"
    assert [i.as_written for i in report.checks.released] == ["brantol"]
    assert_interlock_invariants(report, sources)


async def test_no_report_when_reasoning_fails(sources):
    orch, report = await run_case(honest_script() | {"ClinicalReasoningResult": {"raise": "boom"}}, sources)
    assert report is None
    assert _step(orch, "final_checks").status is AgentStepStatus.SKIPPED


async def test_a_failed_final_check_step_holds_everything(sources, monkeypatch):
    calls = {"n": 0}

    async def second_call_raises(*a, **k):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("boom")
        return await run_checks(*a, **k)

    monkeypatch.setattr("app.agent.orchestrator.run_checks", second_call_raises)
    orch, report = await run_case(honest_script(), sources)
    assert _step(orch, "final_checks").status is AgentStepStatus.FAILED
    assert report.checks.released == []
    assert {c.reason for i in report.checks.held for c in i.checks} == {Reason.LOCK_FAILED}


async def test_the_report_is_built_only_from_the_final_pass(sources, monkeypatch):
    # a run_checks that is called three times in all would show the report reusing an old outcome
    seen = []

    async def spy(request, *a, **k):
        seen.append(request)
        return await run_checks(request, *a, **k)

    monkeypatch.setattr("app.agent.orchestrator.run_checks", spy)
    orch, report = await run_case(honest_script(), sources)
    assert len(seen) == 2
    early, final = seen
    assert {p.drug_name for p in early.proposals} == {"brantol"}
    assert {p.drug_name for p in final.proposals} == {"brantol", "quellimab"}
    assert final.retrieval_ok is True and len(final.quotes) == 2
    assert orch.state.final_checks is not None and orch.state.final_report is report


async def test_parser_fallback_releases_nothing(sources):
    _, report = await run_case(honest_script() | {"PatientProfile": "not json"}, sources)
    assert report.checks.released == []
    reasons = {c.reason for i in report.checks.held for c in i.checks}
    assert Reason.PATIENT_LIST_UNRELIABLE in reasons and Reason.NO_INTERACTION_LISTED not in reasons


async def test_request_switches(sources):
    orch, report = await run_case(honest_script(), sources, include_drug_check=False)
    assert "drugs" not in [s.step_id for s in orch.state.steps]
    assert {c.reason for i in report.checks.held for c in i.checks} == {Reason.TURNED_OFF}
    _, report = await run_case(honest_script(), sources, include_guidelines=False)
    assert report.quotes and all(q.check.reason is Reason.TURNED_OFF for q in report.quotes)


async def test_retrieval_failure_marks_quotes(sources):
    _, report = await run_case(honest_script(), sources, retrieval=StubRetrieval(error=RuntimeError("down")))
    assert report.quotes and all(q.check.reason is Reason.RETRIEVAL_FAILED for q in report.quotes)


async def test_the_gap_and_synthesis_prompts_see_early_check_text(sources):
    orch, _ = await run_case(honest_script(), sources)
    prompts = dict(orch.model.prompts)
    assert "zorvane: FLAGGED" in prompts["GapDetectionResult"]
    assert "zorvane: FLAGGED" in prompts["SynthesisOpinion"]


def test_websocket_sends_the_new_report_even_when_synthesis_fails(sources, monkeypatch):
    script = honest_script() | {"SynthesisOpinion": {"raise": "boom"}}
    monkeypatch.setattr(runtime, "build_orchestrator", lambda case: _scripted_orchestrator(script, sources))
    monkeypatch.setattr(runtime, "needs_warmup", lambda case: False)
    with TestClient(app).websocket_connect("/ws/agent") as ws:
        ws.send_json({"patient_text": PATIENT_TEXT})
        messages = _drain(ws)
    report = next(m["report"] for m in messages if m["type"] == "report")
    assert set(report) == {"checks", "quotes", "opinion", "sources", "pipeline", "scripted_note", "generated_at"}


async def test_the_api_result_carries_the_report_but_not_the_raw_check_outcomes(sources):
    from app.models.state import CaseResult
    orch, report = await run_case(honest_script(), sources)
    assert orch.state.early_checks is not None and orch.state.final_checks is not None   # kept in memory
    dumped = CaseResult(case_id=orch.state.case_id, state=orch.state, report=report).model_dump(mode="json")
    assert dumped["report"]["checks"]["released"][0]["as_written"] == "brantol"
    assert dumped["state"]["final_report"] is not None
    assert "early_checks" not in dumped["state"] and "final_checks" not in dumped["state"]

    def keys(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield k
                yield from keys(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from keys(v)

    assert not {"early_checks", "final_checks"} & set(keys(dumped["state"]))

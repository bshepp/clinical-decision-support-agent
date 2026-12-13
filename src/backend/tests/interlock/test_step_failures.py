"""Every pipeline step failing, alone and in pairs, by raising and by timing out."""
import asyncio
import itertools
import json
import logging

import pytest

from app.agent.assembler import assemble_report as real_assemble_report
from app.agent.checks import run_checks as real_run_checks
from app.config import settings
from app.models.schemas import AgentStepStatus
from tests.interlock.conftest import (
    StubRetrieval, assert_interlock_invariants, corpus, directory, honest_script, interactions,
    run_case, sources,
)

STEPS = ["parse", "drugs", "guidelines", "conflicts", "synthesize", "final_checks"]
MODES = ["raise", "timeout"]
TIMEOUT = 0.2      # step timeout in the timeout mode
SLEEP = 1          # how long a hung step sleeps, well past the timeout


class _SleepingRetrieval:
    async def run(self, query: str, n_results: int = 5):
        await asyncio.sleep(SLEEP)
        return await StubRetrieval().run(query, n_results)


def _patch_run_checks(monkeypatch, failing_calls: set[int], mode: str) -> None:
    """Calls to run_checks are numbered from 1: the early pass, then the final pass."""
    calls = {"n": 0}

    async def patched(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] in failing_calls:
            if mode == "raise":
                raise RuntimeError("boom")
            await asyncio.sleep(SLEEP)
        return await real_run_checks(*args, **kwargs)

    monkeypatch.setattr("app.agent.orchestrator.run_checks", patched)


async def _run_with_failures(sources, monkeypatch, failing, mode):
    script = honest_script()
    retrieval = None
    if mode == "timeout":
        monkeypatch.setattr(settings, "agent_step_timeout_seconds", TIMEOUT)
    for name in ("conflicts", "synthesize"):
        if name in failing:
            key = {"conflicts": "GapDetectionResult", "synthesize": "SynthesisOpinion"}[name]
            script[key] = ({"raise": "boom"} if mode == "raise"
                           else {"sleep": SLEEP, "then": script[key]})
    if "parse" in failing:
        script["PatientProfile"] = "not json"
    if "guidelines" in failing:
        retrieval = StubRetrieval(error=RuntimeError("boom")) if mode == "raise" else _SleepingRetrieval()
    _patch_run_checks(monkeypatch,
                      {n for n, step in ((1, "drugs"), (2, "final_checks")) if step in failing}, mode)
    return await run_case(script, sources, retrieval=retrieval)


@pytest.mark.parametrize("failing", [(s,) for s in STEPS] + list(itertools.combinations(STEPS, 2)))
@pytest.mark.parametrize("mode", MODES)
async def test_no_failure_combination_breaks_the_interlock(sources, monkeypatch, failing, mode):
    orch, report = await _run_with_failures(sources, monkeypatch, failing, mode)
    assert report is not None                                   # reasoning always succeeds here
    assert_interlock_invariants(report, sources)
    if "final_checks" in failing:
        assert report.checks.released == []
    if "parse" in failing:
        assert report.checks.released == []


async def test_a_failed_assembly_still_gives_a_held_report(sources, monkeypatch, caplog):
    calls = {"n": 0}

    def raises_once(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("assembler exploded")
        return real_assemble_report(**kwargs)

    monkeypatch.setattr("app.agent.orchestrator.assemble_report", raises_once)
    with caplog.at_level(logging.ERROR, logger="app.agent.orchestrator"):
        orch, report = await run_case(honest_script(), sources)
    assert report is not None and calls["n"] == 2
    assert report.checks.released == []
    assert_interlock_invariants(report, sources)
    assert any(r.exc_info and "assembler exploded" in str(r.exc_info[1]) for r in caplog.records)


async def test_a_failing_synthesis_opinion_builder_falls_back_to_the_reasoning_opinion(
        sources, monkeypatch, caplog):
    def raises(*args, **kwargs):
        raise RuntimeError("opinion exploded")

    monkeypatch.setattr("app.agent.orchestrator.opinion_from_synthesis", raises)
    with caplog.at_level(logging.ERROR, logger="app.agent.orchestrator"):
        orch, report = await run_case(honest_script(), sources)
    assert report is not None
    assert report.opinion.origin == "reasoning"
    reasoning = json.loads(honest_script()["ClinicalReasoningResult"])
    assert [p.drug_name for p in report.opinion.medication_proposals] == [
        p["drug_name"] for p in reasoning["medication_proposals"]]
    assert_interlock_invariants(report, sources)
    assert any(r.exc_info and "opinion exploded" in str(r.exc_info[1]) for r in caplog.records)

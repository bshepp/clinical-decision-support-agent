"""
Production paths must be bounded:
  - the OpenAI-compatible client carries a timeout and does NOT add its own
    retries on top of our manual retry loop
  - each orchestrator step has a hard wall-clock cap, so a hung MedGemma call
    fails that step gracefully instead of stalling the whole request forever
"""
import asyncio

from app.agent.orchestrator import Orchestrator
from app.config import settings
from app.models.schemas import AgentState, AgentStep, AgentStepStatus
from app.services.medgemma import MedGemmaService


async def test_client_has_no_internal_retries():
    svc = MedGemmaService(base_url="http://fake/v1", api_key="k")
    client = await svc._get_client()
    assert client.max_retries == 0


async def test_step_times_out_gracefully(monkeypatch):
    monkeypatch.setattr(settings, "agent_step_timeout_seconds", 0.05, raising=False)
    orch = Orchestrator()
    orch._state = AgentState(case_id="t", steps=[AgentStep(step_id="x", step_name="X")])

    async def slow():
        await asyncio.sleep(2)

    step = await orch._run_step("x", slow)
    assert step.status == AgentStepStatus.FAILED
    assert "timed out" in (step.error or "").lower()


async def test_fast_step_completes(monkeypatch):
    monkeypatch.setattr(settings, "agent_step_timeout_seconds", 5, raising=False)
    orch = Orchestrator()
    orch._state = AgentState(case_id="t", steps=[AgentStep(step_id="x", step_name="X")])

    async def fast():
        return None

    step = await orch._run_step("x", fast)
    assert step.status == AgentStepStatus.COMPLETED

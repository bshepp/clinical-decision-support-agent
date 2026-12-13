"""How the REST and WebSocket endpoints get an orchestrator, and whether to warm the model first."""
from __future__ import annotations

from app.agent.orchestrator import Orchestrator
from app.models.schemas import CaseSubmission


def build_orchestrator(case: CaseSubmission) -> Orchestrator:
    return Orchestrator()


def needs_warmup(case: CaseSubmission) -> bool:
    return True

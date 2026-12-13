"""How the REST and WebSocket endpoints get an orchestrator, and whether to warm the model first."""
from __future__ import annotations

from pathlib import Path

from app.agent.orchestrator import Orchestrator
from app.config import settings
from app.demo.loader import ScriptedRetrieval, load_demo_case
from app.models.schemas import CaseSubmission
from app.services.scripted import ScriptedMedGemma
from app.sources.guidelines import GuidelineCorpus
from app.sources.registry import SourceSet, load_sources, with_outage

DEMO_ONLY = "demo_case and simulate_outage are only available in demo mode."
CHOOSE_A_CASE = "Demo mode: choose one of the bundled cases."

# One loaded set per process, keyed by the resolved sources folder and the offline flag.
_loaded: dict[tuple[str, bool], SourceSet] = {}


def shared_sources(*, offline: bool) -> SourceSet:
    key = (str(Path(settings.sources_dir).resolve()), offline)
    if key not in _loaded:
        _loaded[key] = load_sources(offline=offline)
    return _loaded[key]


def build_orchestrator(case: CaseSubmission) -> Orchestrator:
    if not settings.demo_mode:
        if case.demo_case is not None or case.simulate_outage is not None:
            raise ValueError(DEMO_ONLY)
        return Orchestrator(sources=shared_sources(offline=settings.sources_offline))

    try:
        bundled = load_demo_case(case.demo_case) if case.demo_case else None
    except KeyError:
        bundled = None
    if bundled is None:
        raise ValueError(CHOOSE_A_CASE)
    case.patient_text = bundled.patient_text    # the run never uses text sent with the request
    sources = with_outage(shared_sources(offline=True), case.simulate_outage)
    orchestrator = Orchestrator(model=ScriptedMedGemma(bundled.responses), sources=sources)
    orchestrator.guideline_retrieval = ScriptedRetrieval(
        GuidelineCorpus(), bundled.retrieved_guideline_ids)
    return orchestrator


def needs_warmup(case: CaseSubmission) -> bool:
    return not settings.demo_mode

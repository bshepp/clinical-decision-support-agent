"""The bundled demo cases, and the scripted guideline retrieval that stands in for the RAG step."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel

from app.models.schemas import GuidelineExcerpt, GuidelineRetrievalResult
from app.sources.guidelines import GuidelineCorpus

CASES_DIR = Path(__file__).parent / "cases"


class DemoCase(BaseModel):
    case_id: str
    title: str
    patient_text: str
    retrieved_guideline_ids: list[str]
    # raw model text per response-model name: a case file may hold the JSON as an object
    # for readability; it is written out as text here, since the scripted model replays text
    responses: dict[str, Any]


def _read(path: Path) -> DemoCase:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["responses"] = {name: value if isinstance(value, str) else json.dumps(value)
                         for name, value in data["responses"].items()}
    return DemoCase(**data)


def list_demo_cases() -> list[DemoCase]:
    return [_read(path) for path in sorted(Path(CASES_DIR).glob("*.json"))]


def load_demo_case(case_id: str) -> DemoCase:
    for case in list_demo_cases():
        if case.case_id == case_id:
            return case
    raise KeyError(case_id)


class ScriptedRetrieval:
    """Stands in for the guideline retrieval step: the same bundled entries, every run.

    It holds its own corpus, so a simulated guidelines outage (which wraps the corpus the quote
    lock reads) breaks the quote lock and leaves this alone."""

    def __init__(self, corpus: GuidelineCorpus, ids: Sequence[str]) -> None:
        self._corpus = corpus
        self._ids = list(ids)

    async def run(self, query: str, n_results: int = 5) -> GuidelineRetrievalResult:
        excerpts: list[GuidelineExcerpt] = []
        for entry_id in self._ids[:n_results]:
            entry = self._corpus.get(entry_id)
            if entry is not None:
                excerpts.append(GuidelineExcerpt(
                    title=entry.title, excerpt=entry.text, source=entry.source,
                    url=entry.url, guideline_id=entry.id))
        return GuidelineRetrievalResult(query=query, excerpts=excerpts)

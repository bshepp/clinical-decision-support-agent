"""
Synthesis faithfulness eval — citation grounding.

The synthesis prompt explicitly lets the model cite sources; this checks that
every entry in CDSReport.sources_cited corresponds to a guideline that was
actually retrieved (by title or source). Citations that match nothing retrieved
are 'ungrounded' (fabricated), and the ungrounded rate is the unsupported-claim
signal that complements recall-only QA accuracy.

Pure / offline-testable. A separate LLM-as-judge entailment pass (recommendation
vs upstream evidence) can be layered on later; this deterministic check is the
cheap, reliable floor.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from app.models.schemas import GuidelineRetrievalResult
from tracks.shared.legacy_report import CDSReport
from validation.base import _content_tokens, normalize_text

_MIN_TITLE_TOKEN_RECALL = 0.5


def is_citation_grounded(citation: str, retrieval: Optional[GuidelineRetrievalResult]) -> bool:
    """True if the citation matches a retrieved excerpt's source or title."""
    if not retrieval or not retrieval.excerpts:
        return False
    cite_norm = normalize_text(citation)
    cite_tokens = _content_tokens(citation)
    for ex in retrieval.excerpts:
        # Source string appearing in the citation (or vice-versa) is a strong match.
        src_norm = normalize_text(ex.source or "")
        if src_norm and (src_norm in cite_norm or cite_norm in src_norm):
            return True
        # Otherwise require substantial overlap of the title's content tokens.
        title_tokens = _content_tokens(ex.title or "")
        if title_tokens:
            overlap = len(title_tokens & cite_tokens) / len(title_tokens)
            if overlap >= _MIN_TITLE_TOKEN_RECALL:
                return True
    return False


def ungrounded_citations(
    report: CDSReport, retrieval: Optional[GuidelineRetrievalResult]
) -> List[str]:
    return [c for c in report.sources_cited if not is_citation_grounded(c, retrieval)]


def citation_grounding_score(
    report: CDSReport, retrieval: Optional[GuidelineRetrievalResult]
) -> Dict:
    total = len(report.sources_cited)
    if total == 0:
        # Nothing cited -> no unsupported claims to charge.
        return {
            "total_cited": 0,
            "grounded": 0,
            "ungrounded": 0,
            "grounding_rate": 1.0,
            "ungrounded_citations": [],
        }
    ungrounded = ungrounded_citations(report, retrieval)
    grounded = total - len(ungrounded)
    return {
        "total_cited": total,
        "grounded": grounded,
        "ungrounded": len(ungrounded),
        "grounding_rate": grounded / total,
        "ungrounded_citations": ungrounded,
    }

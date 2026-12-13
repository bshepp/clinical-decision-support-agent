"""
Synthesis citation-grounding: every source the report cites should correspond to
a guideline that was actually retrieved. Ungrounded citations = fabrication.
"""
from app.models.schemas import GuidelineExcerpt, GuidelineRetrievalResult
from tracks.shared.legacy_report import CDSReport
from validation import eval_synthesis_faithfulness as esf


def _retrieval():
    return GuidelineRetrievalResult(
        query="diabetes management",
        excerpts=[
            GuidelineExcerpt(
                title="ADA Standards of Care in Diabetes",
                excerpt="Metformin is first-line therapy...",
                source="American Diabetes Association",
            )
        ],
    )


def test_grounded_citation_matches_retrieved_title():
    assert esf.is_citation_grounded("ADA Standards of Care 2023", _retrieval()) is True


def test_grounded_citation_matches_source():
    assert esf.is_citation_grounded("Per the American Diabetes Association", _retrieval()) is True


def test_fabricated_citation_is_ungrounded():
    assert esf.is_citation_grounded("Made-up Journal of Nothing", _retrieval()) is False


def test_score_reports_grounding_rate():
    report = CDSReport(
        patient_summary="x",
        sources_cited=["ADA Standards of Care 2023", "Made-up Journal of Nothing"],
    )
    score = esf.citation_grounding_score(report, _retrieval())
    assert score["total_cited"] == 2
    assert score["grounded"] == 1
    assert score["ungrounded"] == 1
    assert score["grounding_rate"] == 0.5
    assert "Made-up Journal of Nothing" in score["ungrounded_citations"]


def test_no_citations_is_fully_grounded():
    report = CDSReport(patient_summary="x", sources_cited=[])
    score = esf.citation_grounding_score(report, _retrieval())
    assert score["grounding_rate"] == 1.0


def test_no_retrieval_makes_all_citations_ungrounded():
    report = CDSReport(patient_summary="x", sources_cited=["ADA Standards of Care"])
    score = esf.citation_grounding_score(report, None)
    assert score["grounding_rate"] == 0.0

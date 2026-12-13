"""
Synthesis must surface a drug-interaction-screening-unavailable caveat
deterministically, regardless of whether the model echoes it — otherwise the
dead-DDI-API false-negative would reach the clinician as a clean report.
"""
from pathlib import Path

from tracks.shared.legacy_report import CDSReport, DrugInteractionResult
from tracks.shared.legacy_synthesis import SynthesisTool


async def test_synthesis_adds_caveat_when_interaction_db_unavailable():
    tool = SynthesisTool()

    async def fake_generate_structured(*args, **kwargs):
        return CDSReport(patient_summary="Test patient.")

    tool.medgemma.generate_structured = fake_generate_structured

    di = DrugInteractionResult(
        medications_checked=["warfarin", "aspirin"],
        interaction_db_available=False,
    )
    report = await tool.run(
        patient_profile=None,
        clinical_reasoning=None,
        drug_interactions=di,
        guideline_retrieval=None,
    )

    assert any(
        "interaction" in c.lower() and ("manual" in c.lower() or "unavailable" in c.lower())
        for c in report.caveats
    ), f"expected a DDI-unavailable caveat, got: {report.caveats}"


async def test_synthesis_no_spurious_caveat_when_db_available():
    tool = SynthesisTool()

    async def fake_generate_structured(*args, **kwargs):
        return CDSReport(patient_summary="Test patient.")

    tool.medgemma.generate_structured = fake_generate_structured

    di = DrugInteractionResult(
        medications_checked=["warfarin", "aspirin"],
        interaction_db_available=True,
    )
    report = await tool.run(
        patient_profile=None,
        clinical_reasoning=None,
        drug_interactions=di,
        guideline_retrieval=None,
    )

    assert not any(
        "screening" in c.lower() and "unavailable" in c.lower() for c in report.caveats
    )


async def test_synthesis_flags_incomplete_when_response_truncated():
    tool = SynthesisTool()

    async def fake_generate_structured(*args, **kwargs):
        return CDSReport(patient_summary="Test patient.")

    tool.medgemma.generate_structured = fake_generate_structured
    tool.medgemma._last_was_repaired = True  # simulate truncated-JSON repair

    report = await tool.run(
        patient_profile=None,
        clinical_reasoning=None,
        drug_interactions=None,
        guideline_retrieval=None,
    )

    assert any("incomplete" in c.lower() for c in report.caveats)


def test_nothing_under_app_imports_the_frozen_copy():
    for path in (Path(__file__).resolve().parents[1] / "app").rglob("*.py"):
        assert "legacy_report" not in path.read_text(encoding="utf-8"), path
        assert "legacy_synthesis" not in path.read_text(encoding="utf-8"), path

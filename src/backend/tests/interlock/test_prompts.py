from app.models.schemas import (
    ClinicalReasoningResult,
    GapDetectionResult,
    GuidelineExcerpt,
    GuidelineRetrievalResult,
    PatientProfile,
    SynthesisOpinion,
)
from app.services.scripted import ScriptedMedGemma
from app.tools.conflict_detection import GapDetectionTool
from app.tools.synthesis import OpinionSynthesisTool

LONG = "Sentence one. " * 60  # 840 characters


def _profile() -> PatientProfile:
    return PatientProfile(chief_complaint="chest pain", age=60)


def _reasoning() -> ClinicalReasoningResult:
    return ClinicalReasoningResult()


def _one_excerpt() -> GuidelineRetrievalResult:
    return GuidelineRetrievalResult(query="q", excerpts=[GuidelineExcerpt(
        title="T", excerpt="Give drug X daily.", source="S", guideline_id="cardio-001")])


async def test_synthesis_prompt_shows_ids_full_text_and_the_code_rendered_checks():
    m = ScriptedMedGemma({"SynthesisOpinion": '{"patient_summary": "x"}'})
    g = GuidelineRetrievalResult(query="q", excerpts=[GuidelineExcerpt(
        title="T", excerpt=LONG, source="S", guideline_id="cardio-001")])
    await OpinionSynthesisTool(m).run(_profile(), _reasoning(), "brantol: NOT CHECKED - x", g, None)
    system_and_prompt = m.prompts[0][1]
    assert LONG in system_and_prompt and "[id: cardio-001]" in system_and_prompt
    assert "brantol: NOT CHECKED - x" in system_and_prompt
    for banned in ["Caveats", "Sources —", "Drug Interaction Warnings", "FINAL DECISION MAKER", "Cite sources"]:
        assert banned not in system_and_prompt
    assert "word for word" in system_and_prompt
    assert m.response_models == [SynthesisOpinion]


async def test_gap_prompt_gets_the_checks_text_and_uses_the_gap_model():
    m = ScriptedMedGemma({"GapDetectionResult": '{"gaps": []}'})
    await GapDetectionTool(m).run(
        _profile(), _reasoning(),
        "Source checks did not run. Treat every medication as not checked.", _one_excerpt())
    assert "Source checks did not run." in m.prompts[0][1]
    assert "SOURCE CHECKS (produced by code)" in m.prompts[0][1]
    assert m.response_models == [GapDetectionResult]


async def test_gap_tool_does_not_call_the_model_without_guidelines():
    m = ScriptedMedGemma({})
    r = await GapDetectionTool(m).run(_profile(), _reasoning(), "x", None)
    assert r.value.gaps == [] and m.response_models == []
    assert r.repaired is False and r.finish_reason is None

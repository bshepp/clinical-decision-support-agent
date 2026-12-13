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
from app.tools.synthesis import OpinionSynthesisTool, format_guidelines_for_model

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
    assert "word for word" in system_and_prompt
    assert m.response_models == [SynthesisOpinion]
    assert "The SOURCE CHECKS section was produced by code" in system_and_prompt


BANNED = ["caveats", "sources —", "drug interaction warnings", "final decision maker", "cite sources", "warning"]


async def test_no_prompt_asks_the_model_for_a_status_or_a_warning():
    synthesis = ScriptedMedGemma({"SynthesisOpinion": '{"patient_summary": "x"}'})
    await OpinionSynthesisTool(synthesis).run(_profile(), _reasoning(), "x", _one_excerpt(), None)
    gaps = ScriptedMedGemma({"GapDetectionResult": '{"gaps": []}'})
    await GapDetectionTool(gaps).run(_profile(), _reasoning(), "x", _one_excerpt())
    for model in (synthesis, gaps):
        text = model.prompts[0][1].lower()
        for banned in BANNED:
            assert banned not in text, (model.prompts[0][0], banned)


async def test_guideline_entries_are_separated_by_a_blank_line():
    g = GuidelineRetrievalResult(query="q", excerpts=[
        GuidelineExcerpt(title="T1", excerpt="First text.", source="S", guideline_id="a"),
        GuidelineExcerpt(title="T2", excerpt="Second text.", source="S", guideline_id="b")])
    assert format_guidelines_for_model(g) == "[id: a] T1\nFirst text.\n\n[id: b] T2\nSecond text."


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

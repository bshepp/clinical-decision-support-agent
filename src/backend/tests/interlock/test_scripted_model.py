import asyncio

import pytest

from app.models.schemas import PatientProfile, SynthesisOpinion
from app.services.scripted import ScriptedMedGemma
from app.tools.clinical_reasoning import ClinicalReasoningTool
from app.tools.patient_parser import PatientParserTool


async def test_scripted_model_goes_through_the_real_parser():
    m = ScriptedMedGemma({"SynthesisOpinion": '{"patient_summary": "cut'})
    r = await m.generate_structured_detailed("p", SynthesisOpinion)
    assert (r.value.patient_summary, r.repaired, r.scripted) == ("cut", True, True)
    assert m.response_models == [SynthesisOpinion]


async def test_scripted_model_can_fail_and_reports_missing_scripts():
    with pytest.raises(RuntimeError, match="boom"):
        await ScriptedMedGemma({"PatientProfile": {"raise": "boom"}}).generate_structured_detailed("p", PatientProfile)
    with pytest.raises(ValueError, match="no scripted response for PatientProfile"):
        await ScriptedMedGemma({}).generate_structured_detailed("p", PatientProfile)


async def test_scripted_sleep_then_raw_text():
    m = ScriptedMedGemma({"PatientProfile": {"sleep": 0.01, "then": '{"chief_complaint": "x"}'}})
    r = await m.generate_structured_detailed("p", PatientProfile)
    assert r.value.chief_complaint == "x" and r.repaired is False and r.scripted is True
    assert m.is_scripted is True and await m.check_readiness() is True


async def test_scripted_prompts_record_system_then_user():
    m = ScriptedMedGemma({"PatientProfile": '{"chief_complaint": "x"}'})
    await m.generate_structured_detailed("the prompt", PatientProfile, system_prompt="SYS")
    name, text = m.prompts[0]
    assert name == "PatientProfile" and text.startswith("SYS\n\n") and "the prompt" in text


async def test_parser_fallback_is_an_explicit_signal():
    parsed = await PatientParserTool(ScriptedMedGemma({"PatientProfile": "not json"})).run("a long enough note")
    assert parsed.structured is False
    ok = await PatientParserTool(ScriptedMedGemma({"PatientProfile": '{"chief_complaint": "x"}'})).run("note")
    assert ok.structured is True
    assert ok.may_be_incomplete is False


async def test_reasoning_prompt_does_not_invent_nkda():
    m = ScriptedMedGemma({"ClinicalReasoningResult": "{}"})
    await ClinicalReasoningTool(m).run(PatientProfile(chief_complaint="x"))
    assert "NKDA" not in m.prompts[0][1] and "None recorded" in m.prompts[0][1]
    assert "medication_proposals" in m.prompts[0][1]

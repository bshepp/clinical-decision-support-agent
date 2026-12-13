"""
MedGemma service robustness:
  - empty choices / None content raise a clear ValueError (not TypeError/IndexError)
  - truncated responses (finish_reason='length') are detected, and JSON salvaged by
    repair is flagged so callers can warn that the output may be incomplete
  - a clean response is never flagged as repaired

A fake OpenAI client is injected — no network access.
"""
import types

import pytest

from pydantic import BaseModel

from app.services.medgemma import MedGemmaService


class _Summary(BaseModel):
    patient_summary: str


class _FakeChoice:
    def __init__(self, content, finish_reason="stop"):
        self.message = types.SimpleNamespace(content=content)
        self.finish_reason = finish_reason


class _FakeResponse:
    def __init__(self, content="", finish_reason="stop", choices=None):
        self.choices = choices if choices is not None else [_FakeChoice(content, finish_reason)]


class _FakeCompletions:
    def __init__(self, response):
        self._response = response

    async def create(self, **kwargs):
        return self._response


class _FakeClient:
    def __init__(self, response):
        self.chat = types.SimpleNamespace(completions=_FakeCompletions(response))


def _service_with(response) -> MedGemmaService:
    svc = MedGemmaService(base_url="http://fake/v1", api_key="k", model_id="tgi")
    svc._client = _FakeClient(response)
    return svc


async def test_none_content_raises_valueerror():
    svc = _service_with(_FakeResponse(content=None))
    with pytest.raises(ValueError):
        await svc.generate("hi", max_tokens=10)


async def test_empty_choices_raises_valueerror():
    svc = _service_with(_FakeResponse(choices=[]))
    with pytest.raises(ValueError):
        await svc.generate("hi", max_tokens=10)


async def test_truncated_json_is_repaired_and_flagged():
    truncated = '{"patient_summary": "abc"'  # missing closing brace
    svc = _service_with(_FakeResponse(content=truncated, finish_reason="length"))
    result = await svc.generate_structured("p", _Summary)
    assert result.patient_summary == "abc"
    assert svc._last_was_repaired is True
    assert svc._last_finish_reason == "length"


async def test_clean_response_not_flagged_as_repaired():
    svc = _service_with(_FakeResponse(content='{"patient_summary": "ok"}', finish_reason="stop"))
    result = await svc.generate_structured("p", _Summary)
    assert result.patient_summary == "ok"
    assert svc._last_was_repaired is False


async def test_detailed_result_reports_repair():
    svc = _service_with(_FakeResponse(content='{"patient_summary": "abc"', finish_reason="length"))
    r = await svc.generate_structured_detailed("p", _Summary)
    assert (r.value.patient_summary, r.repaired, r.may_be_incomplete) == ("abc", True, True)


def test_extract_json_of_truncated_unfenced_json_returns_the_whole_tail():
    text = '{"a": [1, 2], "b": [{"c": "cut off'
    assert MedGemmaService._extract_json(text) == text


def test_extract_json_with_a_stray_unclosed_bracket_returns_the_tail_from_it():
    # Known cost of the change, pinned on purpose: prose with a stray unclosed bracket ahead of a
    # complete object now returns the tail from that bracket, which does not parse.
    text = 'Note [unclosed. Answer: {"a": 1}'
    assert MedGemmaService._extract_json(text) == text[text.index("["):]
    import json
    with pytest.raises(json.JSONDecodeError):
        json.loads(MedGemmaService._extract_json(text))

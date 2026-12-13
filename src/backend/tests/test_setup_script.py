"""scripts/setup_sources.py: the demo-case warm-up reports a failure instead of success."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "setup_sources.py"


@pytest.fixture
def setup_script(monkeypatch):
    spec = importlib.util.spec_from_file_location("setup_sources_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    async def no_sleep(seconds):
        return None
    monkeypatch.setattr(module.asyncio, "sleep", no_sleep)
    return module


async def test_a_warm_up_that_leaves_lookups_unreached_returns_the_failure(
        setup_script, monkeypatch, tmp_path, capsys):
    async def fake_run_case(case, sources):
        return ["aspirin", "warfarin"] if case.case_id == "warfarin-aspirin" else []
    monkeypatch.setattr(setup_script, "_run_case", fake_run_case)
    failed = await setup_script.warm_demo_cases(tmp_path)
    captured = capsys.readouterr()
    assert failed == {"warfarin-aspirin": ["aspirin", "warfarin"]}
    assert "demo case warfarin-aspirin" in captured.err
    assert "aspirin" in captured.err and "warfarin" in captured.err
    assert "cached the lookups of demo case warfarin-aspirin" not in captured.out
    assert "cached the lookups of demo case penicillin-allergy" in captured.out
    assert "cached the lookups of demo case model-overclaims" in captured.out


async def test_a_warm_up_that_succeeds_returns_no_failure(setup_script, monkeypatch, tmp_path, capsys):
    async def fake_run_case(case, sources):
        return []
    monkeypatch.setattr(setup_script, "_run_case", fake_run_case)
    assert await setup_script.warm_demo_cases(tmp_path) == {}
    assert capsys.readouterr().err == ""


async def test_a_case_that_succeeds_on_a_retry_is_not_a_failure(setup_script, monkeypatch, tmp_path):
    calls = []

    async def flaky(case, sources):
        calls.append(case.case_id)
        return ["aspirin"] if calls.count(case.case_id) == 1 else []
    monkeypatch.setattr(setup_script, "_run_case", flaky)
    assert await setup_script.warm_demo_cases(tmp_path) == {}
    assert len(calls) == 6

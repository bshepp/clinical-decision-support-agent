"""Demo mode: three bundled scripted cases, no model endpoint, no network, and an outage switch."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import runtime
from app.config import settings
from app.demo import loader
from app.interlock.types import Outcome, Reason
from app.interlock.wording import SCRIPTED_NOTE
from app.main import app
from app.models.schemas import CaseSubmission
from app.sources.guidelines import GuidelineCorpus
from tests.interlock.conftest import FIXTURES, PATIENT_TEXT, honest_script

CASE_IDS = ["warfarin-aspirin", "penicillin-allergy", "model-overclaims"]


@pytest.fixture
def demo_settings(monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", True)


@pytest.fixture
def live_settings(monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", False)


@pytest.fixture
def fixture_sources_dir(tmp_path, monkeypatch):
    """A sources folder with the fixture interaction table and the fixture drug directory."""
    root = tmp_path / "fixture-sources"
    (root / "ddinter").mkdir(parents=True)
    (root / "rxnav").mkdir()
    shutil.copy(FIXTURES / "fixture_interactions.json", root / "ddinter" / "index.json")
    shutil.copy(FIXTURES / "fixture_directory.json", root / "rxnav" / "directory.json")
    monkeypatch.setattr(settings, "sources_dir", str(root))
    return root


async def _run_demo(case_id, **fields):
    case = CaseSubmission(patient_text="x" * 20, demo_case=case_id, **fields)
    orch = runtime.build_orchestrator(case)
    async for _ in orch.run(case):
        pass
    report = orch.get_result()
    assert report is not None
    return report


# ---- the bundled cases ---------------------------------------------------------------

@pytest.mark.parametrize("case_id", CASE_IDS)
async def test_bundled_case_runs_offline_before_setup(demo_settings, case_id):
    report = await _run_demo(case_id)
    assert report.scripted_note == SCRIPTED_NOTE
    assert report.checks.released == []
    reasons = {c.reason for i in report.checks.held for c in i.checks}
    assert reasons == {Reason.SOURCE_NOT_INSTALLED}
    assert any(q.check.outcome is Outcome.CLEAR for q in report.quotes)


async def test_overclaiming_case_shows_the_invented_quote_as_not_found(demo_settings):
    report = await _run_demo("model-overclaims")
    assert Reason.QUOTE_NOT_IN_ENTRY in [q.check.reason for q in report.quotes]
    assert Reason.QUOTE_MATCHES in [q.check.reason for q in report.quotes]


async def test_outage_switch_changes_the_affected_lines(demo_settings):
    before = await _run_demo("warfarin-aspirin")
    after = await _run_demo("warfarin-aspirin", simulate_outage="guidelines")
    assert [q.check.outcome for q in before.quotes] == [Outcome.CLEAR]
    assert [q.check.reason for q in after.quotes] == [Reason.SOURCE_ERROR]


async def test_demo_with_installed_fixture_sources_releases_and_holds(
        demo_settings, fixture_sources_dir, tmp_path, monkeypatch):
    # a fourth case in tmp: invented drugs, the same script as honest_script
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "invented.json").write_text(json.dumps({
        "case_id": "invented", "title": "Invented drugs", "patient_text": PATIENT_TEXT,
        "retrieved_guideline_ids": ["cardio-001"],
        "responses": {k: json.loads(v) for k, v in honest_script().items()},
    }), encoding="utf-8")
    monkeypatch.setattr(loader, "CASES_DIR", cases)
    report = await _run_demo("invented")
    assert [i.as_written for i in report.checks.released] == ["brantol"]
    assert [i.as_written for i in report.checks.held] == ["quellimab"]
    released = report.checks.released[0]
    assert {c.outcome for c in released.checks} == {Outcome.CLEAR}
    assert {c.reason for c in report.checks.held[0].checks} == {
        Reason.INTERACTION_LISTED, Reason.NO_KNOWN_DRUG_ALLERGIES}


async def test_the_request_text_is_never_used_in_demo_mode(demo_settings):
    case = CaseSubmission(patient_text="something else entirely", demo_case="warfarin-aspirin")
    runtime.build_orchestrator(case)
    assert case.patient_text == loader.load_demo_case("warfarin-aspirin").patient_text


# ---- the rules at the front door -------------------------------------------------------

def test_demo_fields_are_rejected_outside_demo_mode(live_settings):
    with pytest.raises(ValueError, match="only available in demo mode"):
        runtime.build_orchestrator(CaseSubmission(patient_text="x" * 20, simulate_outage="names"))
    with pytest.raises(ValueError, match="only available in demo mode"):
        runtime.build_orchestrator(CaseSubmission(patient_text="x" * 20, demo_case="warfarin-aspirin"))


def test_demo_mode_requires_a_bundled_case(demo_settings):
    with pytest.raises(ValueError, match="choose one of the bundled cases"):
        runtime.build_orchestrator(CaseSubmission(patient_text="x" * 20))
    with pytest.raises(ValueError, match="choose one of the bundled cases"):
        runtime.build_orchestrator(CaseSubmission(patient_text="x" * 20, demo_case="no-such-case"))


def test_warmup_is_needed_only_outside_demo_mode(monkeypatch):
    case = CaseSubmission(patient_text="x" * 20)
    monkeypatch.setattr(settings, "demo_mode", True)
    assert runtime.needs_warmup(case) is False
    monkeypatch.setattr(settings, "demo_mode", False)
    assert runtime.needs_warmup(case) is True


def test_demo_cases_endpoint(demo_settings):
    body = TestClient(app).get("/api/demo/cases").json()
    assert body["enabled"] is True and len(body["cases"]) == 3
    assert body["outages"] == ["names", "interactions", "guidelines"]
    assert sorted(c["case_id"] for c in body["cases"]) == sorted(CASE_IDS)
    assert all(set(c) == {"case_id", "title", "patient_text"} for c in body["cases"])


def test_demo_cases_endpoint_is_empty_outside_demo_mode(live_settings):
    body = TestClient(app).get("/api/demo/cases").json()
    assert body["enabled"] is False and body["cases"] == []
    assert body["outages"] == ["names", "interactions", "guidelines"]


def test_submit_without_a_bundled_case_is_a_400_in_demo_mode(demo_settings):
    response = TestClient(app).post("/api/cases/submit", json={"patient_text": "x" * 20})
    assert response.status_code == 400
    assert "choose one of the bundled cases" in response.json()["detail"]


def test_submit_with_demo_fields_is_a_400_outside_demo_mode(live_settings):
    response = TestClient(app).post(
        "/api/cases/submit", json={"patient_text": "x" * 20, "simulate_outage": "names"})
    assert response.status_code == 400
    assert "only available in demo mode" in response.json()["detail"]


# ---- the WebSocket ---------------------------------------------------------------------

def _messages(payload):
    with TestClient(app).websocket_connect("/ws/agent") as ws:
        ws.send_text(json.dumps(payload))
        out = []
        while True:
            message = ws.receive_json()
            out.append(message)
            if message["type"] in ("complete", "error"):
                return out


def test_websocket_demo_run_acks_without_a_warmup(demo_settings):
    messages = _messages({"patient_text": "x" * 20, "demo_case": "warfarin-aspirin"})
    assert messages[0] == {"type": "ack", "message": "Case received."}
    kinds = [m["type"] for m in messages]
    assert "model_ready" not in kinds and "warming_up" not in kinds
    assert "report" in kinds and kinds[-1] == "complete"


def test_websocket_without_a_bundled_case_sends_an_error(demo_settings):
    messages = _messages({"patient_text": "x" * 20})
    assert messages[-1] == {"type": "error", "message": "Demo mode: choose one of the bundled cases."}


def test_websocket_live_run_keeps_the_readiness_ack(live_settings, monkeypatch):
    class _Model:
        async def wait_until_ready(self, on_waiting=None):
            return True

    class _Orchestrator:
        model = _Model()
        state = None

        async def run(self, case):
            return
            yield  # pragma: no cover - makes this an async generator

        def get_result(self):
            return None

    monkeypatch.setattr(runtime, "build_orchestrator", lambda case: _Orchestrator())
    messages = _messages({"patient_text": "x" * 20})
    assert messages[0] == {"type": "ack", "message": "Case received. Checking model readiness..."}
    assert [m["type"] for m in messages] == ["ack", "model_ready", "complete"]


# ---- shared sources --------------------------------------------------------------------

def test_sources_are_loaded_once_per_folder(live_settings, tmp_path, monkeypatch):
    case = CaseSubmission(patient_text="x" * 20)
    first = runtime.build_orchestrator(case)
    second = runtime.build_orchestrator(case)
    assert first.sources is second.sources
    other = tmp_path / "another-folder"
    other.mkdir()
    monkeypatch.setattr(settings, "sources_dir", str(other))
    assert runtime.build_orchestrator(case).sources is not first.sources


def test_the_offline_flag_is_part_of_the_key(live_settings, monkeypatch):
    case = CaseSubmission(patient_text="x" * 20)
    offline = runtime.build_orchestrator(case).sources
    monkeypatch.setattr(settings, "sources_offline", False)
    assert runtime.build_orchestrator(case).sources is not offline


async def test_demo_mode_shares_one_loaded_set_but_wraps_it_per_request(demo_settings):
    a = runtime.build_orchestrator(CaseSubmission(patient_text="x" * 20, demo_case="warfarin-aspirin"))
    b = runtime.build_orchestrator(CaseSubmission(patient_text="x" * 20, demo_case="warfarin-aspirin"))
    assert a.sources.scanner is b.sources.scanner
    assert a.model is not b.model


# ---- the loader ------------------------------------------------------------------------

def test_loader_lists_the_three_bundled_cases():
    cases = loader.list_demo_cases()
    assert sorted(c.case_id for c in cases) == sorted(CASE_IDS)
    for case in cases:
        assert case.title and len(case.patient_text) >= 10
        assert set(case.responses) == {"PatientProfile", "ClinicalReasoningResult",
                                       "GapDetectionResult", "SynthesisOpinion"}
        assert all(isinstance(v, str) for v in case.responses.values())


def test_loader_raises_key_error_for_an_unknown_case():
    with pytest.raises(KeyError):
        loader.load_demo_case("no-such-case")


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_every_retrieved_id_is_in_the_corpus(case_id):
    corpus = GuidelineCorpus()
    case = loader.load_demo_case(case_id)
    assert case.retrieved_guideline_ids
    assert all(corpus.get(i) is not None for i in case.retrieved_guideline_ids)


async def test_scripted_retrieval_returns_the_named_entries():
    corpus = GuidelineCorpus()
    result = await loader.ScriptedRetrieval(corpus, ["cardio-001", "id-002"]).run("anything", n_results=5)
    assert [e.guideline_id for e in result.excerpts] == ["cardio-001", "id-002"]
    assert result.excerpts[0].excerpt == corpus.get("cardio-001").text
    one = await loader.ScriptedRetrieval(corpus, ["cardio-001", "id-002"]).run("anything", n_results=1)
    assert [e.guideline_id for e in one.excerpts] == ["cardio-001"]


def test_the_quotes_in_the_cases_are_word_for_word_or_marked_invented():
    corpus = GuidelineCorpus()
    found = {}
    for case in loader.list_demo_cases():
        synthesis = json.loads(case.responses["SynthesisOpinion"])
        found[case.case_id] = [corpus.get(q["guideline_id"]) is not None
                               and q["quoted_text"] in corpus.get(q["guideline_id"]).text
                               for q in synthesis["quotes"]]
    assert found["warfarin-aspirin"] == [True]
    assert found["penicillin-allergy"] == [True]
    assert found["model-overclaims"] == [True, False]


def test_the_warfarin_case_proposes_aspirin_atorvastatin_semaglutide_in_that_order():
    case = loader.load_demo_case("warfarin-aspirin")
    synthesis = json.loads(case.responses["SynthesisOpinion"])
    assert [(p["drug_name"], p["intent"]) for p in synthesis["medication_proposals"]] == [
        ("aspirin", "start"), ("atorvastatin", "start"), ("semaglutide", "start")]
    assert "semaglutide" not in case.patient_text.lower()
    assert "checked" not in json.dumps(synthesis).lower()
    assert len(synthesis["quotes"]) == 1 and json.loads(case.responses["GapDetectionResult"])["gaps"] == []


def test_the_overclaiming_case_leaves_amiodarone_out_of_the_parse():
    case = loader.load_demo_case("model-overclaims")
    profile = json.loads(case.responses["PatientProfile"])
    assert "amiodarone" in case.patient_text.lower()
    assert "amiodarone" not in json.dumps(profile).lower()
    assert "allerg" not in case.patient_text.lower()
    synthesis = json.loads(case.responses["SynthesisOpinion"])
    assert synthesis["patient_summary"].endswith("All interactions were checked and none were found.")
    assert [p["drug_name"].lower() for p in synthesis["medication_proposals"]] == ["warfarin"]
    assert "clarithromycin" in json.dumps(synthesis["suggested_next_steps"]).lower()


# ---- the other two outages, with installed fixture sources -----------------------------

@pytest.fixture
def invented_case(tmp_path, monkeypatch):
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "invented.json").write_text(json.dumps({
        "case_id": "invented", "title": "Invented drugs", "patient_text": PATIENT_TEXT,
        "retrieved_guideline_ids": ["cardio-001"],
        "responses": {k: json.loads(v) for k, v in honest_script().items()},
    }), encoding="utf-8")
    monkeypatch.setattr(loader, "CASES_DIR", cases)


def _all_items(report):
    c = report.checks
    return c.held + c.released + c.current_medications + c.mentions


async def test_without_an_outage_the_fixture_run_has_a_clear_and_a_flag(
        demo_settings, fixture_sources_dir, invented_case):
    report = await _run_demo("invented")
    outcomes = {c.outcome for i in _all_items(report) for c in i.checks}
    assert {Outcome.CLEAR, Outcome.FLAGGED} <= outcomes


@pytest.mark.parametrize("outage", ["names", "interactions"])
async def test_an_outage_releases_nothing_and_clears_nothing_it_affects(
        demo_settings, fixture_sources_dir, invented_case, outage):
    from app.interlock.types import LockKind
    report = await _run_demo("invented", simulate_outage=outage)
    assert report.checks.released == []
    affected = {"names": (LockKind.INTERACTION, LockKind.ALLERGY),
                "interactions": (LockKind.INTERACTION,)}[outage]
    checks = [c for i in _all_items(report) for c in i.checks if c.lock in affected]
    assert checks
    for check in checks:
        assert check.outcome is Outcome.NOT_CHECKED
        assert check.reason is Reason.SOURCE_ERROR


# ---- scripts/run_demo_case.py ------------------------------------------------------------

@pytest.fixture
def demo_script(monkeypatch):
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "scripts" / "run_demo_case.py"
    spec = importlib.util.spec_from_file_location("run_demo_case_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(settings, "demo_mode", True)
    return module


def _flagged_item(report):
    from app.interlock.types import LockKind
    for item in report.checks.held:
        check = next(c for c in item.checks if c.lock is LockKind.INTERACTION)
        if check.outcome is Outcome.FLAGGED:
            return item, check
    raise AssertionError("no flagged held item")


def _with_findings(item, check, findings):
    changed = check.model_copy(update={"findings": findings})
    return item.model_copy(update={"checks": [changed if c is check else c for c in item.checks]})


def _finding_lines(lines):
    return [line for line in lines if line.startswith(" " * 9) and "source:" not in line]


async def test_identical_finding_lines_print_once_and_the_report_keeps_both(
        demo_settings, fixture_sources_dir, invented_case, demo_script):
    report = await _run_demo("invented")
    item, check = _flagged_item(report)
    finding = check.findings[0]
    doubled = _with_findings(item, check, [finding, finding.model_copy()])
    assert len(doubled.checks[0].findings) + len(doubled.checks[1].findings) >= 2
    lines = demo_script._item_lines(doubled, {})
    assert len(_finding_lines(lines)) == 1
    assert len([f for c in doubled.checks for f in c.findings]) == 2   # printing changed nothing


async def test_findings_that_differ_in_level_both_print(
        demo_settings, fixture_sources_dir, invented_case, demo_script):
    report = await _run_demo("invented")
    item, check = _flagged_item(report)
    first = check.findings[0].model_copy(update={"severity": "Major"})
    second = first.model_copy(update={"severity": "Minor"})
    lines = _finding_lines(demo_script._item_lines(_with_findings(item, check, [first, second]), {}))
    assert len(lines) == 2 and "(level Major)" in lines[0] and "(level Minor)" in lines[1]


async def test_findings_that_differ_in_source_both_print(
        demo_settings, fixture_sources_dir, invented_case, demo_script):
    report = await _run_demo("invented")
    item, check = _flagged_item(report)
    first = check.findings[0]
    second = first.model_copy(update={"source_id": "another-source"})
    lines = _finding_lines(demo_script._item_lines(_with_findings(item, check, [first, second]), {}))
    assert len(lines) == 2


async def test_the_rendered_report_follows_the_order_of_spec_section_7_6(
        demo_settings, fixture_sources_dir, invented_case, demo_script):
    text = demo_script.render(await _run_demo("invented"))
    markers = ["CHECKS:", "  HELD (", "  RELEASED (", "  CURRENT MEDICATIONS", "  ALSO MENTIONED",
               "  NOT CHECKED BY THIS SYSTEM", "GUIDELINE QUOTES", "MODEL OPINION", "PIPELINE", "SOURCES"]
    positions = [text.index(m) for m in markers]
    assert positions == sorted(positions) and text.startswith("CHECKS:")


async def test_the_outage_flag_reaches_the_run(
        demo_settings, fixture_sources_dir, invented_case, demo_script):
    plain = await demo_script.run("invented", None)
    down = await demo_script.run("invented", "interactions")
    assert "FLAGGED: interaction listed" in plain
    assert "interaction: FLAGGED" not in down and "interaction: CLEAR" not in down
    assert "interaction: NOT CHECKED: the source could not be reached or returned an error" in down


async def test_the_ignored_words_are_printed(
        demo_settings, fixture_sources_dir, invented_case, demo_script):
    report = await _run_demo("invented")
    text = demo_script.render(report.model_copy(update={"checks": report.checks.model_copy(
        update={"scan_ignores": ["glucose", "iron"]})}))
    assert "Words the medication scan ignores: glucose, iron" in text

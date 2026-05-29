"""
Tests for the drug-interaction tool's safety behaviour.

The critical bug: the RxNav interaction API (the primary source) was retired by
NLM and now returns HTTP 404, so the tool silently reported "0 interactions" for
genuinely dangerous pairs. These tests pin down:
  - an unavailable interaction database is flagged loudly (never silent)
  - the OpenFDA co-occurrence heuristic is a LOW non-interaction signal, not MODERATE
  - a working RxNorm response is still parsed correctly

All HTTP is mocked via httpx.MockTransport — no network access.
"""
import httpx
import pytest

from app.models.schemas import Medication, Severity
from app.tools.drug_interactions import DrugInteractionTool

WARFARIN_ASPIRIN = [Medication(name="warfarin"), Medication(name="aspirin")]


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _dead_rxnav(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "rxcui.json" in url:
        return httpx.Response(200, json={"idGroup": {"rxnormId": ["12345"]}})
    if "interaction/list.json" in url:
        return httpx.Response(404, text="Not found")  # retired endpoint
    if "event.json" in url:
        return httpx.Response(200, json={"meta": {"results": {"total": 5}}})  # <100, no signal
    return httpx.Response(404)


def _openfda_high(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "rxcui.json" in url:
        return httpx.Response(200, json={"idGroup": {"rxnormId": ["111"]}})
    if "interaction/list.json" in url:
        return httpx.Response(200, json={})  # endpoint up, no interactions
    if "event.json" in url:
        return httpx.Response(200, json={"meta": {"results": {"total": 500}}})  # >100
    return httpx.Response(404)


def _rxnorm_interaction(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "rxcui.json" in url:
        return httpx.Response(200, json={"idGroup": {"rxnormId": ["11289"]}})
    if "interaction/list.json" in url:
        return httpx.Response(200, json={
            "fullInteractionTypeGroup": [{
                "fullInteractionType": [{
                    "interactionPair": [{
                        "description": "Increased risk of bleeding",
                        "severity": "high",
                        "interactionConcept": [
                            {"minConceptItem": {"name": "warfarin"}},
                            {"minConceptItem": {"name": "aspirin"}},
                        ],
                    }]
                }]
            }]
        })
    if "event.json" in url:
        return httpx.Response(200, json={"meta": {"results": {"total": 1}}})
    return httpx.Response(404)


async def test_unavailable_interaction_db_is_flagged_not_silent():
    tool = DrugInteractionTool()
    tool._http_client = _client(_dead_rxnav)
    result = await tool.run(WARFARIN_ASPIRIN)
    # The dead endpoint must NOT be presented as a clean "no interactions" result.
    assert result.interaction_db_available is False
    assert any("unavailable" in w.lower() for w in result.warnings)


async def test_openfda_cooccurrence_is_low_severity_not_moderate():
    tool = DrugInteractionTool()
    tool._http_client = _client(_openfda_high)
    result = await tool.run([Medication(name="metformin"), Medication(name="lisinopril")])
    fda = [i for i in result.interactions_found if i.source == "OpenFDA"]
    assert fda, "expected an OpenFDA co-occurrence signal"
    assert all(i.severity == Severity.LOW for i in fda)
    assert all(
        "co-occurrence" in i.description.lower() or "not a confirmed" in i.description.lower()
        for i in fda
    )


async def test_working_rxnorm_interaction_is_parsed_and_available():
    tool = DrugInteractionTool()
    tool._http_client = _client(_rxnorm_interaction)
    result = await tool.run(WARFARIN_ASPIRIN)
    assert result.interaction_db_available is True
    rx = [i for i in result.interactions_found if i.source == "RxNorm/NLM"]
    assert rx and "bleeding" in rx[0].description.lower()
    assert rx[0].severity == Severity.HIGH

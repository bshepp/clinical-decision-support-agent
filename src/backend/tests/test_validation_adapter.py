"""The scorers and the DDI eval still read the legacy shapes; these adapters feed them."""
from app.models.schemas import Medication
from tests.interlock.conftest import honest_script, run_case, sources, directory, interactions, corpus
from validation.base import to_legacy_report
from validation.eval_drug_interactions import LockDDITool


async def test_adapter_keeps_what_the_scorers_read(sources):
    _, report = await run_case(honest_script(), sources)
    legacy = to_legacy_report(report)
    assert legacy.differential_diagnosis[0].diagnosis == "Fixture syndrome"
    assert [a.action for a in legacy.suggested_next_steps] == [
        "Order a fixture panel", "Start brantol", "Start quellimab"]
    assert {frozenset((w.drug_a, w.drug_b)) for w in legacy.drug_interaction_warnings} == {
        frozenset(("zorvane", "quellimab")), frozenset(("zorvane", "calder sodium"))}
    assert legacy.conflicts[0].guideline_text == "Target BP <130/80 for most adults."
    assert any("Not checked by this system" in c for c in legacy.caveats)
    assert legacy.sources_cited == ["Fixture Guideline", "Fixture Guideline"]


async def test_ddi_eval_adapter_maps_the_three_outcomes(sources):
    tool = LockDDITool(sources)
    flagged = await tool.run([Medication(name="zorvane"), Medication(name="quellimab")])
    clear = await tool.run([Medication(name="zorvane"), Medication(name="brantol")])
    unchecked = await tool.run([Medication(name="halcetin"), Medication(name="prunavir")])
    assert (bool(flagged.interactions_found), flagged.interaction_db_available) == (True, True)
    assert (clear.interactions_found, clear.interaction_db_available) == ([], True)
    assert (unchecked.interactions_found, unchecked.interaction_db_available) == ([], False)

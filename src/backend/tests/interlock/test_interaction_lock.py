import pytest

from app.interlock.locks import CheckedDrug, interaction_lock, resolve_drug
from app.interlock.sources import SourceUnavailable
from app.interlock.types import LockKind, Outcome, Reason
from tests.interlock.conftest import NOW, FaultySource, checked

C, F, N = Outcome.CLEAR, Outcome.FLAGGED, Outcome.NOT_CHECKED


async def run(directory, interactions, subject, others, *, source="default", list_reliable=True, enabled=True):
    s = await checked(directory, "s", subject)
    os_ = [await checked(directory, f"o{i + 1}", n) for i, n in enumerate(others)]
    return interaction_lock(s, os_, interactions if source == "default" else source,
                            list_reliable=list_reliable, enabled=enabled, now=NOW)


ROWS = [
    ("I1", "zorvane", ["brantol"], C, Reason.NO_INTERACTION_LISTED),
    ("I2", "zorvane", ["quellimab"], F, Reason.INTERACTION_LISTED),
    ("I3", "mivarex", ["tessaline"], F, Reason.INTERACTION_LISTED),
    ("I4", "zorvane", ["quellimab", "nembrocin"], F, Reason.INTERACTION_LISTED),
    ("I5", "zorvane", ["brantol", "nembrocin"], N, Reason.COMPARISON_NOT_RECOGNISED),
    ("I6", "nembrocin", ["brantol"], N, Reason.NAME_NOT_RECOGNISED),
    ("I7", "zorvane", ["oduvir"], N, Reason.DRUG_NOT_IN_SOURCE),
    ("I8", "halcetin", ["prunavir"], N, Reason.PAIR_NOT_COVERED),
    ("I9", "zorvane", [], N, Reason.NOTHING_TO_COMPARE),
]


@pytest.mark.parametrize("row,subject,others,outcome,reason", ROWS, ids=[r[0] for r in ROWS])
async def test_interaction_rows(directory, interactions, row, subject, others, outcome, reason):
    r = await run(directory, interactions, subject, others)
    assert (r.lock, r.outcome, r.reason) == (LockKind.INTERACTION, outcome, reason)
    assert len(r.receipts) == (0 if outcome is N else 1)


async def test_I1_details(directory, interactions):
    r = await run(directory, interactions, "zorvane", ["brantol"])
    assert r.receipts[0].source_id == "fixture-interactions"
    assert r.receipts[0].subject == ("k1",)
    assert r.text == "no interaction listed with brantol"
    assert r.compared_item_ids == ["o1"]
    assert (r.receipts[0].source_version, r.receipts[0].looked_up_at) == ("1", NOW)


async def test_I2_details(directory, interactions):
    r = await run(directory, interactions, "zorvane", ["quellimab"])
    f = r.findings[0]
    assert (f.other_name, f.subject_name, f.severity, f.other_item_id, f.source_id) == (
        "quellimab", "zorvane", "Major", "o1", "fixture-interactions")


async def test_I4_details(directory, interactions):
    r = await run(directory, interactions, "zorvane", ["quellimab", "nembrocin"])
    assert r.unchecked_item_ids == ["o2"]


async def test_I5_details(directory, interactions):
    r = await run(directory, interactions, "zorvane", ["brantol", "nembrocin"])
    assert r.unchecked_item_ids == ["o2"] and r.receipts == []


async def test_I7_I8_text(directory, interactions):
    assert (await run(directory, interactions, "zorvane", ["oduvir"])).text == "the source does not list oduvir"
    assert (await run(directory, interactions, "halcetin", ["prunavir"])).text == \
        "the source does not cover the pair halcetin + prunavir"


async def test_I10_no_source(directory, interactions):
    r = await run(directory, interactions, "zorvane", ["brantol"], source=None)
    assert r.reason is Reason.SOURCE_NOT_INSTALLED and r.text == "no interaction source installed"


async def test_I10_no_directory_reads_drug_name():
    s = await resolve_drug("s", "zorvane", None)
    r = interaction_lock(s, [], object(), list_reliable=True, enabled=True, now=NOW)
    assert r.reason is Reason.SOURCE_NOT_INSTALLED and r.text == "no drug-name source installed"


async def test_I11_unreliable_list_not_checked(directory, interactions):
    r = await run(directory, interactions, "zorvane", ["brantol"], list_reliable=False)
    assert (r.outcome, r.reason) == (N, Reason.PATIENT_LIST_UNRELIABLE)


async def test_I12_unreliable_list_never_hides_a_row(directory, interactions):
    r = await run(directory, interactions, "zorvane", ["quellimab"], list_reliable=False)
    assert r.outcome is F


async def test_I13_turned_off_never_touches_source(directory, interactions):
    class Spy:
        info = interactions.info
        calls = 0

        def __getattr__(self, name):
            def f(*a, **k):
                Spy.calls += 1
            return f

    r = await run(directory, interactions, "zorvane", ["quellimab"], source=Spy(), enabled=False)
    assert (r.outcome, r.reason) == (N, Reason.TURNED_OFF)
    assert Spy.calls == 0


async def test_I14_combination_subject(directory, interactions):
    r = await run(directory, interactions, "Duobrant", ["tessaline"])
    assert r.outcome is F
    assert r.findings[0].subject_name == "mivarex"


async def test_I15_shared_ingredient_dropped(directory, interactions):
    r = await run(directory, interactions, "Zorvex", ["zorvane", "brantol"])
    assert r.outcome is C and r.compared_item_ids == ["o2"]
    r = await run(directory, interactions, "Zorvex", ["zorvane"])
    assert (r.outcome, r.reason) == (N, Reason.NOTHING_TO_COMPARE)


@pytest.mark.parametrize("error", [SourceUnavailable(), ValueError()], ids=["unavailable", "value-error"])
async def test_I16_source_failure(directory, interactions, error):
    r = await run(directory, interactions, "zorvane", ["brantol"], source=FaultySource(interactions, error))
    assert (r.outcome, r.reason) == (N, Reason.SOURCE_ERROR)


async def test_result_text_never_carries_as_written(directory, interactions):
    s = CheckedDrug(item_id="s", as_written="ZORVANE-SECRET", resolved=(await directory.resolve("zorvane")),
                    unresolved_reason=None)
    o = CheckedDrug(item_id="o1", as_written="OTHER-SECRET", resolved=(await directory.resolve("quellimab")),
                    unresolved_reason=None)
    r = interaction_lock(s, [o], interactions, list_reliable=True, enabled=True, now=NOW)
    assert "SECRET" not in r.model_dump_json()


async def test_I17_combination_containing_subject_still_compares_other_ingredient(directory, interactions):
    r = await run(directory, interactions, "tessaline", ["Tessaduo"])
    assert r.outcome is F
    assert r.findings[0].other_name == "mivarex"
    assert r.compared_item_ids == ["o1"]


async def test_I18_shared_ingredient_set_aside_rest_compared(directory, interactions):
    r = await run(directory, interactions, "mivarex", ["Duobrant"])
    assert r.outcome is C
    assert r.text == "no interaction listed with brantol"
    assert r.compared_item_ids == ["o1"]


async def test_I17b_zorvane_vs_zorvane_quellimab_combination_is_not_clear(directory, interactions):
    from app.interlock.locks import CheckedDrug
    from app.interlock.sources import ResolvedDrug
    s = await checked(directory, "s", "zorvane")
    combo = CheckedDrug(item_id="o1", as_written="x", unresolved_reason=None,
                        resolved=ResolvedDrug(keys=("k1", "k2"), names=("zorvane", "quellimab")))
    b = await checked(directory, "o2", "brantol")
    r = interaction_lock(s, [combo, b], interactions, list_reliable=True, enabled=True, now=NOW)
    assert r.outcome is F and r.findings[0].other_name == "quellimab"


async def test_illegal_states_cannot_be_built():
    from pydantic import ValidationError
    from app.interlock.sources import ResolvedDrug
    for keys, names in [((), ()), (("k1",), ())]:
        with pytest.raises(ValidationError):
            ResolvedDrug(keys=keys, names=names)
    ok = ResolvedDrug(keys=("k1",), names=("zorvane",))
    for kw in [{}, {"resolved": ok, "unresolved_reason": Reason.NAME_NOT_RECOGNISED}]:
        with pytest.raises(ValidationError):
            CheckedDrug(item_id="x", as_written="x", **{"resolved": None, "unresolved_reason": None, **kw})


async def test_I19_two_combinations_sharing_an_ingredient(directory, interactions):
    r = await run(directory, interactions, "Duobrant", ["Tessaduo"])
    assert r.outcome is F
    assert (r.findings[0].subject_name, r.findings[0].other_name) == ("mivarex", "tessaline")

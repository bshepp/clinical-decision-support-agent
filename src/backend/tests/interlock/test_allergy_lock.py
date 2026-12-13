import pytest

from app.interlock.locks import CheckedDrug, allergy_lock, resolve_allergies, resolve_drug
from app.interlock.sources import SourceUnavailable
from app.interlock.types import LockKind, Outcome, Reason
from tests.interlock.conftest import NOW, FaultySource, checked

C, F, N = Outcome.CLEAR, Outcome.FLAGGED, Outcome.NOT_CHECKED


async def run(directory, subject, allergies, phrase=None, *, reliable=True, enabled=True, lock_dir="default",
              rec_dir="default", aliases=None):
    s = await checked(directory, "s", subject)
    kw = {} if aliases is None else {"aliases": aliases}
    rec = await resolve_allergies(allergies, phrase, reliable, directory if rec_dir == "default" else rec_dir, **kw)
    return await allergy_lock(s, rec, directory if lock_dir == "default" else lock_dir, enabled=enabled, now=NOW)


ROWS = [
    ("A1", "zorvane", ["tessaline"], None, C, Reason.NO_ALLERGY_MATCH, "no match with the recorded allergies (tessaline)"),
    ("A2", "tessaline", ["tessaline"], None, F, Reason.ALLERGY_MATCH, "matches a recorded allergy (tessaline)"),
    ("A3", "mivarex", ["tessaline"], None, F, Reason.ALLERGY_MATCH,
     "matches a recorded allergy (tessaline, class Vantamides)"),
    ("A4", "mivarex", ["vantamides"], None, F, Reason.ALLERGY_MATCH, "matches a recorded allergy (class Vantamides)"),
    ("A5", "zorvane", ["vantamides"], None, C, Reason.NO_ALLERGY_MATCH, None),
    ("A6", "quellimab", ["vantamides"], None, N, Reason.CLASS_NOT_COVERED,
     "the source has no drug-class data for quellimab"),
    ("A7", "quellimab", ["tessaline"], None, C, Reason.NO_ALLERGY_MATCH, None),
    ("A8", "zorvane", ["shellfish"], None, N, Reason.ALLERGEN_UNRESOLVED, None),
    ("A9", "tessaline", ["shellfish", "tessaline"], None, F, Reason.ALLERGY_MATCH, None),
    ("A10", "zorvane", [], "NKDA", C, Reason.NO_KNOWN_DRUG_ALLERGIES, None),
    ("A11", "zorvane", [], None, N, Reason.NO_ALLERGY_INFORMATION, None),
    ("A12", "zorvane", ["tessaline"], "NKDA", C, Reason.NO_ALLERGY_MATCH, None),
    ("A14", "nembrocin", ["tessaline"], None, N, Reason.NAME_NOT_RECOGNISED, None),
    ("A19", "zorvane", ["NKDA", "none"], None, N, Reason.NO_ALLERGY_INFORMATION, None),
]


@pytest.mark.parametrize("row,subject,allergies,phrase,outcome,reason,text", ROWS, ids=[r[0] for r in ROWS])
async def test_allergy_rows(directory, row, subject, allergies, phrase, outcome, reason, text):
    r = await run(directory, subject, allergies, phrase)
    assert (r.lock, r.outcome, r.reason) == (LockKind.ALLERGY, outcome, reason)
    assert len(r.receipts) == (0 if outcome is N else 1)
    if text is not None:
        assert r.text == text


async def test_A1_receipt(directory):
    r = await run(directory, "zorvane", ["tessaline"])
    assert r.receipts[0].source_id == "fixture-directory"
    assert r.receipts[0].subject == ("k1",)


async def test_A10_receipt_is_the_note(directory):
    r = await run(directory, "zorvane", [], "NKDA")
    assert r.receipts[0].source_id == "patient-note"
    assert r.receipts[0].subject == ("k1",)


async def test_A13_unreliable_list(directory):
    r = await run(directory, "zorvane", ["tessaline"], reliable=False)
    assert (r.outcome, r.reason) == (N, Reason.PATIENT_LIST_UNRELIABLE)
    r = await run(directory, "tessaline", ["tessaline"], reliable=False)
    assert r.outcome is F


async def test_A15_no_directory(directory):
    r = await run(directory, "zorvane", ["tessaline"], lock_dir=None, rec_dir=None)
    assert (r.outcome, r.reason, r.text) == (N, Reason.SOURCE_NOT_INSTALLED, "no allergy source installed")


async def test_A15_record_without_directory_but_lock_with(directory):
    r = await run(directory, "zorvane", ["tessaline"], rec_dir=None)
    assert (r.outcome, r.reason) == (N, Reason.SOURCE_NOT_INSTALLED)


@pytest.mark.parametrize("error", [SourceUnavailable(), ValueError()], ids=["unavailable", "value-error"])
async def test_A16_record_built_with_faulty_directory(directory, error):
    r = await run(directory, "zorvane", ["tessaline"], rec_dir=FaultySource(directory, error))
    assert (r.outcome, r.reason) == (N, Reason.SOURCE_ERROR)


async def test_A16_faulty_directory_inside_the_lock(directory):
    r = await run(directory, "zorvane", ["vantamides"], lock_dir=FaultySource(directory, SourceUnavailable()))
    assert (r.outcome, r.reason) == (N, Reason.SOURCE_ERROR)


async def test_A17_turned_off(directory):
    r = await run(directory, "zorvane", ["tessaline"], enabled=False)
    assert (r.outcome, r.reason) == (N, Reason.TURNED_OFF)


async def test_A18_alias(directory):
    r = await run(directory, "mivarex", ["vanta"], aliases={"vanta": "Vantamides"})
    assert r.outcome is F
    assert 'alias "vanta" -> Vantamides' in r.receipts[0].query


async def test_A19_placeholders_leave_no_allergens(directory):
    rec = await resolve_allergies(["NKDA", "none"], None, True, directory)
    assert rec.allergens == ()


async def test_as_written_never_reaches_results(directory):
    r = await run(directory, "mivarex", ["TESSALINE-SECRET", "Vantamides", "shellfish-SECRET"])
    assert "SECRET" not in r.model_dump_json()
    assert "Vantamides" in r.text
    assert "shellfish" not in r.model_dump_json().lower()


async def test_subject_as_written_never_reaches_results(directory):
    s = CheckedDrug(item_id="s", as_written="SUBJ-SECRET", resolved=await directory.resolve("zorvane"),
                    unresolved_reason=None)
    rec = await resolve_allergies(["tessaline"], None, True, directory)
    r = await allergy_lock(s, rec, directory, enabled=True, now=NOW)
    assert "SECRET" not in r.model_dump_json()

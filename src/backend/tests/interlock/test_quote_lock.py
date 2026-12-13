import ast
from pathlib import Path

import pytest

from app.interlock.locks import normalise_quote, quote_lock, resolve_drug
from app.interlock.sources import SourceUnavailable
from app.interlock.types import Outcome, Reason, digest_of
from tests.interlock.conftest import NOW, FaultySource, StubCorpus

C, F, N = Outcome.CLEAR, Outcome.FLAGGED, Outcome.NOT_CHECKED
APP = Path(__file__).resolve().parents[2] / "app"

ROWS = [
    ("Q1", "g1", "target bp <130/80 for most adults", C, Reason.QUOTE_MATCHES),
    ("Q2", "g1", "Target  BP <130/80\nfor most adults.", C, Reason.QUOTE_MATCHES),
    ("Q3", "g1", "Use a thiazide - or an ACE inhibitor - first line.", C, Reason.QUOTE_MATCHES),
    ("Q4", "g1", "Target BP <130/80 for most adults.", C, Reason.QUOTE_MATCHES),
    ("Q5", "g1", "Target BP <140/90 for most adults.", F, Reason.QUOTE_NOT_IN_ENTRY),
    ("Q6", "g1", "Target BP ... first line for most adults", F, Reason.QUOTE_NOT_IN_ENTRY),
    ("Q7", "g1", "Target BP <130/80", N, Reason.QUOTE_TOO_SHORT),
    ("Q11", "g1", "arget BP <130/80 for most adults.", F, Reason.QUOTE_NOT_IN_ENTRY),
    ("Q12", "g1", "Target BP <130/80 for most adult", F, Reason.QUOTE_NOT_IN_ENTRY),
    ("Q13", "g2", "indicated in non-pregnant adults with untreated hypertension.", F, Reason.QUOTE_NOT_IN_ENTRY),
    ("Q14", "g2", "pregnant adults with untreated hypertension.", F, Reason.QUOTE_NOT_IN_ENTRY),
    ("Q15", "g2", "Contraindicated in non-pregnant adults with untreated hypertension", C, Reason.QUOTE_MATCHES),
    ("Q16", "g3", "Keep the dose below 7", F, Reason.QUOTE_NOT_IN_ENTRY),
    ("Q17", "g3", "mg in adults who can", F, Reason.QUOTE_NOT_IN_ENTRY),
    ("Q18", "g3", "Keep the dose below 7.5 mg in adults who can\u2019t tolerate more", C, Reason.QUOTE_MATCHES),
    ("Q8", "nope", "Target BP <130/80 for most adults.", N, Reason.ENTRY_NOT_FOUND),
]


@pytest.mark.parametrize("row,cited,quote,outcome,reason", ROWS, ids=[r[0] for r in ROWS])
def test_quote_rows(row, cited, quote, outcome, reason):
    r = quote_lock(cited, quote, StubCorpus(), unavailable=None, now=NOW)
    assert (r.outcome, r.reason) == (outcome, reason)
    assert len(r.receipts) == (0 if outcome is N else 1)


def test_Q1_details():
    r = quote_lock("g1", "target bp <130/80 for most adults", StubCorpus(), unavailable=None, now=NOW)
    assert r.text == "found word for word in entry g1"
    assert r.receipts[0].source_id == "fixture-corpus"
    assert r.receipts[0].subject == ("g1", digest_of(normalise_quote("target bp <130/80 for most adults")))


def test_Q5_text():
    r = quote_lock("g1", "Target BP <140/90 for most adults.", StubCorpus(), unavailable=None, now=NOW)
    assert r.text == "a statement attributed to Fixture Guideline was not found in it"


def test_cited_id_never_reaches_results():
    r = quote_lock("SECRET-ID", "Target BP <130/80 for most adults.", StubCorpus(), unavailable=None, now=NOW)
    assert "SECRET" not in r.model_dump_json()


def test_normalise_quote_does_only_what_is_specified():
    assert normalise_quote("‘A’ “B” – —  C\n") == "'a' \"b\" - - c"
    assert normalise_quote("a.b,c") == "a.b,c"


@pytest.mark.parametrize("unavailable,corpus,reason", [
    (Reason.RETRIEVAL_FAILED, None, Reason.RETRIEVAL_FAILED),
    (Reason.TURNED_OFF, None, Reason.TURNED_OFF),
    (None, None, Reason.SOURCE_NOT_INSTALLED),
    (Reason.TURNED_OFF, "corpus", Reason.TURNED_OFF),
], ids=["Q9-retrieval", "Q9-off", "Q9-not-installed", "Q9-unavailable-wins"])
def test_Q9_unavailable(unavailable, corpus, reason):
    r = quote_lock("g1", "Target BP <130/80 for most adults.", StubCorpus() if corpus else None,
                   unavailable=unavailable, now=NOW)
    assert (r.outcome, r.reason) == (N, reason)


@pytest.mark.parametrize("error", [SourceUnavailable(), ValueError()], ids=["unavailable", "value-error"])
def test_Q10_faulty_corpus(error):
    r = quote_lock("g1", "Target BP <130/80 for most adults.", FaultySource(StubCorpus(), error),
                   unavailable=None, now=NOW)
    assert (r.outcome, r.reason) == (N, Reason.SOURCE_ERROR)


# ---- structural tests --------------------------------------------------------

def test_receipt_is_only_built_in_locks():
    offenders = []
    for path in APP.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if name == "Receipt" and path.relative_to(APP).as_posix() != "interlock/locks.py":
                    offenders.append(f"{path}:{node.lineno}")
    assert offenders == []


def test_interlock_package_stands_alone():
    offenders = []
    for path in (APP / "interlock").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > 1:
                    offenders.append(f"{path}: relative import above the package")
                if node.level == 0 and node.module:
                    mods = [node.module]
            for m in mods:
                if (m == "app" or m.startswith("app.")) and not (m == "app.interlock" or m.startswith("app.interlock.")):
                    offenders.append(f"{path}: {m}")
    assert offenders == []


async def test_resolve_drug_reasons(directory):
    assert (await resolve_drug("x", "zorvane", None)).unresolved_reason is Reason.SOURCE_NOT_INSTALLED
    for err in (SourceUnavailable(), ValueError()):
        d = await resolve_drug("x", "zorvane", FaultySource(directory, err))
        assert d.unresolved_reason is Reason.SOURCE_ERROR and d.resolved is None
    assert (await resolve_drug("x", "nembrocin", directory)).unresolved_reason is Reason.NAME_NOT_RECOGNISED
    z = await resolve_drug("x", "  Zorvex ", directory)
    assert z.resolved.keys == ("k1",) and z.unresolved_reason is None
    assert z.as_written == "  Zorvex "

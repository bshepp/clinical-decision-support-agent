"""The bundled corpus as a quote source, retrieval ids, and the source registry."""
from __future__ import annotations

import inspect
import shutil

import pytest

from app.interlock.locks import PATIENT_NOTE_SOURCE
from app.interlock.sources import SourceUnavailable
from app.sources.guidelines import GuidelineCorpus
from app.sources.registry import Outage, load_sources, with_outage
from app.tools.guideline_retrieval import excerpts_from_query_result
from app.sources.table import TableDrugDirectory
from tests.interlock.conftest import FIXTURES


def test_corpus_reads_the_bundled_entries():
    c = GuidelineCorpus()
    assert len(c.entries()) == 62
    assert c.get("cardio-001").title == "AHA/ACC Hypertension Guidelines (2017)"
    assert c.get("nope") is None
    assert "summaries written for this project" in c.info.standing
    assert c.info.id == "demo-guideline-corpus"
    assert len(c.info.version) == 12


def test_excerpts_carry_the_guideline_id():
    results = {"documents": [["text a"]], "distances": [[0.25]],
               "metadatas": [[{"title": "T", "source": "S", "url": "", "guideline_id": "cardio-001"}]]}
    excerpts = excerpts_from_query_result(results)
    assert excerpts[0].guideline_id == "cardio-001"
    assert excerpts[0].relevance_score == 0.75


def test_excerpts_from_an_empty_result():
    assert excerpts_from_query_result({"documents": [[]], "distances": [[]], "metadatas": [[]]}) == []
    assert excerpts_from_query_result({}) == []


def test_nothing_installed(tmp_path):
    s = load_sources(tmp_path, offline=True)
    assert (s.interactions, s.directory) == (None, None)
    assert s.scanner.vocabulary_size == 0 and s.corpus is not None


def test_installed_table_is_loaded(tmp_path):
    (tmp_path / "ddinter").mkdir()
    shutil.copy(FIXTURES / "fixture_interactions.json", tmp_path / "ddinter" / "index.json")
    s = load_sources(tmp_path, offline=True)
    assert s.interactions.knows("k1")
    assert s.scanner.vocabulary_size > 0


def test_a_table_that_fails_to_load_gives_none(tmp_path):
    (tmp_path / "ddinter").mkdir()
    (tmp_path / "ddinter" / "index.json").write_text("{not json", encoding="utf-8")
    assert load_sources(tmp_path, offline=True).interactions is None


def test_infos_lists_installed_sources_then_the_patient_note(sources):
    assert sources.infos() == [sources.directory.info, sources.interactions.info,
                               sources.corpus.info, PATIENT_NOTE_SOURCE]


def test_no_outage_returns_the_set_unchanged(sources):
    assert with_outage(sources, None) is sources


def test_outage_of_a_source_not_installed_leaves_it_none(tmp_path):
    s = load_sources(tmp_path, offline=True)
    assert with_outage(s, Outage.NAMES).directory is None
    assert with_outage(s, Outage.INTERACTIONS).interactions is None


@pytest.mark.parametrize("outage", list(Outage))
async def test_outage_makes_that_source_unavailable_and_leaves_the_rest(sources, outage):
    broken = with_outage(sources, outage)
    calls = {Outage.NAMES: lambda: broken.directory.resolve("zorvane"),
             Outage.INTERACTIONS: lambda: broken.interactions.rows("k1", "k2"),
             Outage.GUIDELINES: lambda: broken.corpus.get("g1")}
    with pytest.raises(SourceUnavailable):
        result = calls[outage]()
        if inspect.isawaitable(result):
            await result
    assert broken.infos() == sources.infos()


def test_a_directory_table_in_the_rxnav_folder_replaces_rxnav(tmp_path):
    (tmp_path / "rxnav").mkdir()
    shutil.copy(FIXTURES / "fixture_directory.json", tmp_path / "rxnav" / "directory.json")
    s = load_sources(tmp_path, offline=True)
    assert isinstance(s.directory, TableDrugDirectory)
    assert s.directory.info.id == "fixture-directory"
    assert s.scanner.vocabulary_size > 0
    # with no meta.json beside it, offline mode would otherwise have given no directory at all
    assert not (tmp_path / "rxnav" / "meta.json").exists()


def test_a_directory_table_that_fails_to_load_is_not_silently_replaced_by_rxnav(tmp_path):
    (tmp_path / "rxnav").mkdir()
    (tmp_path / "rxnav" / "directory.json").write_text("{not json", encoding="utf-8")
    assert load_sources(tmp_path, offline=True).directory is None

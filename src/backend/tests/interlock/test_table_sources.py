import pytest

from app.interlock.sources import SourceUnavailable
from app.sources.table import TableInteractionSource


def test_covers_needs_both_known_and_one_home(interactions):
    assert interactions.covers("k1", "k3") is True
    assert interactions.covers("k7", "k8") is False      # both known, neither home
    assert interactions.covers("k1", "k6") is False      # k6 not in the source
    assert interactions.knows("k6") is False


def test_rows_are_symmetric(interactions):
    assert [r.level for r in interactions.rows("k2", "k1")] == ["Major"]
    assert interactions.rows("k1", "k3") == []
    assert {"zorvane", "calder sodium"} <= set(interactions.names())


async def test_resolve_is_case_insensitive_and_trims(directory):
    assert (await directory.resolve("  Zorvane ")).keys == ("k1",)


async def test_brand_resolves_to_its_ingredient(directory):
    r = await directory.resolve("Zorvex")
    assert (r.keys, r.names) == (("k1",), ("zorvane",))


async def test_combination_resolves_to_every_ingredient(directory):   # Review Focus 1
    r = await directory.resolve("Duobrant")
    assert (r.keys, r.names) == (("k3", "k4"), ("brantol", "mivarex"))


async def test_unknown_name_is_none(directory):
    assert await directory.resolve("nembrocin") is None


async def test_class_data_distinguishes_none_listed_from_no_data(directory):
    assert await directory.drug_classes("k1") == []
    assert await directory.drug_classes("k2") is None
    assert [c.id for c in await directory.resolve_class("Vantamides")] == ["c1"]


def test_known_names_include_ingredients_and_brands(directory):
    assert {"zorvane", "calder sodium", "zorvex", "duobrant"} <= set(directory.known_names())


def test_malformed_table_is_unavailable(tmp_path):
    p = tmp_path / "bad.json"; p.write_text('{"drugs": 3}', encoding="utf-8")
    with pytest.raises(SourceUnavailable):
        TableInteractionSource(p)


def test_rows_are_found_without_walking_the_table(interactions):
    wanted = interactions.rows("k1", "k2")
    interactions._rows = []                # the flat list is no longer what lookups read
    assert interactions.rows("k2", "k1") == wanted and wanted

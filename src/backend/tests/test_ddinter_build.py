"""The DDInter index builder: pure, offline, small invented CSV files."""
import csv
import json

import pytest

from app.sources.ddinter_build import (DDINTER_HEADER, DDInterRow, build_index, home_files,
                                       read_category_file)
from app.sources.table import TableInteractionSource


def _csv(tmp_path, letter, header=None, rows=()):
    path = tmp_path / f"ddinter_downloads_code_{letter}.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header if header is not None else DDINTER_HEADER)
        writer.writerows(rows)
    return path


def _row(a, b, level="Major"):
    return DDInterRow(id_a=a, name_a=a, id_b=b, name_b=b, level=level)


def test_header_must_match_exactly(tmp_path):
    p = _csv(tmp_path, "A", header=["Drug_A", "Drug_B", "Level"], rows=[])
    with pytest.raises(ValueError):
        read_category_file(p)


def test_category_file_is_read_with_its_bom(tmp_path):
    p = _csv(tmp_path, "A", rows=[["D1", "alpha", "D2", "beta", "Moderate"]])
    assert read_category_file(p) == [DDInterRow("D1", "alpha", "D2", "beta", "Moderate")]


def test_row_with_the_wrong_width_is_refused(tmp_path):
    p = _csv(tmp_path, "A", rows=[["D1", "alpha", "D2"]])
    with pytest.raises(ValueError):
        read_category_file(p)


def test_home_file_is_the_one_that_holds_every_row_for_a_drug():
    files = {"A": [_row("x", "y"), _row("x", "z")], "B": [_row("y", "z"), _row("x", "y")]}
    assert home_files(files) == {"x": {"A"}, "y": {"B"}, "z": set()}


def test_home_needs_the_atc_letter_to_agree():
    files = {"A": [_row("x", "y")]}
    index = build_index(files, {"x": "k1", "y": "k2"}, {"x": {"A"}, "y": {"C"}},
                        fetched_on="2026-11-30", file_digests={})
    assert (index["drugs"]["k1"]["home"], index["drugs"]["k2"]["home"]) == (True, False)


def test_unresolved_drugs_and_their_rows_are_left_out():
    index = build_index({"A": [_row("x", "y"), _row("x", "z")]},
                        {"x": "k1", "y": "k2", "z": None},
                        {"x": {"A"}, "y": set(), "z": set()},
                        fetched_on="2026-11-30", file_digests={})
    assert set(index["drugs"]) == {"k1", "k2"} and len(index["rows"]) == 1


def test_a_row_whose_two_drugs_share_a_key_is_dropped():
    index = build_index({"A": [_row("x1", "x2"), _row("x1", "y")]},
                        {"x1": "k1", "x2": "k1", "y": "k2"},
                        {"x1": {"A"}, "x2": set(), "y": set()},
                        fetched_on="d", file_digests={})
    assert [(r["a"], r["b"]) for r in index["rows"]] == [("k1", "k2")]


def test_shared_key_is_home_only_if_every_member_is():
    files = {"A": [_row("x1", "y")], "B": [_row("x2", "y"), _row("x2", "w")]}
    index = build_index(files, {"x1": "k1", "x2": "k1", "y": "k2", "w": "k3"},
                        {"x1": {"A"}, "x2": {"C"}, "y": set(), "w": set()},
                        fetched_on="d", file_digests={})
    assert index["drugs"]["k1"]["home"] is False


def test_rows_keep_ddinter_names_and_the_same_pair_is_not_repeated():
    row = DDInterRow("x", "Alpha", "y", "Beta", "Minor")
    flipped = DDInterRow("y", "Beta", "x", "Alpha", "Minor")
    index = build_index({"A": [row], "B": [flipped]}, {"x": "k1", "y": "k2"},
                        {"x": set(), "y": set()}, fetched_on="d", file_digests={})
    assert index["rows"] == [{"a": "k1", "b": "k2", "a_name": "Alpha", "b_name": "Beta",
                              "level": "Minor"}]


def test_built_index_loads_as_a_table_source(tmp_path):
    index = build_index({"A": [_row("x", "y", level="Major")]}, {"x": "k1", "y": "k2"},
                        {"x": {"A"}, "y": set()}, fetched_on="2026-11-30", file_digests={})
    path = tmp_path / "index.json"
    path.write_text(json.dumps(index), encoding="utf-8")
    source = TableInteractionSource(path)
    assert source.covers("k1", "k2") and [r.level for r in source.rows("k2", "k1")] == ["Major"]
    assert "not the whole database" in source.info.standing
    assert "not listed" not in source.info.standing


def test_standing_names_the_unlisted_category_files():
    index = build_index({"A": [_row("x", "y")], "N": [_row("x", "z")], "C": [_row("x", "w")]},
                        {"x": "k1", "y": "k2", "z": "k3", "w": "k4"},
                        {"x": {"A"}, "y": set(), "z": set(), "w": set()},
                        fetched_on="2026-12-12", file_digests={})
    assert index["info"]["standing"].endswith(
        " Category files served by the site but not listed on its download page: C, N.")
    assert index["info"]["version"] == "downloaded 2026-12-12, categories ACN, 3 pairs"

"""Build the interaction table from the DDInter bulk download files. Pure: no network.

DDInter ids are mapped to RxNorm ingredient keys by the caller. A drug counts as
"home" in a file when that file holds every row that mentions it (the site's
category files are per-drug-category, so a complete row set means DDInter lists
that drug's interactions in full) and the drug's ATC first letter agrees with the
file's category letter. Only for a home drug does a missing row mean "no
interaction listed".
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

LISTED_CATEGORIES = "ABDHLPRV"
UNLISTED_CATEGORIES = "CGJMNS"
ALL_CATEGORIES = "ABCDGHJLMNPRSV"
DDINTER_URL = ("https://ddinter2.scbdd.com/static/media/download/"
               "ddinter_downloads_code_{letter}.csv")
DDINTER_HEADER = ["DDInterID_A", "Drug_A", "DDInterID_B", "Drug_B", "Level"]
PUBLISHED_PAIR_COUNT = 302516


@dataclass(frozen=True)
class DDInterRow:
    id_a: str
    name_a: str
    id_b: str
    name_b: str
    level: str


def read_category_file(path: Path) -> list[DDInterRow]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != DDINTER_HEADER:
            raise ValueError(f"{Path(path).name}: unexpected header {header!r}")
        rows: list[DDInterRow] = []
        for number, record in enumerate(reader, start=2):
            if not record:
                continue
            if len(record) != len(DDINTER_HEADER):
                raise ValueError(f"{Path(path).name}: line {number} has {len(record)} fields")
            rows.append(DDInterRow(*(field.strip() for field in record)))
    return rows


def _pair(row: DDInterRow) -> frozenset[str]:
    return frozenset((row.id_a, row.id_b))


def home_files(files: Mapping[str, Sequence[DDInterRow]]) -> dict[str, set[str]]:
    """For each DDInter id, the letters whose file holds every row mentioning that id."""
    wanted: dict[str, set[tuple[frozenset[str], str]]] = {}
    held: dict[str, dict[str, set[tuple[frozenset[str], str]]]] = {}
    for letter, rows in files.items():
        for row in rows:
            item = (_pair(row), row.level)
            for ident in (row.id_a, row.id_b):
                wanted.setdefault(ident, set()).add(item)
                held.setdefault(ident, {}).setdefault(letter, set()).add(item)
    return {ident: {letter for letter, items in held[ident].items() if items >= need}
            for ident, need in wanted.items()}


def build_index(files: Mapping[str, Sequence[DDInterRow]],
                key_of: Mapping[str, Optional[str]],
                atc_letters: Mapping[str, set[str]], *,
                fetched_on: str, file_digests: Mapping[str, str]) -> dict[str, Any]:
    homes = home_files(files)
    names: dict[str, str] = {}
    members: dict[str, set[str]] = {}
    ident_names: dict[str, str] = {}
    for letter in sorted(files):
        for row in files[letter]:
            ident_names.setdefault(row.id_a, row.name_a)
            ident_names.setdefault(row.id_b, row.name_b)
    for ident in sorted(ident_names):
        key = key_of.get(ident)
        if key is None:
            continue
        members.setdefault(key, set()).add(ident)
        names.setdefault(key, ident_names[ident])

    def is_home(ident: str) -> bool:
        return bool(homes.get(ident, set()) & atc_letters.get(ident, set()))

    drugs = {key: {"name": names[key], "home": all(is_home(i) for i in idents)}
             for key, idents in sorted(members.items())}

    rows: list[dict[str, str]] = []
    seen: set[tuple[frozenset[str], str]] = set()
    for letter in sorted(files):
        for row in files[letter]:
            ka, kb = key_of.get(row.id_a), key_of.get(row.id_b)
            if ka is None or kb is None or ka == kb:
                continue
            marker = (frozenset((ka, kb)), row.level)
            if marker in seen:
                continue
            seen.add(marker)
            rows.append({"a": ka, "b": kb, "a_name": row.name_a, "b_name": row.name_b,
                         "level": row.level})

    letters = "".join(sorted(files))
    unlisted = sorted(set(letters) & set(UNLISTED_CATEGORIES))
    standing = (f"DDInter bulk download: {len(rows)} pairs over {len(drugs)} drugs, severity "
                f"level only. The DDInter 2.0 paper reports about {PUBLISHED_PAIR_COUNT} "
                f"pairs, so this is not the whole database. Not clinically certified.")
    if unlisted:
        standing += (" Category files served by the site but not listed on its download "
                     f"page: {', '.join(unlisted)}.")
    return {
        "info": {
            "id": "ddinter-bulk",
            "version": f"downloaded {fetched_on}, categories {letters}, {len(rows)} pairs",
            "licence": ("non-commercial; the site states both CC BY-NC-SA 4.0 and all rights "
                        "reserved; never redistributed by this project"),
            "standing": standing,
            "attribution": None,
        },
        "drugs": drugs,
        "rows": rows,
        "file_digests": dict(file_digests),
    }

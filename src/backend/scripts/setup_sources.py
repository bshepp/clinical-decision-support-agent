"""One networked install: DDInter category files, the RxNav name list, the interaction index.

Run from src/backend:  venv/Scripts/python.exe -I scripts/setup_sources.py [--sources-dir PATH]
Safe to rerun: downloads already present are kept and every RxNav answer is cached.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

from app.config import settings  # noqa: E402
from app.interlock.scan import ALLERGY_CLASS_ALIASES  # noqa: E402
from app.interlock.sources import SourceUnavailable  # noqa: E402
from app.sources.ddinter_build import (ALL_CATEGORIES, DDINTER_URL, PUBLISHED_PAIR_COUNT,  # noqa: E402
                                       bare_name, build_index, match_name, read_category_file)
from app.sources.rxnav import RxNavDirectory  # noqa: E402

CASES_DIR = Path(__file__).resolve().parent.parent / "app" / "demo" / "cases"
RETRIES = 4


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def download_files(raw: Path) -> dict[str, str]:
    """Fetch the fourteen category files into raw/; returns sha256 per letter."""
    raw.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    with httpx.Client(timeout=120.0, follow_redirects=False) as client:
        for letter in ALL_CATEGORIES:
            target = raw / f"ddinter_downloads_code_{letter}.csv"
            if not target.exists():
                part = raw / f"ddinter_downloads_code_{letter}.csv.part"
                try:
                    response = client.get(DDINTER_URL.format(letter=letter))
                except httpx.HTTPError as exc:
                    sys.exit(f"download of category {letter} failed: {type(exc).__name__}")
                if response.status_code != 200:
                    sys.exit(f"download of category {letter} failed: HTTP {response.status_code}")
                part.write_bytes(response.content)
                try:
                    if not read_category_file(part):
                        raise ValueError("the file has the right header and no rows")
                except (ValueError, OSError, UnicodeDecodeError) as exc:
                    part.unlink(missing_ok=True)
                    sys.exit(f"category {letter}: downloaded file is not a DDInter file: {exc}")
                os.replace(part, target)
                print(f"downloaded category {letter}", flush=True)
            digests[letter] = hashlib.sha256(target.read_bytes()).hexdigest()
    return digests


async def _retry(make):
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            return await make()
        except SourceUnavailable as exc:
            last = exc
            await asyncio.sleep(2 * (attempt + 1))
    raise last  # type: ignore[misc]


def _case_terms() -> tuple[set[str], set[str]]:
    """Drug names and allergies named in the demo cases (empty if the folder is not there)."""
    drugs: set[str] = set()
    allergies: set[str] = set()
    if not CASES_DIR.is_dir():
        return drugs, allergies

    def take(value, into: set[str]) -> None:
        if isinstance(value, str):
            into.add(value)
        elif isinstance(value, dict):
            if isinstance(value.get("name"), str):
                into.add(value["name"])
        elif isinstance(value, list):
            for item in value:
                take(item, into)

    def walk(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                lowered = str(key).lower()
                if "allerg" in lowered:
                    take(value, allergies)
                elif "medication" in lowered or lowered in ("drug", "drugs", "meds"):
                    take(value, drugs)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for case in sorted(CASES_DIR.glob("*.json")):
        try:
            walk(json.loads(case.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return drugs, allergies


async def main(sources_dir: Path) -> int:
    ddinter = sources_dir / "ddinter"
    digests = download_files(ddinter / "raw")
    files = {letter: read_category_file(ddinter / "raw" / f"ddinter_downloads_code_{letter}.csv")
             for letter in ALL_CATEGORIES}

    directory = RxNavDirectory(sources_dir / "rxnav")
    today = date.today().isoformat()
    version = await _retry(directory.fetch_version)
    if not version:
        print("RxNorm version is empty; refusing to write meta.json", file=sys.stderr)
        return 1
    names = await _retry(directory.fetch_names)
    listed = sorted({n.strip() for n in names if n.strip()})
    if not listed:
        print("RxNav returned no names; refusing to write an empty names.json", file=sys.stderr)
        return 1
    _atomic_write(sources_dir / "rxnav" / "meta.json",
                  json.dumps({"rxnorm_version": version, "set_up_on": today}))
    _atomic_write(sources_dir / "rxnav" / "names.json", json.dumps(listed))

    ident_name: dict[str, str] = {}
    for rows in files.values():
        for row in rows:
            ident_name.setdefault(row.id_a, row.name_a)
            ident_name.setdefault(row.id_b, row.name_b)
    key_of: dict[str, str | None] = {}
    atc: dict[str, set[str]] = {}
    via_bare: list[str] = []
    total = len(ident_name)
    for n, (ident, name) in enumerate(sorted(ident_name.items()), start=1):
        key_of[ident], atc[ident] = await _retry(lambda: match_name(directory, name))
        if key_of[ident] is not None and bare_name(name) is not None:
            if await _retry(lambda: directory.resolve(name)) is None:   # cached answer
                via_bare.append(name)
        if n % 250 == 0:
            print(f"resolved {n}/{total}", flush=True)

    index = build_index(files, key_of, atc, fetched_on=today, file_digests=digests)
    _atomic_write(ddinter / "index.json", json.dumps(index))

    case_drugs, case_allergies = _case_terms()
    for name in sorted(case_drugs | case_allergies):
        resolved = await _retry(lambda: directory.resolve(name))
        if resolved:
            for key in resolved.keys:
                await _retry(lambda: directory.drug_classes(key))
    for target in sorted(case_allergies | set(ALLERGY_CLASS_ALIASES.values())):
        await _retry(lambda: directory.resolve_class(target))

    unresolved = sorted(name for ident, name in ident_name.items() if key_of[ident] is None)
    homes = sum(1 for d in index["drugs"].values() if d["home"])
    print(f"files installed: {len(digests)}")
    print(f"pairs: {len(index['rows'])}")
    print(f"drugs: {len(index['drugs'])}")
    print(f"home drugs: {homes}")
    print(f"DDInter names matched through their bare name: {len(via_bare)}")
    for name in sorted(via_bare):
        print(f"  {name}")
    print(f"DDInter names that did not resolve: {len(unresolved)}")
    for name in unresolved[:20]:
        print(f"  {name}")
    print(f"pairs left out: {index['pairs_left_out']}")
    print(f"Published total is about {PUBLISHED_PAIR_COUNT} pairs; "
          f"this install has {len(index['rows'])}.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources-dir", default=settings.sources_dir)
    args = parser.parse_args()
    sys.exit(asyncio.run(main(Path(args.sources_dir))))

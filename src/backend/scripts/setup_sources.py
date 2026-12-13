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


async def _run_case(case, sources) -> list[str]:
    """Run one bundled demo case through the real pipeline; returns the item names whose
    lookups could not reach a source (empty when every lookup was answered)."""
    from app.agent.orchestrator import Orchestrator
    from app.demo.loader import ScriptedRetrieval
    from app.interlock.types import Reason
    from app.models.schemas import CaseSubmission
    from app.services.scripted import ScriptedMedGemma
    from app.sources.guidelines import GuidelineCorpus

    orchestrator = Orchestrator(model=ScriptedMedGemma(case.responses), sources=sources)
    orchestrator.guideline_retrieval = ScriptedRetrieval(
        GuidelineCorpus(), case.retrieved_guideline_ids)
    submission = CaseSubmission(patient_text=case.patient_text)
    async for _ in orchestrator.run(submission):
        pass
    report = orchestrator.get_result()
    if report is None:
        return [case.case_id]
    c = report.checks
    unreached = [i.as_written for i in c.held + c.released + c.current_medications + c.mentions
                 if any(k.reason is Reason.SOURCE_ERROR for k in i.checks)]
    return unreached


async def warm_demo_cases(sources_dir: Path) -> dict[str, list[str]]:
    """Run each bundled demo case once with the online directory, so that every name a run
    looks up is cached and the cases then run offline. An unreached lookup is retried; the
    cache keeps what already succeeded. Returns the cases that still had unreached lookups,
    with the item names, so the caller can exit non-zero."""
    from app.demo.loader import list_demo_cases
    from app.sources.registry import load_sources

    failed: dict[str, list[str]] = {}
    for case in list_demo_cases():
        for attempt in range(RETRIES):
            sources = load_sources(sources_dir, offline=False)
            unreached = await _run_case(case, sources)
            if not unreached:
                print(f"cached the lookups of demo case {case.case_id}", flush=True)
                break
            await asyncio.sleep(2 * (attempt + 1))
        else:
            failed[case.case_id] = unreached
            print(f"demo case {case.case_id}: lookups still unreached for {unreached}; rerun",
                  file=sys.stderr)
    return failed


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

    for target in sorted(set(ALLERGY_CLASS_ALIASES.values())):
        await _retry(lambda: directory.resolve_class(target))
    failed = await warm_demo_cases(sources_dir)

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
    if failed:
        print(f"demo cases not fully cached: {', '.join(sorted(failed))}; rerun this script",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources-dir", default=settings.sources_dir)
    args = parser.parse_args()
    sys.exit(asyncio.run(main(Path(args.sources_dir))))

"""RxNav drug directory: the U.S. National Library of Medicine's public API, with a disk cache.

Safety rule: a lookup that failed (timeout, bad status, malformed body) is always
SourceUnavailable and is never written to the cache. Only HTTP 200 answers with the
expected shape are cached, including the valid "not recognised" / "nothing listed" answers.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

import httpx

from app.config import settings
from app.interlock.sources import ClassRef, ResolvedDrug, SourceUnavailable
from app.interlock.types import SourceInfo

NLM_ATTRIBUTION = (
    "This product uses publicly available data from the U.S. National Library of Medicine "
    "(NLM), National Institutes of Health, Department of Health and Human Services; NLM is "
    "not responsible for the product and does not endorse or recommend this or any other "
    "product."
)

T = TypeVar("T")
_DIGITS = re.compile(r"[0-9]+")


def _bad(what: str) -> SourceUnavailable:
    return SourceUnavailable(f"RxNav answer malformed: {what}")


def _digits(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _DIGITS.fullmatch(value):
        raise _bad(f"{what} is not a numeric id")
    return value


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _bad(f"{what} is not text")
    return value


def _dict(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _bad(f"{what} is not an object")
    return value


def _list(value: Any, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise _bad(f"{what} is not a list")
    return value


def _parse_concept_id(data: dict[str, Any]) -> Optional[str]:
    group = _dict(data.get("idGroup"), "idGroup")
    if "rxnormId" not in group:
        return None
    ids = _list(group["rxnormId"], "rxnormId")
    if not ids:
        return None
    return _digits(ids[0], "rxnormId")


def _parse_ingredients(data: dict[str, Any]) -> list[tuple[str, str]]:
    group = _dict(data.get("relatedGroup"), "relatedGroup")
    found: dict[str, str] = {}
    for concept_group in _list(group.get("conceptGroup", []), "conceptGroup"):
        props = _dict(concept_group, "conceptGroup entry").get("conceptProperties", [])
        for prop in _list(props, "conceptProperties"):
            prop = _dict(prop, "conceptProperties entry")
            found[_digits(prop.get("rxcui"), "ingredient rxcui")] = _text(
                prop.get("name"), "ingredient name")
    return sorted(found.items())


def _parse_drug_classes(data: dict[str, Any]) -> list[ClassRef]:
    if not data:
        return []
    info = _dict(data.get("rxclassDrugInfoList"), "rxclassDrugInfoList")
    refs: list[ClassRef] = []
    for entry in _list(info.get("rxclassDrugInfo", []), "rxclassDrugInfo"):
        item = _dict(_dict(entry, "rxclassDrugInfo entry").get("rxclassMinConceptItem"),
                     "rxclassMinConceptItem")
        refs.append(ClassRef(id=_text(item.get("classId"), "classId"),
                             name=_text(item.get("className"), "className")))
    return refs


def _parse_chem_classes(data: dict[str, Any]) -> list[ClassRef]:
    if not data:
        return []
    listing = _dict(data.get("rxclassMinConceptList"), "rxclassMinConceptList")
    refs: list[ClassRef] = []
    for entry in _list(listing.get("rxclassMinConcept", []), "rxclassMinConcept"):
        entry = _dict(entry, "rxclassMinConcept entry")
        if entry.get("classType") == "CHEM":
            refs.append(ClassRef(id=_text(entry.get("classId"), "classId"),
                                 name=_text(entry.get("className"), "className")))
    return refs


def _parse_atc(data: dict[str, Any]) -> set[str]:
    return {ref.id[0].upper() for ref in _parse_drug_classes(data)}


def _parse_version(data: dict[str, Any]) -> str:
    return _text(data.get("version"), "version")


def _parse_names(data: dict[str, Any]) -> list[str]:
    group = _dict(data.get("minConceptGroup"), "minConceptGroup")
    concepts = _list(group.get("minConcept", []), "minConcept")
    names: list[str] = []
    for concept in concepts:
        concept = _dict(concept, "minConcept entry")
        name = _text(concept.get("name"), "concept name").strip()
        tty = concept.get("tty")
        # ingredients and brands of four or more characters (the scanner's minimum), nothing else
        if tty in ("IN", "BN") and len(name) >= 4:
            names.append(name)
    return names


class RxNavDirectory:
    def __init__(self, cache_dir: Path, *, client: Optional[httpx.AsyncClient] = None,
                 base_url: str = settings.rxnorm_base_url,
                 timeout: float = settings.source_timeout_seconds,
                 offline: bool = False, min_interval: float = 0.06) -> None:
        self._dir = Path(cache_dir)
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._offline = offline
        self._min_interval = min_interval
        self._last_call = 0.0
        self._gate = asyncio.Lock()
        self.info = SourceInfo(
            id="rxnav",
            version=self._read_version(),
            licence="public (NLM terms of service)",
            standing=("public reference data from the U.S. National Library of Medicine, "
                      "read through its API; not clinically certified for this use. "
                      "Drug classes are what RxClass lists under its MED-RT contraindicated-class "
                      "and DailyMed chemical-structure relations; a drug that belongs to a class "
                      "can be missing from them."),
            attribution=NLM_ATTRIBUTION,
        )

    def _read_version(self) -> str:
        try:
            meta = json.loads((self._dir / "meta.json").read_text(encoding="utf-8"))
            version = meta["rxnorm_version"]
        except (OSError, ValueError, KeyError, TypeError):
            return "not set up"
        return version if isinstance(version, str) and version else "not set up"

    # -- the directory protocol -------------------------------------------------

    async def resolve(self, name: str) -> Optional[ResolvedDrug]:
        name = name.strip()
        if not name:
            return None
        rxcui = await self._get("/rxcui.json", {"name": name, "search": "2"},
                                _parse_concept_id)
        if rxcui is None:
            return None
        ingredients = await self._get(f"/rxcui/{rxcui}/related.json", {"tty": "IN"},
                                      _parse_ingredients)
        if not ingredients:
            return None
        return ResolvedDrug(keys=tuple(k for k, _ in ingredients),
                            names=tuple(n for _, n in ingredients))

    async def resolve_class(self, name: str) -> list[ClassRef]:
        name = name.strip()
        if not name:
            return []
        return await self._get("/rxclass/class/byName.json", {"className": name},
                               _parse_chem_classes)

    async def drug_classes(self, key: str) -> Optional[list[ClassRef]]:
        key = _digits(key, "ingredient key")
        merged: dict[str, ClassRef] = {}
        for source, rela in (("MEDRT", "ci_chemclass"),
                             ("DAILYMED", "has_chemical_structure")):
            refs = await self._get("/rxclass/class/byRxcui.json",
                                   {"rxcui": key, "relaSource": source, "relas": rela},
                                   _parse_drug_classes)
            for ref in refs:
                merged.setdefault(ref.id, ref)
        if not merged:
            return None
        return [merged[i] for i in sorted(merged)]

    def known_names(self) -> list[str]:
        try:
            names = json.loads((self._dir / "names.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(names, list):
            return []
        return [n for n in names if isinstance(n, str)]

    # -- extras used by set-up and the ATC scan ---------------------------------

    async def atc_letters(self, name: str) -> set[str]:
        return await self._get("/rxclass/class/byDrugName.json",
                               {"drugName": name.strip(), "relaSource": "ATC"}, _parse_atc)

    async def fetch_version(self) -> str:
        return await self._get("/version.json", {}, _parse_version, use_cache=False)

    async def fetch_names(self) -> list[str]:
        return await self._get("/allconcepts.json", {"tty": "IN BN"}, _parse_names,
                               use_cache=False)

    # -- transport --------------------------------------------------------------

    def _cache_path(self, path: str, params: dict[str, str]) -> Path:
        material = json.dumps([path, sorted(params.items())], ensure_ascii=True)
        return self._dir / (hashlib.sha256(material.encode("utf-8")).hexdigest() + ".json")

    def _read_cache(self, file: Path,
                    parse: Callable[[dict[str, Any]], T]) -> Optional[tuple[T]]:
        """A one-tuple holding the parsed answer (which may itself be None), or None on a miss."""
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            return (parse(data),)
        except (OSError, ValueError, SourceUnavailable):
            return None

    def _write_cache(self, file: Path, data: dict[str, Any]) -> None:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self._dir, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(data, handle)
                os.replace(tmp, file)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError:
            pass  # a cache that cannot be written only costs a repeat request

    async def _get(self, path: str, params: dict[str, str],
                   parse: Callable[[dict[str, Any]], T], *, use_cache: bool = True) -> T:
        file = self._cache_path(path, params)
        if use_cache:
            cached = self._read_cache(file, parse)
            if cached is not None:
                return cached[0]
        if self._offline:
            raise SourceUnavailable("RxNav is offline and the answer is not cached")
        data = await self._request(path, params)
        result = parse(data)  # raises SourceUnavailable on a wrong shape, before any caching
        if use_cache:
            self._write_cache(file, data)
        return result

    async def _wait_turn(self) -> None:
        async with self._gate:
            wait = self._last_call + self._min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()

    async def _request(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        await self._wait_turn()
        url = self._base_url + path
        try:
            if self._client is not None:
                response = await self._client.get(url, params=params, timeout=self._timeout)
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.get(url, params=params)
        except httpx.HTTPError as exc:
            raise SourceUnavailable(f"RxNav request failed: {type(exc).__name__}") from exc
        if response.status_code != 200:
            raise SourceUnavailable(f"RxNav answered HTTP {response.status_code}")
        try:
            data = response.json()
        except ValueError as exc:
            raise _bad("body is not JSON") from exc
        if not isinstance(data, dict):
            raise _bad("body is not a JSON object")
        return data

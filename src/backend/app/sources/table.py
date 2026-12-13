"""JSON-table-backed sources: a drug directory and an interaction table."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from app.interlock.sources import ClassRef, InteractionRow, ResolvedDrug, SourceUnavailable
from app.interlock.types import SourceInfo


def _load(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SourceUnavailable(f"cannot read table {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SourceUnavailable(f"table {path} is not a JSON object")
    return data


def _norm(name: str) -> str:
    return name.strip().casefold()


class TableInteractionSource:
    def __init__(self, path: Path) -> None:
        data = _load(path)
        try:
            self.info = SourceInfo(**data["info"])
            self._drugs: dict[str, dict[str, Any]] = {
                k: {"name": str(v["name"]), "home": bool(v["home"])}
                for k, v in data["drugs"].items()
            }
            self._rows = [InteractionRow(**r) for r in data["rows"]]
            self._by_pair: dict[frozenset[str], list[InteractionRow]] = {}
            for row in self._rows:
                self._by_pair.setdefault(frozenset((row.a, row.b)), []).append(row)
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise SourceUnavailable(f"malformed interaction table {path}: {exc}") from exc

    def knows(self, key: str) -> bool:
        return key in self._drugs

    def covers(self, key_a: str, key_b: str) -> bool:
        return (self.knows(key_a) and self.knows(key_b)
                and (self._drugs[key_a]["home"] or self._drugs[key_b]["home"]))

    def rows(self, key_a: str, key_b: str) -> list[InteractionRow]:
        return list(self._by_pair.get(frozenset((key_a, key_b)), []))

    def names(self) -> list[str]:
        return [d["name"] for d in self._drugs.values()]


class TableDrugDirectory:
    def __init__(self, path: Path) -> None:
        data = _load(path)
        try:
            self.info = SourceInfo(**data["info"])
            self._ingredients: dict[str, str] = {
                str(k): str(v) for k, v in data["ingredients"].items()}
            self._names: dict[str, list[str]] = {
                _norm(k): [str(x) for x in v] for k, v in data["names"].items()}
            self._class_names: dict[str, list[ClassRef]] = {
                _norm(k): [ClassRef(**c) for c in v] for k, v in data["class_names"].items()}
            self._class_data: dict[str, list[ClassRef]] = {
                str(k): [ClassRef(**c) for c in v] for k, v in data["class_data"].items()}
            for keys in self._names.values():
                for key in keys:
                    if key not in self._ingredients:
                        raise KeyError(key)
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise SourceUnavailable(f"malformed directory table {path}: {exc}") from exc
        self._by_ingredient = {_norm(n): k for k, n in self._ingredients.items()}

    async def resolve(self, name: str) -> Optional[ResolvedDrug]:
        norm = _norm(name)
        keys = self._names.get(norm)
        if keys is None:
            key = self._by_ingredient.get(norm)
            keys = [key] if key is not None else None
        if not keys:
            return None
        ordered = sorted(set(keys))
        return ResolvedDrug(keys=tuple(ordered),
                            names=tuple(self._ingredients[k] for k in ordered))

    async def resolve_class(self, name: str) -> list[ClassRef]:
        return list(self._class_names.get(_norm(name), []))

    async def drug_classes(self, key: str) -> Optional[list[ClassRef]]:
        classes = self._class_data.get(key)
        return None if classes is None else list(classes)

    def known_names(self) -> list[str]:
        return list(self._ingredients.values()) + list(self._names)

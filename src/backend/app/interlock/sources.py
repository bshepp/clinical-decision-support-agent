"""Source protocols and the value types they exchange."""
from __future__ import annotations

from typing import Optional, Protocol

from pydantic import BaseModel, ConfigDict, model_validator

from app.interlock.types import SourceInfo


class SourceUnavailable(Exception):
    """A source cannot answer (not installed, unreachable, malformed)."""


class ResolvedDrug(BaseModel):
    model_config = ConfigDict(frozen=True)

    keys: tuple[str, ...]
    names: tuple[str, ...]

    @model_validator(mode="after")
    def _non_empty_and_parallel(self) -> "ResolvedDrug":
        if not self.keys:
            raise ValueError("a resolved drug needs at least one key")
        if len(self.names) != len(self.keys):
            raise ValueError("a resolved drug needs one name per key")
        return self


class ClassRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str


class InteractionRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    a: str
    b: str
    a_name: str
    b_name: str
    level: str


class GuidelineEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    source: str
    text: str
    url: Optional[str] = None


class DrugDirectory(Protocol):
    info: SourceInfo

    async def resolve(self, name: str) -> Optional[ResolvedDrug]: ...

    async def resolve_class(self, name: str) -> list[ClassRef]: ...

    async def drug_classes(self, key: str) -> Optional[list[ClassRef]]: ...

    def known_names(self) -> list[str]: ...


class InteractionSource(Protocol):
    info: SourceInfo

    def knows(self, key: str) -> bool: ...

    def covers(self, key_a: str, key_b: str) -> bool: ...

    def rows(self, key_a: str, key_b: str) -> list[InteractionRow]: ...

    def names(self) -> list[str]: ...


class QuoteSource(Protocol):
    info: SourceInfo

    def get(self, entry_id: str) -> Optional[GuidelineEntry]: ...

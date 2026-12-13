"""One place that decides which sources are installed, and can simulate an outage."""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.interlock.locks import PATIENT_NOTE_SOURCE
from app.interlock.scan import DrugNameScanner
from app.interlock.sources import (DrugDirectory, InteractionSource, QuoteSource,
                                   SourceUnavailable)
from app.interlock.types import SourceInfo
from app.sources.guidelines import GuidelineCorpus
from app.sources.rxnav import RxNavDirectory
from app.sources.table import TableDrugDirectory, TableInteractionSource


class Outage(str, Enum):
    NAMES = "names"
    INTERACTIONS = "interactions"
    GUIDELINES = "guidelines"


@dataclass(frozen=True)
class SourceSet:
    directory: Optional[DrugDirectory]
    interactions: Optional[InteractionSource]
    corpus: Optional[QuoteSource]
    scanner: DrugNameScanner

    def infos(self) -> list[SourceInfo]:
        installed = (self.directory, self.interactions, self.corpus)
        return [s.info for s in installed if s is not None] + [PATIENT_NOTE_SOURCE]


def _build_scanner(directory: Optional[DrugDirectory],
                   interactions: Optional[InteractionSource]) -> DrugNameScanner:
    names: list[str] = []
    if directory is not None:
        names += directory.known_names()
    if interactions is not None:
        names += interactions.names()
    return DrugNameScanner(names)


def load_sources(data_dir: Optional[Path] = None, *,
                 offline: Optional[bool] = None) -> SourceSet:
    root = Path(settings.sources_dir if data_dir is None else data_dir)
    if offline is None:
        offline = settings.sources_offline

    interactions: Optional[InteractionSource] = None
    table = root / "ddinter" / "index.json"
    if table.exists():
        try:
            interactions = TableInteractionSource(table)
        except SourceUnavailable:
            interactions = None

    directory: Optional[DrugDirectory] = None
    table_directory = root / "rxnav" / "directory.json"
    if table_directory.exists():      # a directory table in the rxnav folder is used instead of RxNav, whenever the file exists
        try:
            directory = TableDrugDirectory(table_directory)
        except SourceUnavailable:
            directory = None
    elif not (offline and not (root / "rxnav" / "meta.json").exists()):
        directory = RxNavDirectory(root / "rxnav", offline=offline)

    try:
        corpus: Optional[QuoteSource] = GuidelineCorpus()
    except SourceUnavailable:
        corpus = None

    return SourceSet(directory=directory, interactions=interactions, corpus=corpus,
                     scanner=_build_scanner(directory, interactions))


class _Down:
    """Stands in for a source that is down: keeps `info`, every method raises."""

    def __init__(self, inner: Any) -> None:
        self.info = inner.info

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)

        def _raise(*args: Any, **kwargs: Any):
            raise SourceUnavailable("simulated outage")
        return _raise


def with_outage(sources: SourceSet, outage: Optional[Outage]) -> SourceSet:
    if outage is None:
        return sources
    field = {Outage.NAMES: "directory", Outage.INTERACTIONS: "interactions",
             Outage.GUIDELINES: "corpus"}[Outage(outage)]
    inner = getattr(sources, field)
    if inner is None:
        return sources
    return replace(sources, **{field: _Down(inner)})

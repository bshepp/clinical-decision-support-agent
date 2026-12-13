"""The lock pass: works out the checked set and runs the locks on each member.

The checked set is the patient's current medications, every drug the model
proposes (except a stop, which removes nothing) and every drug merely named in
the model's prose. The model can widen this set, never narrow it. Every doubtful
path ends in `not_checked`; this module never raises.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel

from app.config import settings
from app.interlock.locks import (
    Allergen, AllergyRecord, CheckedDrug, allergy_lock, interaction_lock, quote_lock,
    resolve_allergies, resolve_drug,
)
from app.interlock.scan import allergy_context_names, is_no_allergy_placeholder, states_no_known_allergies
from app.interlock.types import LockKind, LockResult, Outcome, Provenance, Reason
from app.interlock.wording import OUTCOME_LABEL, not_checked
from app.models.report import CheckOutcome, ItemChecks, ItemGroup, QuoteCheck
from app.models.schemas import MedicationIntent, MedicationProposal, QuoteProposal
from app.sources.registry import SourceSet

NOT_RUN_TEXT = "Source checks did not run. Treat every medication as not checked."
UNRECOGNISED = "unrecognised name"


class CheckRequest(BaseModel):
    patient_text: str
    extracted_medications: list[str]
    extracted_allergies: list[str]
    list_reliable: bool
    proposals: list[MedicationProposal]
    model_text: str
    quotes: list[tuple[Literal["synthesis", "gap"], QuoteProposal]]
    drug_check_enabled: bool
    guidelines_enabled: bool
    retrieval_ok: bool


def safe_not_checked(lock: LockKind, reason: Reason, **params: str) -> LockResult:
    """`not_checked`, but a reason that cannot be worded falls back to LOCK_FAILED."""
    try:
        return not_checked(lock, reason, **params)
    except (KeyError, ValueError):
        return not_checked(lock, Reason.LOCK_FAILED)


class _Failing:
    """Stands in for a directory that did not answer in time."""

    async def resolve(self, name: str):
        raise TimeoutError(name)


class _Entry:
    """One distinct name in one group, with how it came to be checked."""

    def __init__(self, name: str, provenance: Provenance, intent: Optional[MedicationIntent] = None) -> None:
        self.name = name
        self.provenance = [provenance]
        self.intent = intent


def _distinct(entries: list[tuple[str, Provenance, Optional[MedicationIntent]]]) -> list[_Entry]:
    """Distinct by stripped, casefolded name; the first spelling is kept."""
    out: dict[str, _Entry] = {}
    for raw, provenance, intent in entries:
        name = raw.strip()
        if not name:
            continue
        key = name.casefold()
        if key in out:
            if provenance not in out[key].provenance:
                out[key].provenance.append(provenance)
        else:
            out[key] = _Entry(name, provenance, intent)
    return list(out.values())


async def _resolve(entry_id: str, name: str, sources: SourceSet) -> CheckedDrug:
    try:
        return await asyncio.wait_for(resolve_drug(entry_id, name, sources.directory),
                                      settings.source_timeout_seconds)
    except Exception:
        return await resolve_drug(entry_id, name, _Failing())  # type: ignore[arg-type]


def _identity(drug: Optional[CheckedDrug], name: str):
    """Which drug this is: its resolved keys, else its casefolded name."""
    if drug is not None and drug.resolved is not None:
        return ("keys", frozenset(drug.resolved.keys))
    return ("name", name.casefold())


def _merge_key(drug: Optional[CheckedDrug], name: str, group: ItemGroup):
    # Proposals merge on the name only: every proposal the model wrote keeps its own line.
    if group is ItemGroup.PROPOSAL:
        return ("name", name.casefold())
    return _identity(drug, name)


async def _build_items(request: CheckRequest, sources: SourceSet):
    """Returns the items (without results) and a parallel list of CheckedDrug (None when turned off)."""
    scanner = sources.scanner
    groups: list[tuple[ItemGroup, str, list[_Entry]]] = [
        (ItemGroup.CURRENT_MEDICATION, "c", _distinct(
            [(n, Provenance.MODEL_EXTRACTED, None) for n in request.extracted_medications]
            + [(n, Provenance.TEXT_SCAN, None) for n in scanner.names_in(request.patient_text)])),
        (ItemGroup.PROPOSAL, "p", _distinct(
            [(p.drug_name, Provenance.PROPOSAL, p.intent) for p in request.proposals
             if p.intent is not MedicationIntent.STOP])),
        (ItemGroup.MENTION, "m", _distinct(
            [(n, Provenance.MODEL_TEXT, None) for n in scanner.names_in(request.model_text)])),
    ]

    resolved_once: dict[str, CheckedDrug] = {}
    seen_keys: set = set()
    items: list[ItemChecks] = []
    drugs: list[Optional[CheckedDrug]] = []
    for group, prefix, entries in groups:
        merged: dict = {}
        order: list = []
        for entry in entries:
            drug: Optional[CheckedDrug] = None
            if request.drug_check_enabled:
                cf = entry.name.casefold()
                if cf not in resolved_once:
                    resolved_once[cf] = await _resolve("?", entry.name, sources)
                drug = resolved_once[cf]
            key = _merge_key(drug, entry.name, group)
            if key in merged:
                for p in entry.provenance:
                    if p not in merged[key][0].provenance:
                        merged[key][0].provenance.append(p)
                continue
            merged[key] = (entry, drug)
            order.append(key)
        for key in order:
            entry, drug = merged[key]
            identity = _identity(drug, entry.name)
            if group is ItemGroup.MENTION and identity in seen_keys:
                continue
            index = sum(1 for i in items if i.group is group) + 1
            item_id = f"{prefix}{index}"
            if group is not ItemGroup.MENTION:
                seen_keys.add(identity)
            names = list(drug.resolved.names) if drug is not None and drug.resolved is not None else []
            keys = sorted(drug.resolved.keys) if drug is not None and drug.resolved is not None else []
            items.append(ItemChecks(
                item_id=item_id, group=group, as_written=entry.name, intent=entry.intent,
                normalised_names=names, keys=keys, provenance=list(entry.provenance), results=[]))
            drugs.append(drug.model_copy(update={"item_id": item_id, "as_written": entry.name})
                         if drug is not None else None)
    return items, drugs


async def _allergy_record(request: CheckRequest, sources: SourceSet, entries: list[str],
                          phrase: Optional[str]) -> AllergyRecord:
    try:
        return await asyncio.wait_for(
            resolve_allergies(entries, phrase, request.list_reliable, sources.directory),
            settings.source_timeout_seconds)
    except Exception:
        kept = [e for e in entries if not is_no_allergy_placeholder(e)]
        return AllergyRecord(allergens=tuple(Allergen(as_written=e) for e in kept),
                             no_known_phrase=phrase, reliable=request.list_reliable,
                             error=Reason.SOURCE_ERROR)


def _allergy_entries(request: CheckRequest, sources: SourceSet) -> list[str]:
    entries = _distinct([(e, Provenance.MODEL_EXTRACTED, None) for e in request.extracted_allergies]
                        + [(e, Provenance.TEXT_SCAN, None)
                           for e in allergy_context_names(request.patient_text, sources.scanner)])
    return [e.name for e in entries if not is_no_allergy_placeholder(e.name)]


async def run_checks(request: CheckRequest, sources: SourceSet, *, now: datetime) -> CheckOutcome:
    items, drugs = await _build_items(request, sources)
    allergy_entries = _allergy_entries(request, sources)
    phrase = states_no_known_allergies(request.patient_text)

    if not request.drug_check_enabled:
        for item in items:
            item.results = [safe_not_checked(LockKind.INTERACTION, Reason.TURNED_OFF),
                            safe_not_checked(LockKind.ALLERGY, Reason.TURNED_OFF)]
    else:
        record = await _allergy_record(request, sources, allergy_entries, phrase)
        checked = [d for d in drugs if d is not None]
        for item, drug in zip(items, drugs):
            if drug is None:  # cannot happen when checks are on; never leave an item unchecked
                item.results = [safe_not_checked(k, Reason.LOCK_FAILED)
                                for k in (LockKind.INTERACTION, LockKind.ALLERGY)]
                continue
            others = [d for d in checked if d.item_id != item.item_id]
            try:
                interaction = interaction_lock(drug, others, sources.interactions,
                                               list_reliable=request.list_reliable, enabled=True, now=now)
            except Exception:
                interaction = safe_not_checked(LockKind.INTERACTION, Reason.LOCK_FAILED)
            try:
                allergy = await asyncio.wait_for(
                    allergy_lock(drug, record, sources.directory, enabled=True, now=now),
                    settings.source_timeout_seconds)
            except Exception:
                allergy = safe_not_checked(LockKind.ALLERGY, Reason.LOCK_FAILED)
            item.results = [interaction, allergy]

    return CheckOutcome(
        items=items,
        quotes=_check_quotes(request, sources, now),
        allergies_as_written=allergy_entries,
        no_known_allergies_phrase=phrase,
        scan_vocabulary_size=sources.scanner.vocabulary_size,
        scan_ignores=list(sources.scanner.ignored),
    )


def _check_quotes(request: CheckRequest, sources: SourceSet, now: datetime) -> list[QuoteCheck]:
    unavailable: Optional[Reason] = None
    if not request.guidelines_enabled:
        unavailable = Reason.TURNED_OFF
    elif not request.retrieval_ok:
        unavailable = Reason.RETRIEVAL_FAILED
    out: list[QuoteCheck] = []
    for n, (origin, quote) in enumerate(request.quotes, start=1):
        try:
            result = quote_lock(quote.guideline_id, quote.quoted_text, sources.corpus,
                                unavailable=unavailable, now=now)
        except Exception:
            result = safe_not_checked(LockKind.QUOTE, Reason.LOCK_FAILED)
        title: Optional[str] = None
        try:
            if sources.corpus is not None:
                entry = sources.corpus.get(quote.guideline_id)
                title = entry.title if entry is not None else None
        except Exception:
            title = None
        out.append(QuoteCheck(
            quote_id=f"q{n}", origin=origin, cited_id_as_written=quote.guideline_id,
            entry_title=title,
            quoted_text=quote.quoted_text if result.outcome is Outcome.CLEAR else None,
            check=result))
    return out


def render_checks_for_model(outcome: Optional[CheckOutcome]) -> str:
    """Plain text of what the locks found, for the synthesis prompt. Never prints
    `as_written`; names come from the directory, quote titles from the corpus."""
    if outcome is None:
        return NOT_RUN_TEXT
    lines: list[str] = []
    for item in outcome.items:
        name = " + ".join(item.normalised_names) or UNRECOGNISED
        for r in item.results:
            lines.append(f"{name}: {OUTCOME_LABEL[r.outcome]} - {r.lock.value}: {r.text}")
    for q in outcome.quotes:
        title = f" ({q.entry_title})" if q.entry_title else ""
        lines.append(f"quote {q.quote_id}{title}: {OUTCOME_LABEL[q.check.outcome]} - {q.check.text}")
    return "\n".join(lines)

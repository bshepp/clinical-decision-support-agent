"""The three locks. Each puts one fixed question to one source and returns
clear, flagged or not_checked. Every doubtful path ends in not_checked.

Receipts are built only here. Model- or patient-written text (`as_written`)
stays on the CheckedDrug and Allergen objects and never reaches a result.
"""
from __future__ import annotations

from datetime import datetime
from itertools import product
from typing import Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, model_validator

from app.interlock.scan import ALLERGY_CLASS_ALIASES, is_no_allergy_placeholder
from app.interlock.sources import (
    ClassRef, DrugDirectory, InteractionSource, QuoteSource, ResolvedDrug,
)
from app.interlock.types import (
    Finding, LockKind, LockResult, Outcome, Reason, Receipt, SourceInfo, digest_of,
)
from app.interlock.wording import not_checked, reason_text


class CheckedDrug(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_id: str
    as_written: str
    resolved: Optional[ResolvedDrug]
    unresolved_reason: Optional[Reason]

    @model_validator(mode="after")
    def _exactly_one(self) -> "CheckedDrug":
        if (self.resolved is None) == (self.unresolved_reason is None):
            raise ValueError("exactly one of resolved and unresolved_reason must be set")
        return self


class Allergen(BaseModel):
    model_config = ConfigDict(frozen=True)

    as_written: str
    ingredient: Optional[ResolvedDrug] = None
    classes: tuple[ClassRef, ...] = ()
    alias_used: Optional[str] = None

    @property
    def resolved(self) -> bool:
        return self.ingredient is not None or bool(self.classes)


class AllergyRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    allergens: tuple[Allergen, ...]
    no_known_phrase: Optional[str]
    reliable: bool
    error: Optional[Reason] = None


PATIENT_NOTE_SOURCE = SourceInfo(
    id="patient-note",
    version="this request",
    licence="n/a",
    standing="the text submitted with this request, searched by code for a no-known-allergies statement",
)


# ---- resolution -------------------------------------------------------------

async def resolve_drug(item_id: str, as_written: str, directory: Optional[DrugDirectory]) -> CheckedDrug:
    if directory is None:
        return CheckedDrug(item_id=item_id, as_written=as_written, resolved=None,
                           unresolved_reason=Reason.SOURCE_NOT_INSTALLED)
    try:
        resolved = await directory.resolve(as_written)
    except Exception:
        return CheckedDrug(item_id=item_id, as_written=as_written, resolved=None,
                           unresolved_reason=Reason.SOURCE_ERROR)
    if resolved is None or not resolved.keys:
        return CheckedDrug(item_id=item_id, as_written=as_written, resolved=None,
                           unresolved_reason=Reason.NAME_NOT_RECOGNISED)
    return CheckedDrug(item_id=item_id, as_written=as_written, resolved=resolved,
                       unresolved_reason=None)


async def resolve_allergies(
    as_written: Sequence[str],
    no_known_phrase: Optional[str],
    reliable: bool,
    directory: Optional[DrugDirectory],
    aliases: Mapping[str, str] = ALLERGY_CLASS_ALIASES,
) -> AllergyRecord:
    entries = [e for e in as_written if e.strip() and not is_no_allergy_placeholder(e)]
    unresolved = tuple(Allergen(as_written=e) for e in entries)

    def failed(reason: Reason) -> AllergyRecord:
        return AllergyRecord(allergens=unresolved, no_known_phrase=no_known_phrase,
                             reliable=reliable, error=reason)

    if directory is None:
        return failed(Reason.SOURCE_NOT_INSTALLED)
    lowered = {" ".join(k.lower().split()): (k, v) for k, v in aliases.items()}
    out: list[Allergen] = []
    try:
        for entry in entries:
            norm = " ".join(entry.lower().split())
            allergen: Optional[Allergen] = None
            if norm in lowered:
                key, target = lowered[norm]
                classes = await directory.resolve_class(target)
                if classes:
                    allergen = Allergen(as_written=entry, classes=tuple(classes), alias_used=key)
            if allergen is None:
                ingredient = await directory.resolve(entry)
                if ingredient is not None and ingredient.keys:
                    allergen = Allergen(as_written=entry, ingredient=ingredient)
            if allergen is None:
                classes = await directory.resolve_class(entry)
                if classes:
                    allergen = Allergen(as_written=entry, classes=tuple(classes))
            out.append(allergen or Allergen(as_written=entry))
    except Exception:
        return failed(Reason.SOURCE_ERROR)
    return AllergyRecord(allergens=tuple(out), no_known_phrase=no_known_phrase,
                         reliable=reliable)


# ---- shared helpers -----------------------------------------------------------

def _receipt(info: SourceInfo, subject: Sequence[str], query: str, summary: str, digest: str,
             now: datetime) -> Receipt:
    return Receipt(source_id=info.id, source_version=info.version, subject=tuple(subject), query=query,
                   summary=summary, digest=digest, looked_up_at=now)


def _dedupe(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _names(drug: ResolvedDrug) -> str:
    return " + ".join(drug.names)


# ---- interaction lock -----------------------------------------------------------

def interaction_lock(
    subject: CheckedDrug,
    others: Sequence[CheckedDrug],
    source: Optional[InteractionSource],
    *,
    list_reliable: bool,
    enabled: bool,
    now: datetime,
) -> LockResult:
    try:
        return _interaction(subject, others, source, list_reliable, enabled, now)
    except Exception:
        return not_checked(LockKind.INTERACTION, Reason.SOURCE_ERROR)


def _interaction(
    subject: CheckedDrug,
    others: Sequence[CheckedDrug],
    source: Optional[InteractionSource],
    list_reliable: bool,
    enabled: bool,
    now: datetime,
) -> LockResult:
    lock = LockKind.INTERACTION
    all_ids = [o.item_id for o in others]
    if not enabled:
        return not_checked(lock, Reason.TURNED_OFF, unchecked_item_ids=all_ids)
    if source is None:
        return not_checked(lock, Reason.SOURCE_NOT_INSTALLED, unchecked_item_ids=all_ids)
    if subject.resolved is None:
        reason = subject.unresolved_reason or Reason.NAME_NOT_RECOGNISED
        params = {"kind": "drug-name"} if reason is Reason.SOURCE_NOT_INSTALLED else {}
        return not_checked(lock, reason, unchecked_item_ids=all_ids, **params)

    subject_drug = subject.resolved
    subject_keys = set(subject_drug.keys)
    remaining = [o for o in others
                 if o.resolved is None or set(o.resolved.keys) - subject_keys]
    if not remaining:
        return not_checked(lock, Reason.NOTHING_TO_COMPARE)

    key_name = dict(zip(subject_drug.keys, subject_drug.names))
    findings: list[Finding] = []
    rows_seen: list[dict] = []
    pairs: list[str] = []
    compared: list[str] = []
    unchecked: list[str] = []
    unknown_names: list[str] = []
    uncovered_pair: Optional[str] = None
    any_unresolved = False

    for key in subject_drug.keys:
        if not source.knows(key):
            unknown_names.append(key_name[key])

    for other in remaining:
        if other.resolved is None:
            any_unresolved = True
            unchecked.append(other.item_id)
            continue
        other_names = {k: n for k, n in zip(other.resolved.keys, other.resolved.names)
                       if k not in subject_keys}
        fully = True
        for sk, ok in product(subject_drug.keys, other_names):
            if not (source.knows(sk) and source.knows(ok)):
                fully = False
                if not source.knows(ok):
                    unknown_names.append(other_names[ok])
                continue
            pairs.append(f"{sk} + {ok}")
            rows = source.rows(sk, ok)
            for row in rows:
                if row.a == sk:
                    s_name, o_name = row.a_name, row.b_name
                else:
                    s_name, o_name = row.b_name, row.a_name
                findings.append(Finding(other_item_id=other.item_id, subject_name=s_name,
                                        other_name=o_name, severity=row.level,
                                        source_id=source.info.id))
                rows_seen.append(row.model_dump())
            if not rows and not source.covers(sk, ok):
                fully = False
                if uncovered_pair is None:
                    uncovered_pair = f"{key_name[sk]} + {other_names[ok]}"
        (compared if fully else unchecked).append(other.item_id)

    unknown_names = _dedupe(unknown_names)

    if findings:
        text = reason_text(Reason.INTERACTION_LISTED,
                           others=", ".join(_dedupe([f.other_name for f in findings])))
        receipt = _receipt(source.info, sorted(subject_drug.keys), "interaction pairs asked: " + "; ".join(pairs), text,
                           digest_of({"pairs": pairs, "rows": rows_seen}), now)
        return LockResult(lock=lock, outcome=Outcome.FLAGGED, reason=Reason.INTERACTION_LISTED,
                          text=text, findings=findings, receipts=[receipt],
                          compared_item_ids=compared, unchecked_item_ids=unchecked)

    def stop(reason: Reason, **params: str) -> LockResult:
        return not_checked(lock, reason, unchecked_item_ids=unchecked, **params)

    if not list_reliable:
        return stop(Reason.PATIENT_LIST_UNRELIABLE)
    if any_unresolved:
        return stop(Reason.COMPARISON_NOT_RECOGNISED)
    if unknown_names:
        return stop(Reason.DRUG_NOT_IN_SOURCE, names=", ".join(unknown_names))
    if uncovered_pair is not None:
        return stop(Reason.PAIR_NOT_COVERED, pair=uncovered_pair)

    names = _dedupe([n for o in remaining if o.resolved
                     for k, n in zip(o.resolved.keys, o.resolved.names) if k not in subject_keys])
    text = reason_text(Reason.NO_INTERACTION_LISTED, others=", ".join(names))
    receipt = _receipt(source.info, sorted(subject_drug.keys), "interaction pairs asked: " + "; ".join(pairs), text,
                       digest_of({"pairs": pairs, "rows": []}), now)
    return LockResult(lock=lock, outcome=Outcome.CLEAR, reason=Reason.NO_INTERACTION_LISTED,
                      text=text, receipts=[receipt], compared_item_ids=compared,
                      unchecked_item_ids=unchecked)


# ---- allergy lock ---------------------------------------------------------------

def _allergen_label(a: Allergen) -> str:
    parts: list[str] = []
    if a.ingredient is not None:
        parts.append(_names(a.ingredient))
    parts.extend(f"class {c.name}" for c in a.classes)
    return ", ".join(parts)


def _allergen_query(a: Allergen) -> str:
    parts: list[str] = []
    if a.ingredient is not None:
        parts.append("ingredient " + "+".join(a.ingredient.keys))
    parts.extend(f"class {c.id} {c.name}" for c in a.classes)
    if a.alias_used is not None:
        parts.append(f'alias "{a.alias_used}" -> ' + ", ".join(c.name for c in a.classes))
    return " ".join(parts)


async def allergy_lock(
    subject: CheckedDrug,
    record: AllergyRecord,
    directory: Optional[DrugDirectory],
    *,
    enabled: bool,
    now: datetime,
) -> LockResult:
    try:
        return await _allergy(subject, record, directory, enabled, now)
    except Exception:
        return not_checked(LockKind.ALLERGY, Reason.SOURCE_ERROR)


async def _allergy(
    subject: CheckedDrug,
    record: AllergyRecord,
    directory: Optional[DrugDirectory],
    enabled: bool,
    now: datetime,
) -> LockResult:
    lock = LockKind.ALLERGY
    if not enabled:
        return not_checked(lock, Reason.TURNED_OFF)
    if directory is None:
        return not_checked(lock, Reason.SOURCE_NOT_INSTALLED)
    if record.error is not None:
        params = {"kind": "allergy"} if record.error is Reason.SOURCE_NOT_INSTALLED else {}
        return not_checked(lock, record.error, **params)
    if subject.resolved is None:
        reason = subject.unresolved_reason or Reason.NAME_NOT_RECOGNISED
        params = {"kind": "drug-name"} if reason is Reason.SOURCE_NOT_INSTALLED else {}
        return not_checked(lock, reason, **params)

    keys = subject.resolved.keys
    key_classes: dict[str, Optional[list[ClassRef]]] = {}
    for key in keys:
        key_classes[key] = await directory.drug_classes(key)
    subject_class_ids = {c.id for cl in key_classes.values() if cl for c in cl}
    no_class_data = [n for k, n in zip(keys, subject.resolved.names) if key_classes[k] is None]

    matches: list[str] = []
    for a in record.allergens:
        pieces: list[str] = []
        if a.ingredient is not None:
            if set(keys) & set(a.ingredient.keys):
                pieces.append(_names(a.ingredient))
            else:
                shared: dict[str, ClassRef] = {}
                for ik in a.ingredient.keys:
                    for c in (await directory.drug_classes(ik)) or []:
                        if c.id in subject_class_ids:
                            shared[c.id] = c
                if shared:
                    pieces.append(_names(a.ingredient) + ", "
                                  + ", ".join(f"class {c.name}" for c in shared.values()))
        shared_classes = [c for c in a.classes if c.id in subject_class_ids]
        if shared_classes:
            pieces.append(", ".join(f"class {c.name}" for c in shared_classes))
        if pieces:
            matches.append(", ".join(pieces))

    resolved_allergens = [a for a in record.allergens if a.resolved]
    query = (f"subject {'+'.join(keys)}; allergens: "
             + "; ".join(_allergen_query(a) for a in resolved_allergens))
    digest = digest_of({"subject": list(keys), "classes": sorted(subject_class_ids),
                        "allergens": [_allergen_query(a) for a in resolved_allergens]})

    if matches:
        text = reason_text(Reason.ALLERGY_MATCH, allergens="; ".join(matches))
        receipt = _receipt(directory.info, sorted(keys), query, text, digest, now)
        return LockResult(lock=lock, outcome=Outcome.FLAGGED, reason=Reason.ALLERGY_MATCH,
                          text=text, receipts=[receipt])

    if not record.reliable:
        return not_checked(lock, Reason.PATIENT_LIST_UNRELIABLE)
    if not record.allergens:
        if record.no_known_phrase:
            text = reason_text(Reason.NO_KNOWN_DRUG_ALLERGIES)
            receipt = _receipt(PATIENT_NOTE_SOURCE, sorted(keys), "text scan for a no-known-allergies statement",
                               text, digest_of(record.no_known_phrase), now)
            return LockResult(lock=lock, outcome=Outcome.CLEAR,
                              reason=Reason.NO_KNOWN_DRUG_ALLERGIES, text=text, receipts=[receipt])
        return not_checked(lock, Reason.NO_ALLERGY_INFORMATION)
    if any(not a.resolved for a in record.allergens):
        return not_checked(lock, Reason.ALLERGEN_UNRESOLVED)
    if no_class_data and any(a.classes for a in record.allergens):
        return not_checked(lock, Reason.CLASS_NOT_COVERED, names=", ".join(no_class_data))

    text = reason_text(Reason.NO_ALLERGY_MATCH,
                       allergens="; ".join(_allergen_label(a) for a in resolved_allergens))
    receipt = _receipt(directory.info, sorted(keys), query, text, digest, now)
    return LockResult(lock=lock, outcome=Outcome.CLEAR, reason=Reason.NO_ALLERGY_MATCH,
                      text=text, receipts=[receipt])


# ---- quote lock -------------------------------------------------------------------

_QUOTE_MAP = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-",
})


def normalise_quote(text: str) -> str:
    return " ".join(text.translate(_QUOTE_MAP).split()).casefold()


_OPENERS = frozenset("([\"'")
_CLOSERS = frozenset(".,;:!?)]\"'")


def _token_bounds(haystack: str, index: int) -> tuple[int, int]:
    """Start and end of the whitespace-separated token containing the character at `index`."""
    start = index
    while start > 0 and not haystack[start - 1].isspace():
        start -= 1
    end = index
    while end < len(haystack) and not haystack[end].isspace():
        end += 1
    return start, end


def _whole_word_occurrence(needle: str, haystack: str) -> bool:
    """True if some occurrence of needle starts at a token start (allowing only
    opening characters before it in that token) and ends at a token end
    (allowing only closing characters after it)."""
    if not needle:
        return False
    pos = haystack.find(needle)
    while pos != -1:
        end = pos + len(needle)
        t_start = _token_bounds(haystack, pos)[0] if not haystack[pos].isspace() else pos
        t_end = _token_bounds(haystack, end - 1)[1] if not haystack[end - 1].isspace() else end
        before = haystack[t_start:pos]
        after = haystack[end:t_end]
        if all(c in _OPENERS for c in before) and all(c in _CLOSERS for c in after):
            return True
        pos = haystack.find(needle, pos + 1)
    return False


def quote_lock(
    cited_id: str,
    quoted_text: str,
    corpus: Optional[QuoteSource],
    *,
    unavailable: Optional[Reason],
    now: datetime,
) -> LockResult:
    try:
        return _quote(cited_id, quoted_text, corpus, unavailable, now)
    except Exception:
        return not_checked(LockKind.QUOTE, Reason.SOURCE_ERROR)


def _quote(
    cited_id: str,
    quoted_text: str,
    corpus: Optional[QuoteSource],
    unavailable: Optional[Reason],
    now: datetime,
) -> LockResult:
    lock = LockKind.QUOTE
    if unavailable is not None:
        return not_checked(lock, unavailable)
    if corpus is None:
        return not_checked(lock, Reason.SOURCE_NOT_INSTALLED)
    if len(quoted_text.split()) < 5:
        return not_checked(lock, Reason.QUOTE_TOO_SHORT)
    entry = corpus.get(cited_id)
    if entry is None:
        return not_checked(lock, Reason.ENTRY_NOT_FOUND)
    digest = digest_of(entry.text)
    query = f"quote lookup in entry {entry.id}"
    quote_subject = (entry.id, digest_of(normalise_quote(quoted_text)))
    if _whole_word_occurrence(normalise_quote(quoted_text), normalise_quote(entry.text)):
        text = reason_text(Reason.QUOTE_MATCHES, entry_id=entry.id)
        receipt = _receipt(corpus.info, quote_subject, query, text, digest, now)
        return LockResult(lock=lock, outcome=Outcome.CLEAR, reason=Reason.QUOTE_MATCHES,
                          text=text, receipts=[receipt])
    text = reason_text(Reason.QUOTE_NOT_IN_ENTRY, entry_title=entry.title)
    receipt = _receipt(corpus.info, quote_subject, query, text, digest, now)
    return LockResult(lock=lock, outcome=Outcome.FLAGGED, reason=Reason.QUOTE_NOT_IN_ENTRY,
                      text=text, receipts=[receipt])

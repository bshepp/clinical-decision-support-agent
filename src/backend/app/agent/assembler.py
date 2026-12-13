"""The assembler: builds the final report from two separate inputs, the model's
opinion and the lock results. Pure: no I/O, no awaits, no clock reads.

Default-deny. An item is RELEASED only when both its interaction and allergy
checks are CLEAR with valid receipts. Every status is re-derived here from the
results given; nothing is trusted because it was labelled clear upstream.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel

from app.agent.checks import safe_not_checked
from app.interlock.locks import normalise_quote
from app.interlock.types import (
    LockKind, LockResult, Outcome, Provenance, Reason, SourceInfo, digest_of,
)
from app.interlock.wording import (
    CHECKS_HEADING, INCOMPLETE_NOTE, NOT_CHECKED_BY_THIS_SYSTEM, OPINION_HEADING,
    RELEASED_FOOTNOTE, SCAN_NOT_INSTALLED_NOTE, SCRIPTED_NOTE, STEP_NOTE,
)
from app.models.report import (
    CheckOutcome, CheckedItem, ChecksSection, InterlockedReport, ItemChecks, ItemGroup,
    ItemStatus, OpinionSection, PipelineLine, QuoteCheck,
)
from app.models.schemas import (
    AgentStep, ClinicalReasoningResult, DiagnosisCandidate, MedicationIntent,
    MedicationProposal, PatientProfile, PossibleGap, QuoteProposal, RecommendedAction,
    SynthesisOpinion,
)

_DIGEST = re.compile(r"[0-9a-f]{64}")
_REQUIRED_LOCKS = (LockKind.INTERACTION, LockKind.ALLERGY)


class OpinionInput(BaseModel):
    origin: Literal["synthesis", "reasoning"]
    may_be_incomplete: bool
    patient_summary: str
    differential_diagnosis: list[DiagnosisCandidate]
    suggested_next_steps: list[RecommendedAction]
    guideline_recommendations: list[str]
    medication_proposals: list[MedicationProposal]
    possible_gaps: list[PossibleGap]
    quotes: list[QuoteProposal]


def opinion_from_synthesis(s: SynthesisOpinion, gaps: Sequence[PossibleGap],
                           may_be_incomplete: bool) -> OpinionInput:
    return OpinionInput(
        origin="synthesis", may_be_incomplete=may_be_incomplete,
        patient_summary=s.patient_summary,
        differential_diagnosis=list(s.differential_diagnosis),
        suggested_next_steps=list(s.suggested_next_steps),
        guideline_recommendations=list(s.guideline_recommendations),
        medication_proposals=list(s.medication_proposals),
        possible_gaps=list(gaps), quotes=list(s.quotes))


def opinion_from_reasoning(r: ClinicalReasoningResult, profile: PatientProfile,
                           gaps: Sequence[PossibleGap], may_be_incomplete: bool) -> OpinionInput:
    return OpinionInput(
        origin="reasoning", may_be_incomplete=may_be_incomplete,
        patient_summary=profile.chief_complaint,
        differential_diagnosis=list(r.differential_diagnosis),
        suggested_next_steps=list(r.recommended_workup),
        guideline_recommendations=[],
        medication_proposals=list(r.medication_proposals),
        possible_gaps=list(gaps), quotes=[])


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [str(value.value) if hasattr(value, "value") else value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple, set)):
        return [s for v in value for s in _strings(v)]
    return []


def collect_model_text(opinion: OpinionInput) -> str:
    return "\n".join(_strings(opinion.model_dump()))


# ---- receipts and results ---------------------------------------------------------

def _revalidated(result: LockResult) -> Optional[LockResult]:
    """A copied or edited result skips the validators; run them again from the dumped form."""
    try:
        return LockResult.model_validate(result.model_dump())
    except Exception:
        return None


def _receipts_ok(result: LockResult, subject_ok, source_ids: set[str], run_started: datetime) -> bool:
    if not result.receipts:
        return False
    try:
        return all(r.source_id in source_ids and _DIGEST.fullmatch(r.digest) is not None
                   and r.looked_up_at >= run_started and subject_ok(r) for r in result.receipts)
    except Exception:
        return False


def _vetted(result: LockResult, allowed: tuple[LockKind, ...], subject_ok,
            source_ids: set[str], run_started: datetime) -> LockResult:
    """CLEAR or FLAGGED survives only if it is internally consistent, belongs to an
    allowed lock, and carries valid receipts about the right subject."""
    fresh = _revalidated(result)
    if fresh is not None and fresh.outcome is Outcome.NOT_CHECKED and fresh.lock in allowed:
        return fresh
    if fresh is not None and fresh.lock in allowed and _receipts_ok(fresh, subject_ok, source_ids, run_started):
        return fresh
    return safe_not_checked(result.lock if result.lock in allowed else allowed[0], Reason.NO_VALID_RECEIPT)


def _comparison_complete(item: ItemChecks, result: LockResult, others: Sequence[ItemChecks]) -> bool:
    """A CLEAR interaction result must account for every other item the report prints:
    an item with a key this one lacks must be listed as compared; an item with no keys
    and a real name cannot have been compared at all; a blank name or a key set already
    inside this one leaves nothing to compare."""
    mine = set(item.keys)
    compared = set(result.compared_item_ids)
    for other in others:
        theirs = set(other.keys)
        if theirs - mine:
            if other.item_id not in compared:
                return False
        elif not theirs and other.as_written.strip():
            return False
    return True


def _checked_item(item: ItemChecks, source_ids: set[str], run_started: datetime,
                  others: Sequence[ItemChecks] = ()) -> CheckedItem:
    subject = tuple(sorted(item.keys))
    checks = [_vetted(r, _REQUIRED_LOCKS, lambda rc: bool(subject) and rc.subject == subject,
                      source_ids, run_started)
              for r in item.results if r.lock in _REQUIRED_LOCKS]
    checks = [safe_not_checked(c.lock, Reason.NO_VALID_RECEIPT)
              if c.lock is LockKind.INTERACTION and c.outcome is Outcome.CLEAR
              and not _comparison_complete(item, c, others) else c
              for c in checks]
    present = {c.lock for c in checks}
    for lock in _REQUIRED_LOCKS:
        if lock not in present:
            checks.append(safe_not_checked(lock, Reason.NOT_RUN))
    released = all(c.outcome is Outcome.CLEAR for c in checks)
    return CheckedItem(
        item_id=item.item_id, group=item.group, as_written=item.as_written, intent=item.intent,
        normalised_names=list(item.normalised_names), keys=list(item.keys),
        provenance=list(item.provenance), checks=checks,
        status=ItemStatus.RELEASED if released else ItemStatus.HELD)


def _checked_quote(q: QuoteCheck, source_ids: set[str], run_started: datetime) -> QuoteCheck:
    def subject_ok(receipt) -> bool:
        if q.check.outcome is not Outcome.CLEAR:
            return True
        return (q.quoted_text is not None and len(receipt.subject) == 2
                and receipt.subject[1] == digest_of(normalise_quote(q.quoted_text)))

    check = _vetted(q.check, (LockKind.QUOTE,), subject_ok, source_ids, run_started)
    return q.model_copy(update={
        "check": check,
        "quoted_text": q.quoted_text if check.outcome is Outcome.CLEAR else None})


def _failed(lock: LockKind, failure: Optional[Reason]) -> LockResult:
    return safe_not_checked(lock, failure or Reason.LOCK_FAILED)


def _fallback_outcome(opinion: OpinionInput, fallback_current: Sequence[str],
                      failure: Optional[Reason]) -> CheckOutcome:
    def item(group: ItemGroup, item_id: str, name: str, intent: Optional[MedicationIntent],
             provenance: Provenance) -> ItemChecks:
        return ItemChecks(item_id=item_id, group=group, as_written=name, intent=intent,
                          normalised_names=[], keys=[], provenance=[provenance],
                          results=[_failed(k, failure) for k in _REQUIRED_LOCKS])

    items: list[ItemChecks] = []
    seen: set[str] = set()
    for p in opinion.medication_proposals:
        name = p.drug_name.strip()
        if p.intent is MedicationIntent.STOP or name.casefold() in seen:
            continue
        seen.add(name.casefold())
        items.append(item(ItemGroup.PROPOSAL, f"p{len(seen)}", name, p.intent, Provenance.PROPOSAL))
    seen_current: set[str] = set()
    for raw in fallback_current:
        name = raw.strip()
        if not name or name.casefold() in seen_current:
            continue
        seen_current.add(name.casefold())
        items.append(item(ItemGroup.CURRENT_MEDICATION, f"c{len(seen_current)}", name, None,
                          Provenance.MODEL_EXTRACTED))

    quotes: list[tuple[Literal["synthesis", "gap"], QuoteProposal]] = (
        [("synthesis", q) for q in opinion.quotes]
        + [("gap", g.quote) for g in opinion.possible_gaps if g.quote is not None])
    quote_checks = [
        QuoteCheck(quote_id=f"q{n}", origin=origin, cited_id_as_written=q.guideline_id,
                   entry_title=None, quoted_text=None, check=_failed(LockKind.QUOTE, failure))
        for n, (origin, q) in enumerate(quotes, start=1)]
    return CheckOutcome(items=items, quotes=quote_checks, allergies_as_written=[],
                        no_known_allergies_phrase=None, scan_vocabulary_size=-1, scan_ignores=[])


def _with_every_proposal(opinion: OpinionInput, items: Sequence[ItemChecks]) -> list[ItemChecks]:
    """Every non-stop proposal in the opinion gets an item: its own from the outcome,
    or a held one that says its checks did not run."""
    out = [i for i in items if i.group is not ItemGroup.PROPOSAL]
    outcome_proposals = [i for i in items if i.group is ItemGroup.PROPOSAL]
    taken: set[int] = set()
    proposals: list[ItemChecks] = []
    seen: set[str] = set()
    for p in opinion.medication_proposals:
        key = p.drug_name.strip().casefold()
        if p.intent is MedicationIntent.STOP or key in seen:
            continue
        seen.add(key)
        match = next((n for n, i in enumerate(outcome_proposals)
                      if n not in taken and key and i.as_written.strip().casefold() == key), None)
        if match is not None:
            taken.add(match)
            proposals.append(outcome_proposals[match])
        else:
            proposals.append(ItemChecks(
                item_id=f"u{len(seen)}", group=ItemGroup.PROPOSAL, as_written=p.drug_name,
                intent=p.intent, normalised_names=[], keys=[], provenance=[Provenance.PROPOSAL],
                results=[]))
    proposals += [i for n, i in enumerate(outcome_proposals) if n not in taken]
    return proposals + out


def _held_order(item: CheckedItem) -> int:
    return 0 if any(c.outcome is Outcome.FLAGGED for c in item.checks) else 1


def assemble_report(
    *,
    opinion: OpinionInput,
    outcome: Optional[CheckOutcome],
    failure: Optional[Reason],
    fallback_current: Sequence[str],
    sources: Sequence[SourceInfo],
    steps: Sequence[AgentStep],
    scripted: bool,
    run_started: datetime,
    now: datetime,
) -> InterlockedReport:
    ran = outcome is not None
    effective = outcome if outcome is not None else _fallback_outcome(opinion, fallback_current, failure)
    source_ids = {s.id for s in sources}

    shown = effective.items if not ran else _with_every_proposal(opinion, effective.items)
    items = [_checked_item(i, source_ids, run_started, [o for o in shown if o is not i])
             for i in shown]
    proposals = [i for i in items if i.group is ItemGroup.PROPOSAL]
    held = sorted((i for i in proposals if i.status is ItemStatus.HELD), key=_held_order)
    released = [i for i in proposals if i.status is ItemStatus.RELEASED]

    scan_note = SCAN_NOT_INSTALLED_NOTE if ran and effective.scan_vocabulary_size == 0 else None
    checks = ChecksSection(
        heading=CHECKS_HEADING,
        held=held,
        released=released,
        current_medications=[i for i in items if i.group is ItemGroup.CURRENT_MEDICATION],
        mentions=[i for i in items if i.group is ItemGroup.MENTION],
        released_footnote=RELEASED_FOOTNOTE,
        not_checked_by_this_system=list(NOT_CHECKED_BY_THIS_SYSTEM),
        allergies_as_written=list(effective.allergies_as_written),
        scan_ignores=list(effective.scan_ignores),
        scan_note=scan_note,
    )
    return InterlockedReport(
        checks=checks,
        quotes=[_checked_quote(q, source_ids, run_started) for q in effective.quotes],
        opinion=OpinionSection(
            heading=OPINION_HEADING, origin=opinion.origin,
            may_be_incomplete=opinion.may_be_incomplete,
            incomplete_note=INCOMPLETE_NOTE if opinion.may_be_incomplete else None,
            patient_summary=opinion.patient_summary,
            differential_diagnosis=list(opinion.differential_diagnosis),
            suggested_next_steps=list(opinion.suggested_next_steps),
            guideline_recommendations=list(opinion.guideline_recommendations),
            medication_proposals=list(opinion.medication_proposals),
            possible_gaps=list(opinion.possible_gaps),
            quotes=list(opinion.quotes)),
        sources=list(sources),
        pipeline=[PipelineLine(step_id=s.step_id, status=s.status,
                               note=STEP_NOTE["timed_out"] if s.timed_out
                               else STEP_NOTE.get(s.status.value, STEP_NOTE["pending"]))
                  for s in steps],
        scripted_note=SCRIPTED_NOTE if scripted else None,
        generated_at=now,
    )

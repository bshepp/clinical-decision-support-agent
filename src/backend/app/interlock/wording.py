"""Fixed wording for every lock reason. No model-written text lives here."""
from __future__ import annotations

from typing import Sequence

from app.interlock.types import LockKind, LockResult, Outcome, REASON_OUTCOME, Reason

REASON_TEXT: dict[Reason, str] = {
    Reason.NO_INTERACTION_LISTED: "no interaction listed with {others}",
    Reason.INTERACTION_LISTED: "interaction listed with {others}",
    Reason.NO_ALLERGY_MATCH: "no match with the recorded allergies ({allergens})",
    Reason.NO_KNOWN_DRUG_ALLERGIES: "the note states no known drug allergies",
    Reason.ALLERGY_MATCH: "matches a recorded allergy ({allergens})",
    Reason.QUOTE_MATCHES: "found word for word in entry {entry_id}",
    Reason.QUOTE_NOT_IN_ENTRY: "a statement attributed to {entry_title} was not found in it",
    Reason.SOURCE_NOT_INSTALLED: "no {kind} source installed",
    Reason.SOURCE_ERROR: "the source could not be reached or returned an error",
    Reason.NAME_NOT_RECOGNISED: "drug name not recognised",
    Reason.COMPARISON_NOT_RECOGNISED: "a drug in the comparison list was not recognised",
    Reason.DRUG_NOT_IN_SOURCE: "the source does not list {names}",
    Reason.PAIR_NOT_COVERED: "the source does not cover the pair {pair}",
    Reason.PATIENT_LIST_UNRELIABLE: "the patient's medication and allergy lists could not be extracted reliably",
    Reason.NOTHING_TO_COMPARE: "no other drugs were found to compare against",
    Reason.NO_ALLERGY_INFORMATION: "no allergy information was recorded",
    Reason.ALLERGEN_UNRESOLVED: "a recorded allergy could not be matched to a drug or drug class",
    Reason.CLASS_NOT_COVERED: "the source has no drug-class data for {names}",
    Reason.ENTRY_NOT_FOUND: "the cited guideline entry was not found",
    Reason.QUOTE_TOO_SHORT: "the quoted text is too short to check (under five words)",
    Reason.RETRIEVAL_FAILED: "guideline retrieval failed",
    Reason.TURNED_OFF: "turned off for this request",
    Reason.LOCK_FAILED: "the check failed or timed out",
    Reason.NOT_RUN: "the check did not run",
    Reason.NO_VALID_RECEIPT: "no valid receipt for this check",
}

OUTCOME_LABEL = {
    Outcome.CLEAR: "CLEAR",
    Outcome.FLAGGED: "FLAGGED",
    Outcome.NOT_CHECKED: "NOT CHECKED",
}

CHECKS_HEADING = "Checks: decided by lookups, not by the model"
OPINION_HEADING = "Model opinion: not verified by any source"
RELEASED_FOOTNOTE = "These lookups found nothing. That is all this means."
NOT_CHECKED_BY_THIS_SYSTEM = [
    "dose", "kidney or liver adjustment", "pregnancy", "duplicate therapy",
    "drug-condition contraindications", "cross-reactivity between drug classes",
]
INCOMPLETE_NOTE = "The model's output was cut short and repaired. It may be incomplete."
SCRIPTED_NOTE = "Scripted model output: this run replays a prepared script, not a live model."
SCAN_NOT_INSTALLED_NOTE = (
    "The text scan for drug names did not run: no drug-name list is installed. "
    "Drugs the model left out were not caught."
)
STEP_NOTE = {"completed": "ok", "failed": "failed", "timed_out": "timed out",
             "skipped": "skipped", "pending": "not run", "running": "not run"}


def reason_text(reason: Reason, **params: str) -> str:
    return REASON_TEXT[reason].format(**params)


def not_checked(
    lock: LockKind,
    reason: Reason,
    *,
    unchecked_item_ids: Sequence[str] = (),
    **params: str,
) -> LockResult:
    if REASON_OUTCOME[reason] is not Outcome.NOT_CHECKED:
        raise ValueError(f"{reason.value} is not a not_checked reason")
    params.setdefault("kind", lock.value)
    return LockResult(
        lock=lock,
        outcome=Outcome.NOT_CHECKED,
        reason=reason,
        text=reason_text(reason, **params),
        unchecked_item_ids=list(unchecked_item_ids),
    )

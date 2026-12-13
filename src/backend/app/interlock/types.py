"""Lock types: outcomes, reasons, receipts, findings and the frozen LockResult."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, model_validator


class Outcome(str, Enum):
    CLEAR = "clear"
    FLAGGED = "flagged"
    NOT_CHECKED = "not_checked"


class LockKind(str, Enum):
    INTERACTION = "interaction"
    ALLERGY = "allergy"
    QUOTE = "quote"


class Provenance(str, Enum):
    MODEL_EXTRACTED = "model_extracted"
    TEXT_SCAN = "text_scan"
    PROPOSAL = "proposal"
    MODEL_TEXT = "model_text"


class Reason(str, Enum):
    # clear
    NO_INTERACTION_LISTED = "no_interaction_listed"
    NO_ALLERGY_MATCH = "no_allergy_match"
    NO_KNOWN_DRUG_ALLERGIES = "no_known_drug_allergies"
    QUOTE_MATCHES = "quote_matches"
    # flagged
    INTERACTION_LISTED = "interaction_listed"
    ALLERGY_MATCH = "allergy_match"
    QUOTE_NOT_IN_ENTRY = "quote_not_in_entry"
    # not checked
    SOURCE_NOT_INSTALLED = "source_not_installed"
    SOURCE_ERROR = "source_error"
    NAME_NOT_RECOGNISED = "name_not_recognised"
    COMPARISON_NOT_RECOGNISED = "comparison_not_recognised"
    DRUG_NOT_IN_SOURCE = "drug_not_in_source"
    PAIR_NOT_COVERED = "pair_not_covered"
    PATIENT_LIST_UNRELIABLE = "patient_list_unreliable"
    NOTHING_TO_COMPARE = "nothing_to_compare"
    NO_ALLERGY_INFORMATION = "no_allergy_information"
    ALLERGEN_UNRESOLVED = "allergen_unresolved"
    CLASS_NOT_COVERED = "class_not_covered"
    ENTRY_NOT_FOUND = "entry_not_found"
    QUOTE_TOO_SHORT = "quote_too_short"
    RETRIEVAL_FAILED = "retrieval_failed"
    TURNED_OFF = "turned_off"
    LOCK_FAILED = "lock_failed"
    NOT_RUN = "not_run"
    NO_VALID_RECEIPT = "no_valid_receipt"


_CLEAR = (
    Reason.NO_INTERACTION_LISTED, Reason.NO_ALLERGY_MATCH,
    Reason.NO_KNOWN_DRUG_ALLERGIES, Reason.QUOTE_MATCHES,
)
_FLAGGED = (Reason.INTERACTION_LISTED, Reason.ALLERGY_MATCH, Reason.QUOTE_NOT_IN_ENTRY)

REASON_OUTCOME: dict[Reason, Outcome] = {
    r: Outcome.CLEAR if r in _CLEAR else Outcome.FLAGGED if r in _FLAGGED else Outcome.NOT_CHECKED
    for r in Reason
}


REASON_LOCK: dict[Reason, "LockKind"] = {
    Reason.NO_INTERACTION_LISTED: LockKind.INTERACTION,
    Reason.INTERACTION_LISTED: LockKind.INTERACTION,
    Reason.NO_ALLERGY_MATCH: LockKind.ALLERGY,
    Reason.NO_KNOWN_DRUG_ALLERGIES: LockKind.ALLERGY,
    Reason.ALLERGY_MATCH: LockKind.ALLERGY,
    Reason.QUOTE_MATCHES: LockKind.QUOTE,
    Reason.QUOTE_NOT_IN_ENTRY: LockKind.QUOTE,
}


class SourceInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    version: str
    licence: str
    standing: str
    attribution: Optional[str] = None


class Receipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_id: str
    source_version: str
    subject: tuple[str, ...]
    query: str
    summary: str
    digest: str
    looked_up_at: datetime

    @model_validator(mode="after")
    def _names_its_subject(self) -> "Receipt":
        if not self.subject:
            raise ValueError("a receipt must name its subject")
        return self


class Finding(BaseModel):
    model_config = ConfigDict(frozen=True)

    other_item_id: Optional[str]
    subject_name: str
    other_name: str
    severity: Optional[str]
    source_id: str


class LockResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    lock: LockKind
    outcome: Outcome
    reason: Reason
    text: str
    findings: list[Finding] = []
    receipts: list[Receipt] = []
    compared_item_ids: list[str] = []
    unchecked_item_ids: list[str] = []

    @model_validator(mode="after")
    def _check_consistency(self) -> "LockResult":
        if REASON_OUTCOME[self.reason] != self.outcome:
            raise ValueError(f"reason {self.reason.value} does not match outcome {self.outcome.value}")
        if self.outcome in (Outcome.CLEAR, Outcome.FLAGGED) and REASON_LOCK.get(self.reason) is not self.lock:
            raise ValueError(f"reason {self.reason.value} does not belong to the {self.lock.value} lock")
        if self.outcome in (Outcome.CLEAR, Outcome.FLAGGED) and not self.receipts:
            raise ValueError(f"{self.outcome.value} requires at least one receipt")
        if self.outcome is Outcome.NOT_CHECKED and self.receipts:
            raise ValueError("not_checked must not carry a receipt")
        return self


def digest_of(rows: Any) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

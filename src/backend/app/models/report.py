"""The interlocked report: what the locks decided, kept apart from what the model said.

Plain Pydantic models. Never a `response_model`. Model-written text may live only
in `as_written`, `allergies_as_written`, `cited_id_as_written` and under `opinion`.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel

from app.interlock.types import LockResult, Provenance, SourceInfo
from app.models.schemas import (
    AgentStepStatus, DiagnosisCandidate, MedicationIntent, MedicationProposal,
    PossibleGap, QuoteProposal, RecommendedAction,
)


class ItemGroup(str, Enum):
    PROPOSAL = "proposal"
    CURRENT_MEDICATION = "current_medication"
    MENTION = "mention"


class ItemStatus(str, Enum):
    RELEASED = "released"
    HELD = "held"


class ItemChecks(BaseModel):
    item_id: str
    group: ItemGroup
    as_written: str
    intent: Optional[MedicationIntent]
    normalised_names: list[str]
    keys: list[str]
    provenance: list[Provenance]
    results: list[LockResult]


class QuoteCheck(BaseModel):
    quote_id: str
    origin: Literal["synthesis", "gap"]
    cited_id_as_written: str
    entry_title: Optional[str]
    quoted_text: Optional[str]
    check: LockResult


class CheckOutcome(BaseModel):
    items: list[ItemChecks]
    quotes: list[QuoteCheck]
    allergies_as_written: list[str]
    no_known_allergies_phrase: Optional[str]
    scan_vocabulary_size: int
    scan_ignores: list[str]


class CheckedItem(BaseModel):
    item_id: str
    group: ItemGroup
    as_written: str
    intent: Optional[MedicationIntent]
    normalised_names: list[str]
    keys: list[str]
    provenance: list[Provenance]
    checks: list[LockResult]
    status: ItemStatus


class ChecksSection(BaseModel):
    heading: str
    held: list[CheckedItem]
    released: list[CheckedItem]
    current_medications: list[CheckedItem]
    mentions: list[CheckedItem]
    released_footnote: str
    not_checked_by_this_system: list[str]
    allergies_as_written: list[str]
    scan_ignores: list[str]
    scan_note: Optional[str]


class OpinionSection(BaseModel):
    heading: str
    origin: Literal["synthesis", "reasoning"]
    may_be_incomplete: bool
    incomplete_note: Optional[str]
    patient_summary: str
    differential_diagnosis: list[DiagnosisCandidate]
    suggested_next_steps: list[RecommendedAction]
    guideline_recommendations: list[str]
    medication_proposals: list[MedicationProposal]
    possible_gaps: list[PossibleGap]
    quotes: list[QuoteProposal]


class PipelineLine(BaseModel):
    step_id: str
    status: AgentStepStatus
    note: str


class InterlockedReport(BaseModel):
    checks: ChecksSection
    quotes: list[QuoteCheck]
    opinion: OpinionSection
    sources: list[SourceInfo]
    pipeline: list[PipelineLine]
    scripted_note: Optional[str]
    generated_at: datetime

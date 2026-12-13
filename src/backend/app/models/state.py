"""Pipeline state and the REST case result. Kept apart from schemas.py because they
hold the interlocked report, and the report's module imports schemas."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.models.report import CheckOutcome, InterlockedReport
from app.models.schemas import (
    AgentStep,
    ClinicalReasoningResult,
    GapDetectionResult,
    GuidelineRetrievalResult,
    PatientProfile,
    SynthesisOpinion,
)


class AgentState(BaseModel):
    """Full state of the agent pipeline for a given case."""
    case_id: str
    steps: List[AgentStep] = Field(default_factory=list)
    patient_profile: Optional[PatientProfile] = None
    patient_list_reliable: bool = True
    clinical_reasoning: Optional[ClinicalReasoningResult] = None
    guideline_retrieval: Optional[GuidelineRetrievalResult] = None
    gap_detection: Optional[GapDetectionResult] = None
    synthesis_opinion: Optional[SynthesisOpinion] = None
    # Raw lock results the assembler has not vetted. Kept in memory, never serialised:
    # a client must read the decision from the report, not from these.
    early_checks: Optional[CheckOutcome] = Field(default=None, exclude=True)
    final_checks: Optional[CheckOutcome] = Field(default=None, exclude=True)
    final_report: Optional[InterlockedReport] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class CaseResult(BaseModel):
    """API response with the full case result."""
    case_id: str
    state: AgentState
    report: Optional[InterlockedReport] = None

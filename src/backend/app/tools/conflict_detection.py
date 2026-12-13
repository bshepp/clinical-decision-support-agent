# [Track A: Baseline]
"""
Tool: Gap Detection

Compares retrieved clinical guidelines against the patient's data and asks the
model for possible gaps, omissions and conflicts. Opinion only: every gap's
supporting sentence is a quote that a lock checks later.

This step runs AFTER guideline retrieval and BEFORE synthesis.
"""
from __future__ import annotations

import logging
from typing import Optional

from app.models.schemas import (
    ClinicalReasoningResult,
    GapDetectionResult,
    GuidelineRetrievalResult,
    PatientProfile,
)
from app.services.medgemma import MedGemmaService, StructuredResult
from app.tools.synthesis import format_guidelines_for_model, format_reasoning

logger = logging.getLogger(__name__)


def format_profile(profile: Optional[PatientProfile]) -> str:
    if not profile:
        return "Patient profile not available"
    parts = [
        f"Age: {profile.age or 'Unknown'}, Gender: {profile.gender.value}",
        f"Chief Complaint: {profile.chief_complaint}",
        f"HPI: {profile.history_of_present_illness}",
    ]
    if profile.past_medical_history:
        parts.append(f"PMH: {', '.join(profile.past_medical_history)}")
    if profile.current_medications:
        meds = "; ".join(
            f"{m.name} {m.dose or ''}" for m in profile.current_medications
        )
        parts.append(f"Medications: {meds}")
    if profile.allergies:
        parts.append(f"Allergies: {', '.join(profile.allergies)}")
    if profile.lab_results:
        labs = "; ".join(
            f"{l.test_name}: {l.value}{' [ABNORMAL]' if l.is_abnormal else ''}"
            for l in profile.lab_results
        )
        parts.append(f"Labs: {labs}")
    if profile.vital_signs:
        vs = profile.vital_signs
        vitals = []
        if vs.blood_pressure:
            vitals.append(f"BP: {vs.blood_pressure}")
        if vs.heart_rate:
            vitals.append(f"HR: {vs.heart_rate}")
        if vs.temperature:
            vitals.append(f"Temp: {vs.temperature}")
        if vs.oxygen_saturation:
            vitals.append(f"SpO2: {vs.oxygen_saturation}")
        if vitals:
            parts.append(f"Vitals: {', '.join(vitals)}")
    return "\n".join(parts)


GAP_SYSTEM_PROMPT = """You are a clinical reviewer. Your only job is to compare the guideline
entries against this patient's data and point out possible gaps, omissions and conflicts.
You give opinions for a clinician to weigh. You do not decide anything.

The SOURCE CHECKS section was produced by code. Do not restate or contradict it, and do
not say that anything was checked or not checked.

RULES:
1. Only flag specific, actionable gaps. Each one must rest on a guideline entry and on
   specific patient data.
2. gap_type is one of:
   - omission: a guideline recommends something the patient is not receiving
   - contradiction: the patient's current treatment conflicts with guideline advice
   - dosage: a guideline dose adjustment applies to this patient (age, renal function, etc.)
   - monitoring: a guideline requires monitoring that is not documented as ordered
   - allergy_risk: a guideline-recommended treatment involves a drug the patient is allergic to
   - interaction_gap: a known drug interaction is not addressed in the care plan
3. severity is one of:
   - critical: immediate patient safety risk
   - high: significant concern needing prompt attention
   - moderate: important gap that should be addressed
   - low: minor optimization
4. For each gap, give its supporting sentence as a quote: copy the sentence word for word
   from one guideline entry and give that entry's id as guideline_id. Do not paraphrase
   inside a quote.
5. If there are no genuine gaps, return an empty list. Do not invent issues."""


GAP_PROMPT = """Compare the patient case against the guideline entries below.

═══ PATIENT PROFILE ═══
{patient_profile}

═══ CLINICAL REASONING ═══
{clinical_reasoning}

═══ SOURCE CHECKS (produced by code) ═══
{checks}

═══ GUIDELINE ENTRIES ═══
{guidelines}

For each gap give: gap_type, severity, patient_data (the specific data involved),
description (plain language), suggested_resolution, and quote (guideline_id and
quoted_text, copied word for word from that entry). Return every gap found, or an empty
list if none."""


class GapDetectionTool:
    """Asks the model for possible gaps against the guidelines. Opinion only."""

    def __init__(self, medgemma: Optional[MedGemmaService] = None):
        self.medgemma = medgemma or MedGemmaService()

    async def run(
        self,
        profile: PatientProfile,
        reasoning: ClinicalReasoningResult,
        checks_text: str,
        guidelines: Optional[GuidelineRetrievalResult],
    ) -> StructuredResult[GapDetectionResult]:
        if not guidelines or not guidelines.excerpts:
            logger.info("No guidelines available - skipping gap detection")
            return StructuredResult(
                value=GapDetectionResult(), repaired=False, finish_reason=None
            )

        prompt = GAP_PROMPT.format(
            patient_profile=format_profile(profile),
            clinical_reasoning=format_reasoning(reasoning),
            checks=checks_text,
            guidelines=format_guidelines_for_model(guidelines),
        )
        return await self.medgemma.generate_structured_detailed(
            prompt=prompt,
            response_model=GapDetectionResult,
            system_prompt=GAP_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=2000,
        )

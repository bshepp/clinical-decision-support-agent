# [Track A: Baseline]
"""
Tool: Opinion Synthesis

Asks the model for its opinion on the case: summary, differential, next steps,
medication proposals and guideline quotes. Opinion only. The code-run source
checks are shown to the model and never asked for.
"""
from __future__ import annotations

import logging
from typing import Optional

from app.models.schemas import (
    ClinicalReasoningResult,
    GapDetectionResult,
    GuidelineRetrievalResult,
    PatientProfile,
    SynthesisOpinion,
)
from app.services.medgemma import MedGemmaService, StructuredResult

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
        meds = "; ".join(f"{m.name} {m.dose or ''}" for m in profile.current_medications)
        parts.append(f"Medications: {meds}")
    if profile.allergies:
        parts.append(f"Allergies: {', '.join(profile.allergies)}")
    if profile.lab_results:
        labs = "; ".join(
            f"{l.test_name}: {l.value}{' [ABNORMAL]' if l.is_abnormal else ''}"
            for l in profile.lab_results
        )
        parts.append(f"Labs: {labs}")
    return "\n".join(parts)


def format_reasoning(reasoning: Optional[ClinicalReasoningResult]) -> str:
    if not reasoning:
        return "Clinical reasoning not available"
    parts = []
    if reasoning.differential_diagnosis:
        parts.append("Differential Diagnosis:")
        for i, dx in enumerate(reasoning.differential_diagnosis, 1):
            parts.append(
                f"  {i}. {dx.diagnosis} (likelihood: {dx.likelihood.value}) — {dx.reasoning}"
            )
    if reasoning.risk_assessment:
        parts.append(f"Risk Assessment: {reasoning.risk_assessment}")
    if reasoning.recommended_workup:
        parts.append("Recommended Workup:")
        for action in reasoning.recommended_workup:
            parts.append(
                f"  - [{action.priority.value.upper()}] {action.action} — {action.rationale}"
            )
    return "\n".join(parts)


def format_guidelines_for_model(guidelines: Optional[GuidelineRetrievalResult]) -> str:
    """Each excerpt as '[id: <id>] <title>' followed by its full text."""
    if not guidelines or not guidelines.excerpts:
        return "No guidelines retrieved"
    blocks = [
        f"[id: {excerpt.guideline_id or 'no id'}] {excerpt.title}\n{excerpt.excerpt}"
        for excerpt in guidelines.excerpts
    ]
    return "\n\n".join(blocks)


OPINION_SYSTEM_PROMPT = """You are a clinical decision support assistant. You give your
opinion on one patient case, for a clinician to read. You do not decide anything.

You are given the patient profile, an initial differential, possible gaps found by an
earlier step, guideline entries, and a section called SOURCE CHECKS.
The SOURCE CHECKS section was produced by code. Do not restate, summarise or contradict
it, and do not say that anything was checked or not checked. Leave it to the code.

Give only the following:
- a short patient summary
- a revised differential diagnosis, ranked, each with the evidence for and against
- suggested next steps (tests, referrals, monitoring), each with a priority and a reason
- guideline-concordant recommendations, in your own words
- medication_proposals: one entry for each drug you suggest starting, continuing,
  changing or stopping. Put only the drug's name in drug_name. Put intent as one of
  start, continue, change, stop. Put the dose in dose_text.
- quotes: copy the sentence word for word from one entry above and give that entry's id
  as guideline_id. Do not paraphrase inside a quote. If no entry fits, give no quote.

Be concise and clinically precise. This report supports a clinician's judgment and does
not replace it."""


OPINION_PROMPT = """═══ PATIENT PROFILE ═══
{patient_profile}

═══ INITIAL CLINICAL REASONING ═══
{clinical_reasoning}

═══ POSSIBLE GAPS FROM THE EARLIER STEP ═══
{gaps}

═══ GUIDELINE ENTRIES ═══
{guidelines}

═══ SOURCE CHECKS (produced by code) ═══
{checks}

Write your opinion now: patient summary, revised differential, suggested next steps,
guideline-concordant recommendations, medication_proposals, and quotes (each copied word
for word from one entry above, with that entry's id)."""


class OpinionSynthesisTool:
    """Asks the model for opinion only. The code-run checks are shown, never asked for."""

    def __init__(self, medgemma: Optional[MedGemmaService] = None):
        self.medgemma = medgemma or MedGemmaService()

    async def run(
        self,
        profile: PatientProfile,
        reasoning: ClinicalReasoningResult,
        checks_text: str,
        guidelines: Optional[GuidelineRetrievalResult],
        gaps: Optional[GapDetectionResult],
    ) -> StructuredResult[SynthesisOpinion]:
        prompt = OPINION_PROMPT.format(
            patient_profile=format_profile(profile),
            clinical_reasoning=format_reasoning(reasoning),
            gaps=self._format_gaps(gaps),
            guidelines=format_guidelines_for_model(guidelines),
            checks=checks_text,
        )
        return await self.medgemma.generate_structured_detailed(
            prompt=prompt,
            response_model=SynthesisOpinion,
            system_prompt=OPINION_SYSTEM_PROMPT,
            temperature=0.2,
            max_tokens=3000,
        )

    @staticmethod
    def _format_gaps(gaps: Optional[GapDetectionResult]) -> str:
        if not gaps or not gaps.gaps:
            return "None suggested"
        lines = []
        for i, g in enumerate(gaps.gaps, 1):
            lines.append(
                f"{i}. [{g.severity.value.upper()}] {g.gap_type.value.upper()}: "
                f"{g.description} (patient data: {g.patient_data})"
            )
        return "\n".join(lines)

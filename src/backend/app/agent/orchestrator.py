# [Track A: Baseline]
"""
Agent Orchestrator — the brain of the CDS Agent.

Controls the multi-step pipeline:
  1. parse       Parse patient data (MedGemma)
  2. reason      Clinical reasoning / differential diagnosis (MedGemma)
  3. drugs       Early source checks (code; context text for the next two model calls)
  4. guidelines  Guideline retrieval (RAG over ChromaDB; code)
  5. conflicts   Possible gaps against the guidelines (MedGemma, opinion only)
  6. synthesize  Opinion synthesis (MedGemma, opinion only)
  7. final_checks  A last lock pass over the final model output, then the report

The model proposes; code decides. The report is assembled only from the final
lock pass, which runs after the last model call. Nothing from the early checks
reaches the report.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import AsyncGenerator, Callable, Optional

from app.agent.assembler import (
    OpinionInput, assemble_report, collect_model_text, opinion_from_reasoning,
    opinion_from_synthesis,
)
from app.agent.checks import CheckRequest, render_checks_for_model, run_checks
from app.config import settings
from app.interlock.types import Reason
from app.models.report import InterlockedReport
from app.models.schemas import (
    AgentStep,
    AgentStepStatus,
    CaseSubmission,
    QuoteProposal,
)
from app.models.state import AgentState
from app.services.medgemma import MedGemmaService
from app.sources.registry import SourceSet, load_sources
from app.tools.clinical_reasoning import ClinicalReasoningTool
from app.tools.conflict_detection import GapDetectionTool
from app.tools.guideline_retrieval import GuidelineRetrievalTool
from app.tools.patient_parser import PatientParserTool
from app.tools.synthesis import OpinionSynthesisTool


logger = logging.getLogger(__name__)

# Type for the callback that streams step updates
StepCallback = Callable[[AgentStep], None]


class Orchestrator:
    """
    Orchestrates the clinical decision support agent pipeline.

    Usage:
        orchestrator = Orchestrator()
        async for step_update in orchestrator.run(case):
            # stream step_update to frontend
            ...
        result = orchestrator.get_result()
    """

    def __init__(self, model: Optional[MedGemmaService] = None, sources: Optional[SourceSet] = None):
        # One model instance, shared by every model tool. Only one model call runs at a time.
        self.model = model if model is not None else MedGemmaService()
        self.patient_parser = PatientParserTool(self.model)
        self.clinical_reasoning = ClinicalReasoningTool(self.model)
        self.guideline_retrieval = GuidelineRetrievalTool()
        self.gap_detection = GapDetectionTool(self.model)
        self.synthesis = OpinionSynthesisTool(self.model)
        self.sources = sources if sources is not None else load_sources()

        # State
        self._state: Optional[AgentState] = None
        self._case: Optional[CaseSubmission] = None
        self._run_started: Optional[datetime] = None
        self._parse_incomplete = False
        self._reason_incomplete = False
        self._synthesis_incomplete = False

    @property
    def state(self) -> Optional[AgentState]:
        return self._state

    def _create_steps(self, case: CaseSubmission) -> list[AgentStep]:
        """Define the pipeline steps based on the case configuration."""
        steps = [
            AgentStep(step_id="parse", step_name="Parsing Patient Data", tool_name="patient_parser"),
            AgentStep(step_id="reason", step_name="Clinical Reasoning", tool_name="clinical_reasoning"),
        ]
        if case.include_drug_check:
            steps.append(AgentStep(step_id="drugs", step_name="Early source checks", tool_name="source_locks"))
        if case.include_guidelines:
            steps.append(AgentStep(step_id="guidelines", step_name="Guideline Retrieval",
                                   tool_name="guideline_retrieval"))
            steps.append(AgentStep(step_id="conflicts", step_name="Gap Detection", tool_name="gap_detection"))
        steps.append(AgentStep(step_id="synthesize", step_name="Synthesizing Opinion",
                               tool_name="opinion_synthesis"))
        steps.append(AgentStep(step_id="final_checks", step_name="Final checks and report",
                               tool_name="source_locks"))
        return steps

    async def run(self, case: CaseSubmission) -> AsyncGenerator[AgentStep, None]:
        """
        Run the full agent pipeline. Yields step updates as they happen.

        Steps run one after another, except that the early source checks and
        guideline retrieval run in parallel (both are code; no two model calls
        ever overlap). If parse or reasoning fails, the remaining steps are
        skipped and there is no report.
        """
        # Full UUID — used as an unguessable capability token for case retrieval.
        case_id = str(uuid.uuid4())
        steps = self._create_steps(case)

        # Timezone-aware throughout: the assembler rejects any receipt older than run_started.
        self._run_started = datetime.now(timezone.utc)
        self._case = case
        self._parse_incomplete = self._reason_incomplete = self._synthesis_incomplete = False
        self._state = AgentState(case_id=case_id, steps=steps, started_at=self._run_started)

        try:
            # ── Step 1: Parse patient data ──
            yield self._mark_running("parse")
            step = await self._run_step("parse", self._step_parse, case.patient_text)
            yield step

            if step.status == AgentStepStatus.FAILED:
                for skipped in self._skip_remaining_steps("parse"):
                    yield skipped
                self._state.completed_at = datetime.now(timezone.utc)
                return

            # ── Step 2: Clinical reasoning ──
            yield self._mark_running("reason")
            step = await self._run_step("reason", self._step_reason)
            yield step

            if step.status == AgentStepStatus.FAILED:
                for skipped in self._skip_remaining_steps("reason"):
                    yield skipped
                self._state.completed_at = datetime.now(timezone.utc)
                return

            # ── Steps 3 & 4: early source checks + guideline retrieval (parallel; both code) ──
            parallel_tasks = []
            if case.include_drug_check:
                yield self._mark_running("drugs")
                parallel_tasks.append(("drugs", self._step_early_checks))
            if case.include_guidelines:
                yield self._mark_running("guidelines")
                parallel_tasks.append(("guidelines", self._step_guidelines))

            if parallel_tasks:
                results = await asyncio.gather(
                    *[self._run_step(sid, fn) for sid, fn in parallel_tasks],
                    return_exceptions=True,
                )
                for result in results:
                    if not isinstance(result, Exception):
                        yield result

            # ── Step 5: Gap detection (opinion only) ──
            if case.include_guidelines:
                yield self._mark_running("conflicts")
                yield await self._run_step("conflicts", self._step_gaps)

            # ── Step 6: Opinion synthesis ──
            yield self._mark_running("synthesize")
            yield await self._run_step("synthesize", self._step_synthesize)

            # ── Step 7: final lock pass on the last model output, then the report ──
            opinion = self._choose_opinion()
            yield self._mark_running("final_checks")
            step = await self._run_step("final_checks", self._step_final_checks, opinion)
            self._state.final_report = self._assemble(opinion)
            report = self._state.final_report
            step.output_summary = (
                f"{len(report.checks.released)} proposal(s) released, "
                f"{len(report.checks.held)} held"
            )
            yield step

            self._state.completed_at = datetime.now(timezone.utc)

        except Exception as e:
            # Mark remaining steps as failed
            for step in self._state.steps:
                if step.status == AgentStepStatus.PENDING:
                    step.status = AgentStepStatus.FAILED
                    step.error = f"Pipeline aborted: {str(e)}"
            raise

    def _skip_remaining_steps(self, after_step_id: str) -> list[AgentStep]:
        """Mark all steps after after_step_id as skipped. Returns them for yielding."""
        skipped = []
        found = False
        for step in self._state.steps:
            if step.step_id == after_step_id:
                found = True
                continue
            if found and step.status == AgentStepStatus.PENDING:
                step.status = AgentStepStatus.SKIPPED
                step.error = f"Skipped: prerequisite step '{after_step_id}' failed"
                skipped.append(step)
        return skipped

    def _mark_running(self, step_id: str) -> AgentStep:
        """Mark a step as RUNNING and return it for immediate yielding."""
        step = self._get_step(step_id)
        step.status = AgentStepStatus.RUNNING
        return step

    async def _run_step(self, step_id: str, fn, *args) -> AgentStep:
        """Execute a single step, tracking status and timing."""
        step = self._get_step(step_id)
        step.status = AgentStepStatus.RUNNING
        start = time.monotonic()

        try:
            # Hard wall-clock cap so a hung MedGemma call fails THIS step gracefully
            # rather than stalling the whole pipeline (covers REST/WS/MCP/FHIR paths).
            await asyncio.wait_for(fn(*args), timeout=settings.agent_step_timeout_seconds)
            step.status = AgentStepStatus.COMPLETED
        except asyncio.TimeoutError:
            step.status = AgentStepStatus.FAILED
            step.timed_out = True
            step.error = f"Step timed out after {settings.agent_step_timeout_seconds}s"
        except Exception as e:
            step.status = AgentStepStatus.FAILED
            step.error = str(e)
        finally:
            step.duration_ms = int((time.monotonic() - start) * 1000)

        return step

    def _get_step(self, step_id: str) -> AgentStep:
        for step in self._state.steps:
            if step.step_id == step_id:
                return step
        raise ValueError(f"Unknown step: {step_id}")

    def _step_completed(self, step_id: str) -> bool:
        return any(s.step_id == step_id and s.status == AgentStepStatus.COMPLETED
                   for s in self._state.steps)

    # ──────────────────────────────────────────────
    # Step implementations
    # ──────────────────────────────────────────────

    async def _step_parse(self, patient_text: str):
        """Step 1: Parse raw patient text into structured profile."""
        parsed = await self.patient_parser.run(patient_text)
        profile = parsed.profile
        self._state.patient_profile = profile
        self._state.patient_list_reliable = parsed.structured and not parsed.may_be_incomplete
        self._parse_incomplete = parsed.may_be_incomplete

        step = self._get_step("parse")
        step.input_summary = patient_text[:100] + "..." if len(patient_text) > 100 else patient_text
        step.output_summary = f"Parsed: {profile.chief_complaint}, {len(profile.current_medications)} meds, {len(profile.lab_results)} labs"

    async def _step_reason(self):
        """Step 2: Clinical reasoning over the structured patient profile."""
        if not self._state.patient_profile:
            raise RuntimeError("Patient profile not available — parse step must run first")

        detailed = await self.clinical_reasoning.run_detailed(self._state.patient_profile)
        result = detailed.value
        self._state.clinical_reasoning = result
        self._reason_incomplete = detailed.may_be_incomplete

        step = self._get_step("reason")
        step.output_summary = (
            f"{len(result.differential_diagnosis)} diagnoses, "
            f"{len(result.recommended_workup)} recommendations"
        )

    def _check_request(
        self,
        opinion: OpinionInput,
        *,
        quotes: list,
        retrieval_ok: bool,
    ) -> CheckRequest:
        profile = self._state.patient_profile
        return CheckRequest(
            patient_text=self._case.patient_text,
            extracted_medications=[m.name for m in profile.current_medications],
            extracted_allergies=list(profile.allergies),
            list_reliable=self._state.patient_list_reliable,
            proposals=list(opinion.medication_proposals),
            model_text=collect_model_text(opinion),
            quotes=quotes,
            drug_check_enabled=self._case.include_drug_check,
            guidelines_enabled=self._case.include_guidelines,
            retrieval_ok=retrieval_ok,
        )

    async def _step_early_checks(self):
        """Step 3: lock pass over the reasoning step's output. Its text only gives the
        later model calls context; nothing from it reaches the report."""
        opinion = opinion_from_reasoning(
            self._state.clinical_reasoning, self._state.patient_profile, [], False)
        outcome = await run_checks(
            self._check_request(opinion, quotes=[], retrieval_ok=True),
            self.sources, now=datetime.now(timezone.utc))
        self._state.early_checks = outcome

        step = self._get_step("drugs")
        step.output_summary = f"{len(outcome.items)} medication(s) checked"

    async def _step_guidelines(self):
        """Step 4: Retrieve relevant clinical guidelines via RAG."""
        if not self._state.clinical_reasoning:
            raise RuntimeError("Clinical reasoning not available")

        # Build query from the top diagnosis
        top_dx = self._state.clinical_reasoning.differential_diagnosis
        if top_dx:
            query = f"{top_dx[0].diagnosis} clinical guidelines management"
        else:
            query = self._state.patient_profile.chief_complaint + " clinical guidelines"

        result = await self.guideline_retrieval.run(query)
        self._state.guideline_retrieval = result

        step = self._get_step("guidelines")
        step.output_summary = f"{len(result.excerpts)} guideline excerpts retrieved"

    async def _step_gaps(self):
        """Step 5: Ask the model for possible gaps against the guidelines (opinion only)."""
        detailed = await self.gap_detection.run(
            self._state.patient_profile,
            self._state.clinical_reasoning,
            render_checks_for_model(self._state.early_checks),
            self._state.guideline_retrieval,
        )
        self._state.gap_detection = detailed.value

        step = self._get_step("conflicts")
        n = len(detailed.value.gaps)
        step.output_summary = "No possible gaps suggested" if n == 0 else f"{n} possible gap(s) suggested"

    async def _step_synthesize(self):
        """Step 6: Ask the model for its opinion on the whole case."""
        detailed = await self.synthesis.run(
            self._state.patient_profile,
            self._state.clinical_reasoning,
            render_checks_for_model(self._state.early_checks),
            self._state.guideline_retrieval,
            self._state.gap_detection,
        )
        self._state.synthesis_opinion = detailed.value
        self._synthesis_incomplete = detailed.may_be_incomplete

        step = self._get_step("synthesize")
        step.output_summary = "Model opinion generated"

    def _choose_opinion(self) -> OpinionInput:
        """The synthesis if it completed, otherwise the reasoning step's output."""
        gaps = list(self._state.gap_detection.gaps) if self._state.gap_detection else []
        if self._step_completed("synthesize") and self._state.synthesis_opinion is not None:
            try:
                return opinion_from_synthesis(
                    self._state.synthesis_opinion, gaps,
                    self._synthesis_incomplete or self._parse_incomplete)
            except Exception:
                logger.exception("Building the opinion from the synthesis failed; "
                                 "using the reasoning step's opinion")
        return opinion_from_reasoning(
            self._state.clinical_reasoning, self._state.patient_profile, gaps,
            self._reason_incomplete or self._parse_incomplete)

    async def _step_final_checks(self, opinion: OpinionInput):
        """Step 7: the lock pass the report is built from. Runs from scratch on the chosen
        opinion, after the last model call. state.final_checks is set only when it succeeds."""
        quotes: list[tuple[str, QuoteProposal]] = (
            [("synthesis", q) for q in opinion.quotes]
            + [("gap", g.quote) for g in opinion.possible_gaps if g.quote is not None])
        outcome = await run_checks(
            self._check_request(opinion, quotes=quotes, retrieval_ok=self._step_completed("guidelines")),
            self.sources, now=datetime.now(timezone.utc))
        self._state.final_checks = outcome

    def _assemble(self, opinion: OpinionInput) -> InterlockedReport:
        """Build the report from the final lock pass only. When that step failed or timed
        out there is no outcome, and the assembler holds everything."""
        def build(outcome) -> InterlockedReport:
            return assemble_report(
                opinion=opinion,
                outcome=outcome,
                failure=Reason.LOCK_FAILED,
                fallback_current=[m.name for m in self._state.patient_profile.current_medications],
                sources=self.sources.infos(),
                steps=self._state.steps,
                scripted=getattr(self.model, "is_scripted", False),
                run_started=self._run_started,
                now=datetime.now(timezone.utc),
            )

        try:
            return build(self._state.final_checks)
        except Exception:
            logger.exception("Assembling the report from the final checks failed; "
                             "assembling it with every medication held")
            return build(None)

    def get_result(self) -> Optional[InterlockedReport]:
        """Return the final report, if reasoning succeeded."""
        if self._state:
            return self._state.final_report
        return None

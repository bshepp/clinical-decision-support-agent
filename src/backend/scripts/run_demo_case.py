"""Run one bundled demo case and print the report as plain text, in the order of spec section 7.6.

Run from src/backend:
  venv/Scripts/python.exe -I scripts/run_demo_case.py <case_id> [--outage names|interactions|guidelines]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.api import runtime  # noqa: E402
from app.config import settings  # noqa: E402
from app.demo.loader import list_demo_cases  # noqa: E402
from app.interlock.types import Outcome  # noqa: E402
from app.interlock.wording import OUTCOME_LABEL  # noqa: E402
from app.models.report import CheckedItem, InterlockedReport  # noqa: E402
from app.models.schemas import CaseSubmission  # noqa: E402
from app.sources.registry import Outage  # noqa: E402

MARK = {Outcome.CLEAR: "v", Outcome.FLAGGED: "x", Outcome.NOT_CHECKED: "?"}


def _item_lines(item: CheckedItem, versions: dict[str, str]) -> list[str]:
    worst = Outcome.CLEAR
    for check in item.checks:
        if check.outcome is Outcome.FLAGGED:
            worst = Outcome.FLAGGED
            break
        if check.outcome is Outcome.NOT_CHECKED:
            worst = Outcome.NOT_CHECKED
    intent = item.intent.value.capitalize() + " " if item.intent is not None else ""
    lines = [f"   {MARK[worst]} {intent}{item.as_written}"]
    for check in item.checks:
        lines.append(f"       {check.lock.value}: {OUTCOME_LABEL[check.outcome]}: {check.text}")
        printed: set[tuple] = set()    # an identical finding line prints once; the report keeps both
        for finding in check.findings:
            level = f" (level {finding.severity})" if finding.severity else ""
            line = f"         {finding.subject_name} with {finding.other_name}{level}"
            if (line, finding.source_id) not in printed:
                printed.add((line, finding.source_id))
                lines.append(line)
        for source_id in sorted({r.source_id for r in check.receipts}):
            lines.append(f"         source: {source_id} {versions.get(source_id, '')}".rstrip())
    return lines


def render(report: InterlockedReport) -> str:
    versions = {s.id: s.version for s in report.sources}
    c = report.checks
    out: list[str] = [c.heading.upper()]
    out.append(f"  HELD ({len(c.held)})")
    for item in c.held:
        out += _item_lines(item, versions)
    out.append(f"  RELEASED ({len(c.released)})")
    for item in c.released:
        out += _item_lines(item, versions)
    if c.released:
        out.append(f"       {c.released_footnote}")
    out.append("  CURRENT MEDICATIONS (from the note)")
    for item in c.current_medications:
        out += _item_lines(item, versions)
    out.append("  ALSO MENTIONED IN THE MODEL'S TEXT")
    for item in c.mentions:
        out += _item_lines(item, versions)
    out.append("  NOT CHECKED BY THIS SYSTEM")
    out.append("     " + ", ".join(c.not_checked_by_this_system))
    if c.allergies_as_written:
        out.append("  Allergies as written: " + "; ".join(c.allergies_as_written))
    if c.scan_note:
        out.append("  " + c.scan_note)
    if c.scan_ignores:
        out.append("  Words the medication scan ignores: " + ", ".join(c.scan_ignores))
    out.append("")
    out.append("GUIDELINE QUOTES")
    if not report.quotes:
        out.append("   (none)")
    for quote in report.quotes:
        shown = f'"{quote.quoted_text}"' if quote.quoted_text else "a statement attributed to a guideline"
        out.append(f"   {MARK[quote.check.outcome]} {shown}  [{quote.cited_id_as_written}]")
        out.append(f"       {OUTCOME_LABEL[quote.check.outcome]}: {quote.check.text}")
    out.append("")
    o = report.opinion
    out.append(o.heading.upper())
    if o.incomplete_note:
        out.append("   " + o.incomplete_note)
    out.append(f"   Summary: {o.patient_summary}")
    for dx in o.differential_diagnosis:
        out.append(f"   Differential: {dx.diagnosis} ({dx.likelihood.value})")
    for step in o.suggested_next_steps:
        out.append(f"   Next step: {step.action}")
    for rec in o.guideline_recommendations:
        out.append(f"   Guideline note: {rec}")
    out.append("")
    out.append("PIPELINE")
    out.append("   " + ", ".join(f"{p.step_id} {p.note}" for p in report.pipeline))
    out.append("")
    out.append("SOURCES")
    for s in report.sources:
        out.append(f"   {s.id} {s.version}: {s.standing}")
        out.append(f"       licence: {s.licence}")
        if s.attribution:
            out.append(f"       {s.attribution}")
    if report.scripted_note:
        out.append("")
        out.append(report.scripted_note)
    return "\n".join(out)


async def run(case_id: str, outage: str | None) -> str:
    settings.demo_mode = True
    case = CaseSubmission(patient_text="x" * 20, demo_case=case_id,
                          simulate_outage=Outage(outage) if outage else None)
    orchestrator = runtime.build_orchestrator(case)
    async for _ in orchestrator.run(case):
        pass
    report = orchestrator.get_result()
    if report is None:
        return "The run produced no report."
    return render(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id", choices=[c.case_id for c in list_demo_cases()])
    parser.add_argument("--outage", choices=[o.value for o in Outage])
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(asyncio.run(run(args.case_id, args.outage)))

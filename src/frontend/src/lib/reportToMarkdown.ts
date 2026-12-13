import {
  CURRENT_MEDICATIONS_HEADING,
  CheckedItem,
  InterlockedReport,
  LockResult,
  PROVENANCE_LABEL,
  findingLine,
  itemFindings,
  itemName,
  statusStyle,
} from "./reportTypes";

const NONE = "None.";

function receiptLines(check: LockResult, indent: string): string[] {
  return check.receipts.map((r) => `${indent}- receipt: ${r.source_id} ${r.source_version}: ${r.summary}`);
}

function itemLines(item: CheckedItem): string[] {
  const lines: string[] = [];
  const origin = item.provenance.map((p) => PROVENANCE_LABEL[p] ?? p).join("; ");
  lines.push(`- **${itemName(item)}** (${origin})`);
  const findings = itemFindings(item.checks);
  item.checks.forEach((check, i) => {
    lines.push(`  - [${statusStyle(check.outcome).label}] ${check.lock}: ${check.text}`);
    findings[i].forEach((f) => lines.push(`    - ${findingLine(f)}`));
    lines.push(...receiptLines(check, "    "));
  });
  return lines;
}

function itemSection(title: string, items: CheckedItem[], note?: string): string[] {
  const lines = [`### ${title}`, ""];
  if (items.length === 0) lines.push(NONE);
  else items.forEach((it) => lines.push(...itemLines(it)));
  lines.push("");
  if (note) lines.push(`*${note}*`, "");
  return lines;
}

function bullets(values: string[]): string[] {
  return values.length === 0 ? [NONE] : values.map((v) => `- ${v}`);
}

/**
 * Convert an interlocked report to Markdown, in the same order as the page:
 * checks, guideline quotes, model opinion, sources, pipeline.
 */
export function reportToMarkdown(report: InterlockedReport): string {
  const { checks, opinion } = report;
  const lines: string[] = [];

  lines.push("# Clinical Decision Support Report", "");
  lines.push(`*Generated ${report.generated_at}*`, "");
  if (report.scripted_note) lines.push(`*${report.scripted_note}*`, "");

  lines.push(`## ${checks.heading}`, "");
  lines.push(...itemSection("Held", checks.held));
  lines.push(...itemSection("Released", checks.released, checks.released_footnote));
  lines.push(...itemSection(CURRENT_MEDICATIONS_HEADING, checks.current_medications));
  lines.push(...itemSection("Also mentioned in the model's text", checks.mentions));
  lines.push("### Not checked by this system", "", ...bullets(checks.not_checked_by_this_system), "");
  lines.push("### Scan notes", "");
  if (checks.scan_note) lines.push(checks.scan_note, "");
  lines.push("**Allergies as written**", "", ...bullets(checks.allergies_as_written), "");
  lines.push(
    "**Words the medication scan ignores (the substances among them are still read in allergy statements)**",
    "",
    ...bullets(checks.scan_ignores),
    ""
  );

  lines.push("## Guideline quotes", "");
  if (report.quotes.length === 0) lines.push(NONE);
  report.quotes.forEach((q) => {
    lines.push(`- [${statusStyle(q.check.outcome).label}] ${q.entry_title ?? q.cited_id_as_written} (${q.origin})`);
    if (q.quoted_text !== null) lines.push(`  > ${q.quoted_text}`);
    lines.push(`  - ${q.check.text}`);
    lines.push(...receiptLines(q.check, "  "));
  });
  lines.push("");

  lines.push(`## ${opinion.heading}`, "");
  if (opinion.incomplete_note) lines.push(`*${opinion.incomplete_note}*`, "");
  lines.push("### Patient summary", "", opinion.patient_summary || NONE, "");
  lines.push("### Differential diagnosis", "");
  if (opinion.differential_diagnosis.length === 0) lines.push(NONE);
  opinion.differential_diagnosis.forEach((d) => {
    lines.push(`- **${d.diagnosis}** (${d.likelihood})`);
    if (d.reasoning) lines.push(`  - Reasoning: ${d.reasoning}`);
    if (d.supporting_evidence.length) lines.push(`  - Evidence: ${d.supporting_evidence.join("; ")}`);
  });
  lines.push("", "### Suggested next steps", "");
  lines.push(
    ...(opinion.suggested_next_steps.length === 0
      ? [NONE]
      : opinion.suggested_next_steps.map(
          (a) => `- [${a.priority}] ${a.action}${a.rationale ? ` - ${a.rationale}` : ""}`
        ))
  );
  lines.push("", "### Guideline recommendations", "", ...bullets(opinion.guideline_recommendations), "");
  lines.push("### Medication proposals", "");
  lines.push(
    ...(opinion.medication_proposals.length === 0
      ? [NONE]
      : opinion.medication_proposals.map(
          (m) =>
            `- ${m.drug_name} (${m.intent})${m.dose_text ? `, ${m.dose_text}` : ""}${m.rationale ? ` - ${m.rationale}` : ""}`
        ))
  );
  lines.push("", "### Possible gaps", "");
  if (opinion.possible_gaps.length === 0) lines.push(NONE);
  opinion.possible_gaps.forEach((g) => {
    lines.push(`- **${g.gap_type} (${g.severity})**: ${g.description}`);
    if (g.patient_data) lines.push(`  - Patient data: ${g.patient_data}`);
    if (g.suggested_resolution) lines.push(`  - Suggested resolution: ${g.suggested_resolution}`);
    if (g.quote) lines.push(`  > ${g.quote.guideline_id}: ${g.quote.quoted_text}`);
  });
  lines.push("", "### Quotes the model claims", "");
  if (opinion.quotes.length === 0) lines.push(NONE);
  opinion.quotes.forEach((q) => lines.push(`> ${q.guideline_id}: ${q.quoted_text}`, ""));
  lines.push("");

  lines.push("## Sources", "");
  if (report.sources.length === 0) lines.push(NONE);
  report.sources.forEach((s) => {
    lines.push(`- ${s.id} ${s.version} (${s.licence}): ${s.standing}`);
    if (s.attribution) lines.push(`  - ${s.attribution}`);
  });
  lines.push("");

  lines.push("## Pipeline", "");
  if (report.pipeline.length === 0) lines.push(NONE);
  report.pipeline.forEach((p) => lines.push(`- ${p.step_id}: ${p.note}`));
  lines.push("");

  return lines.join("\n");
}

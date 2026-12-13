import {
  CURRENT_MEDICATIONS_HEADING,
  CheckedItem,
  ChecksSection,
  InterlockedReport,
  LockResult,
  PROVENANCE_LABEL,
  findingLine,
  itemFindings,
  resolveItemRef,
  statusStyle,
} from "./reportTypes";

const NONE = "None.";

/** One definition of a line break: CRLF, CR, LF, VT, FF, NEL, LS and PS. */
const LINE_BREAK = "\\r\\n|[\\r\\n\\u000B\\u000C\\u0085\\u2028\\u2029]";

/** Line breaks collapsed to single spaces, so a value stays on one line. */
function oneLine(text: string): string {
  return text.replace(new RegExp(`\\s*(?:${LINE_BREAK})(?:\\s|${LINE_BREAK})*`, "g"), " ").trim();
}

/**
 * A value the model wrote or the note held, as a code span: the fence is one backtick longer than the
 * longest run in the value, with a space of padding when the value starts or ends with a backtick.
 * Markdown and HTML inside a code span are text. An empty value prints "(blank)".
 */
function code(value: string): string {
  const v = oneLine(value);
  if (v === "") return "(blank)";
  const longest = (v.match(/`+/g) ?? []).reduce((m, run) => Math.max(m, run.length), 0);
  const fence = "`".repeat(longest + 1);
  const pad = v.startsWith("`") || v.endsWith("`") ? " " : "";
  return `${fence}${pad}${v}${pad}${fence}`;
}

/**
 * Model-written text as a blockquote: "> " starts every line, continuation lines included.
 * "<" and "[" are backslash-escaped, so the text cannot make an HTML element, an autolink, a link or an
 * image. A backslash is escaped too, so one in the text cannot cancel the escape that follows it.
 */
function quote(text: string, indent = ""): string[] {
  return text
    .split(new RegExp(LINE_BREAK))
    .map((l) => `${indent}> ${l.replace(/[\\<[]/g, "\\$&")}`);
}

/** The ids in a check's comparison lists, named from the report's own items. */
function itemRefList(checks: ChecksSection, ids: string[]): string {
  return ids
    .map((id) => {
      const ref = resolveItemRef(checks, id);
      if (ref.kind === "directory") return ref.text;
      if (ref.kind === "written") return code(ref.item.as_written);
      return ref.id;
    })
    .join(", ");
}

function receiptLines(check: LockResult, indent: string): string[] {
  return check.receipts.map((r) => `${indent}- receipt: ${r.source_id} ${r.source_version}: ${r.summary}`);
}

function itemLines(item: CheckedItem, checks: ChecksSection): string[] {
  const lines: string[] = [];
  const origin = item.provenance.map((p) => PROVENANCE_LABEL[p] ?? p).join("; ");
  const intent = item.intent ? ` · ${item.intent}` : "";
  lines.push(`- ${code(item.as_written)} (${origin}${intent})`);
  const findings = itemFindings(item.checks);
  if (item.checks.length === 0) lines.push(`  - ${NONE}`);
  item.checks.forEach((check, i) => {
    lines.push(`  - [${statusStyle(check.outcome).label}] ${check.lock}: ${check.text}`);
    findings[i].forEach((f) => lines.push(`    - ${findingLine(f)}`));
    if (check.lock === "interaction" && check.compared_item_ids.length > 0)
      lines.push(`    - Compared against: ${itemRefList(checks, check.compared_item_ids)}`);
    if (check.lock === "interaction" && check.unchecked_item_ids.length > 0)
      lines.push(`    - Not compared: ${itemRefList(checks, check.unchecked_item_ids)}`);
    lines.push(...receiptLines(check, "    "));
  });
  return lines;
}

function itemSection(title: string, items: CheckedItem[], checks: ChecksSection, note?: string): string[] {
  const lines = [`### ${title}`, ""];
  if (items.length === 0) lines.push(NONE);
  else items.forEach((it) => lines.push(...itemLines(it, checks)));
  lines.push("");
  if (note && items.length > 0) lines.push(`*${note}*`, "");
  return lines;
}

function bullets(values: string[]): string[] {
  return values.length === 0 ? [NONE] : values.map((v) => `- ${oneLine(v)}`);
}

/** Bullets for values the model wrote or the note held: each a code span. */
function codeBullets(values: string[]): string[] {
  return values.length === 0 ? [NONE] : values.map((v) => `- ${code(v)}`);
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
  lines.push(...itemSection("Held", checks.held, checks));
  lines.push(...itemSection("Released", checks.released, checks, checks.released_footnote));
  lines.push(...itemSection(CURRENT_MEDICATIONS_HEADING, checks.current_medications, checks));
  lines.push(...itemSection("Also mentioned in the model's text", checks.mentions, checks));
  lines.push("### Not checked by this system", "", ...bullets(checks.not_checked_by_this_system), "");
  lines.push("### Scan notes", "");
  if (checks.scan_note) lines.push(checks.scan_note, "");
  lines.push("**Allergies as written**", "", ...codeBullets(checks.allergies_as_written), "");
  lines.push(
    "**Words the medication scan ignores (the substances among them are still read in allergy statements)**",
    "",
    ...bullets(checks.scan_ignores),
    ""
  );

  lines.push("## Guideline quotes", "");
  if (report.quotes.length === 0) lines.push(NONE);
  report.quotes.forEach((q) => {
    const heading = q.entry_title != null ? oneLine(q.entry_title) : `${code(q.cited_id_as_written)} (cited as written by the model)`;
    lines.push(`- [${statusStyle(q.check.outcome).label}] ${heading} (${q.origin})`);
    if (q.quoted_text !== null) lines.push(...quote(q.quoted_text, "  "));
    lines.push(`  - ${q.check.text}`);
    lines.push(...receiptLines(q.check, "  "));
  });
  lines.push("");

  lines.push(`## ${opinion.heading}`, "");
  if (opinion.incomplete_note) lines.push(`*${opinion.incomplete_note}*`, "");
  // Everything the model wrote sits in a blockquote, so none of it can pass for check output.
  const list = (values: string[]) => (values.length === 0 ? [NONE] : values.flatMap((v) => quote(`- ${v}`)));
  lines.push("### Patient summary", "", ...(opinion.patient_summary ? quote(opinion.patient_summary) : [NONE]), "");
  lines.push("### Differential diagnosis", "");
  lines.push(
    ...list(
      opinion.differential_diagnosis.map(
        (d) =>
          `**${d.diagnosis}** (${d.likelihood})` +
          (d.reasoning ? `\nReasoning: ${d.reasoning}` : "") +
          (d.supporting_evidence.length ? `\nEvidence: ${d.supporting_evidence.join("; ")}` : "")
      )
    )
  );
  lines.push("", "### Suggested next steps", "");
  lines.push(
    ...list(opinion.suggested_next_steps.map((a) => `[${a.priority}] ${a.action}${a.rationale ? ` - ${a.rationale}` : ""}`))
  );
  lines.push("", "### Guideline recommendations", "", ...list(opinion.guideline_recommendations), "");
  lines.push("### Medication proposals", "");
  lines.push(
    ...list(
      opinion.medication_proposals.map(
        (m) =>
          `${m.drug_name} (${m.intent})${m.dose_text ? `, ${m.dose_text}` : ""}${m.rationale ? ` - ${m.rationale}` : ""}`
      )
    )
  );
  lines.push("", "### Possible gaps", "");
  lines.push(
    ...list(
      opinion.possible_gaps.map(
        (g) =>
          `**${g.gap_type} (${g.severity})**: ${g.description}` +
          (g.patient_data ? `\nPatient data: ${g.patient_data}` : "") +
          (g.suggested_resolution ? `\nSuggested resolution: ${g.suggested_resolution}` : "") +
          (g.quote ? `\n${g.quote.guideline_id}: ${g.quote.quoted_text}` : "")
      )
    )
  );
  lines.push("", "### Quotes the model claims", "");
  lines.push(...list(opinion.quotes.map((q) => `${q.guideline_id}: ${q.quoted_text}`)));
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

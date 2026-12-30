/**
 * The JSON form of the backend's InterlockedReport.
 * Field names match src/backend/app/models/report.py and app/interlock/types.py.
 */

export type Outcome = "clear" | "flagged" | "not_checked";
export type LockKind = "interaction" | "allergy" | "quote";
export type Provenance = "model_extracted" | "text_scan" | "proposal" | "model_text";
export type ItemGroup = "proposal" | "current_medication" | "mention";
export type ItemStatus = "released" | "held";
export type StepStatus = "pending" | "running" | "completed" | "failed" | "skipped";

export interface SourceInfo {
  id: string;
  version: string;
  licence: string;
  standing: string;
  attribution?: string | null;
}

export interface Receipt {
  source_id: string;
  source_version: string;
  subject: string[];
  query: string;
  summary: string;
  digest: string;
  looked_up_at: string;
}

export interface Finding {
  other_item_id: string | null;
  subject_name: string;
  other_name: string;
  severity: string | null;
  source_id: string;
}

export interface LockResult {
  lock: LockKind;
  outcome: Outcome;
  reason: string;
  text: string;
  findings: Finding[];
  receipts: Receipt[];
  compared_item_ids: string[];
  unchecked_item_ids: string[];
}

export interface CheckedItem {
  item_id: string;
  group: ItemGroup;
  as_written: string;
  intent: string | null;
  normalised_names: string[];
  keys: string[];
  provenance: Provenance[];
  checks: LockResult[];
  status: ItemStatus;
}

export interface ChecksSection {
  heading: string;
  held: CheckedItem[];
  released: CheckedItem[];
  current_medications: CheckedItem[];
  mentions: CheckedItem[];
  released_footnote: string;
  not_checked_by_this_system: string[];
  allergies_as_written: string[];
  scan_ignores: string[];
  scan_note: string | null;
}

export interface QuoteCheck {
  quote_id: string;
  origin: "synthesis" | "gap";
  cited_id_as_written: string;
  entry_title: string | null;
  quoted_text: string | null;
  check: LockResult;
}

export interface DiagnosisCandidate {
  diagnosis: string;
  icd10_code?: string | null;
  likelihood: string;
  likelihood_raw?: string | null;
  supporting_evidence: string[];
  reasoning: string;
}

export interface RecommendedAction {
  action: string;
  priority: string;
  rationale: string;
}

export interface MedicationProposal {
  drug_name: string;
  intent: string;
  dose_text: string | null;
  rationale: string;
}

export interface QuoteProposal {
  guideline_id: string;
  quoted_text: string;
}

export interface PossibleGap {
  gap_type: string;
  severity: string;
  patient_data: string;
  description: string;
  suggested_resolution: string | null;
  quote: QuoteProposal | null;
}

export interface OpinionSection {
  heading: string;
  origin: "synthesis" | "reasoning";
  may_be_incomplete: boolean;
  incomplete_note: string | null;
  patient_summary: string;
  differential_diagnosis: DiagnosisCandidate[];
  suggested_next_steps: RecommendedAction[];
  guideline_recommendations: string[];
  medication_proposals: MedicationProposal[];
  possible_gaps: PossibleGap[];
  quotes: QuoteProposal[];
}

export interface PipelineLine {
  step_id: string;
  status: StepStatus;
  note: string;
}

export interface InterlockedReport {
  checks: ChecksSection;
  quotes: QuoteCheck[];
  opinion: OpinionSection;
  sources: SourceInfo[];
  pipeline: PipelineLine[];
  scripted_note: string | null;
  generated_at: string;
}

export interface DemoCase {
  case_id: string;
  title: string;
  patient_text: string;
}

export interface DemoCases {
  enabled: boolean;
  cases: DemoCase[];
  outages: string[];
}

/** Where an item came from. */
export const PROVENANCE_LABEL: Record<Provenance, string> = {
  model_extracted: "extracted from the note by the model",
  text_scan: "found in the note by the text scan",
  proposal: "proposed by the model",
  model_text: "mentioned in the model's text",
};

/**
 * The one table that turns an outcome into colours and a short label. `solid` is the
 * badge, `bar` is the edge of the row the badge sits in. The page draws the icon.
 */
export const STATUS_STYLE: Record<
  Outcome,
  { label: string; color: string; bg: string; border: string; solid: string; bar: string }
> = {
  clear: {
    label: "CLEAR",
    color: "text-emerald-800",
    bg: "bg-emerald-50/60",
    border: "border-emerald-200",
    solid: "bg-emerald-700 text-white",
    bar: "border-l-emerald-600",
  },
  flagged: {
    label: "FLAGGED",
    color: "text-red-800",
    bg: "bg-red-50",
    border: "border-red-200",
    solid: "bg-red-700 text-white",
    bar: "border-l-red-600",
  },
  not_checked: {
    label: "NOT CHECKED",
    color: "text-slate-700",
    bg: "bg-slate-100",
    border: "border-slate-300",
    solid: "bg-slate-600 text-white",
    bar: "border-l-slate-500",
  },
};

export function statusStyle(outcome: string) {
  return STATUS_STYLE[outcome as Outcome] ?? STATUS_STYLE.not_checked;
}

/** Display name for an item; a blank name gets a placeholder so the line is not empty. */
export function itemName(item: { as_written: string }): string {
  return item.as_written.trim() ? item.as_written : "(no name given)";
}

/** Every item the checks section prints, in every group. */
export function allItems(checks: ChecksSection): CheckedItem[] {
  return [...checks.held, ...checks.released, ...checks.current_medications, ...checks.mentions];
}

/** What an item id in a check's two lists stands for. The frontend decides nothing: it only names the ids it was sent. */
export type ItemRef =
  | { kind: "directory"; text: string }
  | { kind: "written"; item: CheckedItem }
  | { kind: "id"; id: string };

export function resolveItemRef(checks: ChecksSection, id: string): ItemRef {
  const item = allItems(checks).find((i) => i.item_id === id);
  if (!item) return { kind: "id", id };
  if (item.normalised_names.length > 0) return { kind: "directory", text: item.normalised_names.join(" + ") };
  return { kind: "written", item };
}

/**
 * The findings to show under each check of one item, in check order. A finding
 * that reads the same as one already shown for the item (same two names, same
 * level, same source) is left out.
 */
export function itemFindings(checks: LockResult[]): Finding[][] {
  const seen = new Set<string>();
  return checks.map((check) =>
    check.findings.filter((f) => {
      const key = JSON.stringify([f.subject_name, f.other_name, f.severity, f.source_id]);
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    })
  );
}

/** One finding as a line: the two names, the level and the source. */
export function findingLine(f: Finding): string {
  return `${f.subject_name} + ${f.other_name} (level: ${f.severity ?? "not given"}; source: ${f.source_id})`;
}

/** Rule 8 heading text for the current-medications list. */
export const CURRENT_MEDICATIONS_HEADING = "Medications named in the note";

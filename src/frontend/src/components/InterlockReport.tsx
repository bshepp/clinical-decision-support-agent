"use client";

import {
  CURRENT_MEDICATIONS_HEADING,
  CheckedItem,
  ChecksSection,
  InterlockedReport,
  LockResult,
  PROVENANCE_LABEL,
  QuoteCheck,
  findingLine,
  itemFindings,
  itemName,
  resolveItemRef,
  statusStyle,
} from "@/lib/reportTypes";

const NONE = <p className="text-sm text-slate-500">None.</p>;

/** Classes shared by the blocks of the report. */
const H3 = "text-base font-semibold text-slate-900";
const H4 = "text-sm font-semibold text-slate-900";
const RECEIPTS = "mt-1.5 space-y-0.5 font-mono text-xs leading-5 text-slate-500";

/** A tick for clear, an exclamation mark for flagged, a dash for not checked. */
function StatusIcon({ outcome }: { outcome: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="3.2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      className="h-3 w-3"
    >
      {outcome === "clear" ? (
        <path d="M5 12.5 10 17.5 19 7" />
      ) : outcome === "flagged" ? (
        <path d="M12 4.5v9M12 19h.01" />
      ) : (
        <path d="M6 12h12" />
      )}
    </svg>
  );
}

function Badge({ outcome }: { outcome: string }) {
  const s = statusStyle(outcome);
  return (
    <span
      className={`inline-flex items-center gap-1 whitespace-nowrap rounded px-1.5 py-0.5 text-[11px] font-bold tracking-wide ${s.solid}`}
    >
      <StatusIcon outcome={outcome} />
      {s.label}
    </span>
  );
}

/** The items a check lists, named from the report's own items; a name the model wrote is marked as written. */
function itemRefList(checks: ChecksSection, ids: string[]): string {
  return ids
    .map((id) => {
      const ref = resolveItemRef(checks, id);
      if (ref.kind === "directory") return ref.text;
      if (ref.kind === "written") return `${itemName(ref.item)} (as written)`;
      return ref.id;
    })
    .join(", ");
}

function CheckLine({
  check,
  findings,
  checks,
}: {
  check: LockResult;
  findings: ReturnType<typeof itemFindings>[number];
  checks: ChecksSection;
}) {
  const s = statusStyle(check.outcome);
  return (
    <li className={`rounded-md border border-l-4 px-3 py-2 ${s.bg} ${s.border} ${s.bar}`}>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <Badge outcome={check.outcome} />
        <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
          {check.lock}
        </span>
        <span className="text-sm text-slate-900">{check.text}</span>
      </div>
      {findings.length > 0 && (
        <ul className="ml-4 mt-1.5 list-disc text-xs leading-5 text-slate-700">
          {findings.map((f, i) => (
            <li key={i}>{findingLine(f)}</li>
          ))}
        </ul>
      )}
      {check.lock === "interaction" && check.compared_item_ids.length > 0 && (
        <p className="mt-1.5 text-xs leading-5 text-slate-700">
          Compared against: {itemRefList(checks, check.compared_item_ids)}
        </p>
      )}
      {check.lock === "interaction" && check.unchecked_item_ids.length > 0 && (
        <p className="mt-1.5 text-xs leading-5 text-slate-700">
          Not compared: {itemRefList(checks, check.unchecked_item_ids)}
        </p>
      )}
      {check.receipts.length > 0 && (
        <ul className={RECEIPTS}>
          {check.receipts.map((r, i) => (
            <li key={i}>
              {r.source_id} {r.source_version}: {r.summary}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}

function ItemCard({ item, checks }: { item: CheckedItem; checks: ChecksSection }) {
  const findings = itemFindings(item.checks);
  return (
    <li className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="text-[15px] font-semibold text-slate-900">{itemName(item)}</div>
      <div className="mb-3 text-xs text-slate-500">
        {item.provenance.map((p) => PROVENANCE_LABEL[p] ?? p).join("; ")}
        {item.intent ? ` · ${item.intent}` : ""}
      </div>
      {item.checks.length === 0 ? (
        NONE
      ) : (
        <ul className="space-y-1.5">
          {item.checks.map((c, i) => (
            <CheckLine key={i} check={c} findings={findings[i]} checks={checks} />
          ))}
        </ul>
      )}
    </li>
  );
}

function ItemList({
  title,
  items,
  note,
  checks,
}: {
  title: string;
  items: CheckedItem[];
  note?: string;
  checks: ChecksSection;
}) {
  return (
    <section>
      <h4 className={`${H4} mb-2 flex items-center gap-2`}>
        {title}
        <span className="rounded-full bg-slate-200 px-2 py-0.5 text-xs font-semibold tabular-nums text-slate-700">
          {items.length}
        </span>
      </h4>
      {items.length === 0 ? (
        NONE
      ) : (
        <ul className="space-y-2">
          {items.map((it) => (
            <ItemCard key={it.item_id} item={it} checks={checks} />
          ))}
        </ul>
      )}
      {note && items.length > 0 && <p className="mt-2 text-xs italic text-slate-600">{note}</p>}
    </section>
  );
}

function StringList({ title, values }: { title: string; values: string[] }) {
  return (
    <div className="mb-3 last:mb-0">
      <h5 className="text-xs font-semibold text-slate-700">{title}</h5>
      {values.length === 0 ? (
        NONE
      ) : (
        <ul
          className={`ml-4 list-disc text-sm leading-6 text-slate-700 ${
            values.length > 8 ? "columns-2 gap-x-10 sm:columns-3 lg:columns-4" : ""
          }`}
        >
          {values.map((v, i) => (
            <li key={i}>{v}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function QuoteLine({ q }: { q: QuoteCheck }) {
  const s = statusStyle(q.check.outcome);
  return (
    <li className={`rounded-md border border-l-4 px-3 py-2.5 ${s.bg} ${s.border} ${s.bar}`}>
      <div className="flex flex-wrap items-center gap-2">
        <Badge outcome={q.check.outcome} />
        <span className="text-xs text-slate-600">
          {q.entry_title ?? `${q.cited_id_as_written} (cited as written by the model)`} ({q.origin})
        </span>
      </div>
      {q.quoted_text !== null ? (
        <blockquote className="mt-2 border-l-2 border-slate-400 pl-3 text-sm italic text-slate-900">
          {q.quoted_text}
        </blockquote>
      ) : null}
      <p className="mt-1.5 text-sm text-slate-900">{q.check.text}</p>
      {q.check.receipts.length > 0 && (
        <ul className={RECEIPTS}>
          {q.check.receipts.map((r, i) => (
            <li key={i}>
              {r.source_id} {r.source_version}: {r.summary}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}

export function InterlockReport({ report }: { report: InterlockedReport }) {
  const { checks, opinion } = report;
  return (
    <div className="space-y-6">
      {/* Checks: decided by lookups */}
      <div className="overflow-hidden rounded-xl border border-slate-300 bg-slate-50 shadow-card">
        <h3 className="bg-slate-900 px-5 py-3.5 text-base font-semibold text-white">
          {checks.heading}
        </h3>
        <div className="space-y-6 p-5">
          <ItemList title="Held" items={checks.held} checks={checks} />
          <ItemList title="Released" items={checks.released} note={checks.released_footnote} checks={checks} />
          <ItemList title={CURRENT_MEDICATIONS_HEADING} items={checks.current_medications} checks={checks} />
          <ItemList title="Also mentioned in the model's text" items={checks.mentions} checks={checks} />
          <section>
            <h4 className={`${H4} mb-2`}>Not checked by this system</h4>
            {checks.not_checked_by_this_system.length === 0 ? (
              NONE
            ) : (
              <ul className="ml-4 list-disc text-sm leading-6 text-slate-700">
                {checks.not_checked_by_this_system.map((n) => (
                  <li key={n}>{n}</li>
                ))}
              </ul>
            )}
          </section>
          <section>
            <h4 className={`${H4} mb-2`}>Scan notes</h4>
            {checks.scan_note ? <p className="mb-2 text-sm text-slate-900">{checks.scan_note}</p> : null}
            <StringList title="Allergies as written" values={checks.allergies_as_written} />
            <StringList
              title="Words the medication scan ignores (the substances among them are still read in allergy statements)"
              values={checks.scan_ignores}
            />
          </section>
        </div>
      </div>

      {/* Guideline quotes */}
      <div className="card p-5">
        <h3 className={`${H3} mb-3`}>Guideline quotes</h3>
        {report.quotes.length === 0 ? (
          NONE
        ) : (
          <ul className="space-y-2">
            {report.quotes.map((q) => (
              <QuoteLine key={q.quote_id} q={q} />
            ))}
          </ul>
        )}
      </div>

      {/* Model opinion: visibly apart from the checks */}
      <div className="rounded-xl border-2 border-dashed border-amber-400 bg-amber-50 p-5">
        <h3 className="mb-2 text-base font-semibold text-amber-950">{opinion.heading}</h3>
        {report.scripted_note && (
          <p className="mb-2 text-sm italic text-amber-900">{report.scripted_note}</p>
        )}
        {opinion.incomplete_note && (
          <p className="mb-2 text-sm italic text-amber-900">{opinion.incomplete_note}</p>
        )}

        <h4 className={`${H4} mb-1 mt-5`}>Patient summary</h4>
        {opinion.patient_summary ? (
          <p className="whitespace-pre-wrap text-sm leading-6 text-slate-900">{opinion.patient_summary}</p>
        ) : (
          NONE
        )}

        <h4 className={`${H4} mb-1 mt-5`}>Differential diagnosis</h4>
        {opinion.differential_diagnosis.length === 0 ? (
          NONE
        ) : (
          <ul className="space-y-2">
            {opinion.differential_diagnosis.map((d, i) => (
              <li key={i} className="text-sm leading-6 text-slate-900">
                <strong>{d.diagnosis}</strong> ({d.likelihood})
                {d.reasoning && <p className="text-xs leading-5 text-slate-600">{d.reasoning}</p>}
                {d.supporting_evidence.length > 0 && (
                  <p className="text-xs leading-5 text-slate-600">Evidence: {d.supporting_evidence.join("; ")}</p>
                )}
              </li>
            ))}
          </ul>
        )}

        <h4 className={`${H4} mb-1 mt-5`}>Suggested next steps</h4>
        {opinion.suggested_next_steps.length === 0 ? (
          NONE
        ) : (
          <ul className="ml-4 list-disc text-sm leading-6 text-slate-900">
            {opinion.suggested_next_steps.map((a, i) => (
              <li key={i}>
                [{a.priority}] {a.action}
                {a.rationale ? ` - ${a.rationale}` : ""}
              </li>
            ))}
          </ul>
        )}

        <h4 className={`${H4} mb-1 mt-5`}>Guideline recommendations</h4>
        {opinion.guideline_recommendations.length === 0 ? (
          NONE
        ) : (
          <ul className="ml-4 list-disc text-sm leading-6 text-slate-900">
            {opinion.guideline_recommendations.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        )}

        <h4 className={`${H4} mb-1 mt-5`}>Medication proposals</h4>
        {opinion.medication_proposals.length === 0 ? (
          NONE
        ) : (
          <ul className="ml-4 list-disc text-sm leading-6 text-slate-900">
            {opinion.medication_proposals.map((m, i) => (
              <li key={i}>
                {m.drug_name} ({m.intent}){m.dose_text ? `, ${m.dose_text}` : ""}
                {m.rationale ? ` - ${m.rationale}` : ""}
              </li>
            ))}
          </ul>
        )}

        <h4 className={`${H4} mb-1 mt-5`}>Possible gaps</h4>
        {opinion.possible_gaps.length === 0 ? (
          NONE
        ) : (
          <ul className="space-y-2">
            {opinion.possible_gaps.map((g, i) => (
              <li key={i} className="text-sm leading-6 text-slate-900">
                <strong>
                  {g.gap_type} ({g.severity})
                </strong>
                : {g.description}
                {g.patient_data && <p className="text-xs leading-5 text-slate-600">Patient data: {g.patient_data}</p>}
                {g.suggested_resolution && (
                  <p className="text-xs leading-5 text-slate-600">Suggested resolution: {g.suggested_resolution}</p>
                )}
                {g.quote && (
                  <blockquote className="mt-1 border-l-2 border-amber-400 pl-3 text-xs italic leading-5 text-slate-700">
                    {g.quote.guideline_id}: {g.quote.quoted_text}
                  </blockquote>
                )}
              </li>
            ))}
          </ul>
        )}

        <h4 className={`${H4} mb-1 mt-5`}>Quotes the model claims</h4>
        {opinion.quotes.length === 0 ? (
          NONE
        ) : (
          <ul className="space-y-1">
            {opinion.quotes.map((q, i) => (
              <li key={i}>
                <blockquote className="mt-1 border-l-2 border-amber-400 pl-3 text-xs italic leading-5 text-slate-700">
                  {q.guideline_id}: {q.quoted_text}
                </blockquote>
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Sources */}
      <div className="card p-5">
        <h3 className={`${H3} mb-3`}>Sources</h3>
        {report.sources.length === 0 ? (
          NONE
        ) : (
          <ul className="space-y-3 text-sm leading-6 text-slate-800">
            {report.sources.map((s) => (
              <li key={s.id}>
                <span className="font-mono text-[13px] font-semibold text-slate-900">
                  {s.id} {s.version}
                </span>{" "}
                ({s.licence}): {s.standing}
                {s.attribution && <p className="mt-1 text-xs leading-5 text-slate-500">{s.attribution}</p>}
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Pipeline */}
      <div className="card p-5">
        <h3 className={`${H3} mb-3`}>Pipeline</h3>
        {report.pipeline.length === 0 ? (
          NONE
        ) : (
          <ul className="text-sm leading-6 text-slate-900">
            {report.pipeline.map((p) => (
              <li key={p.step_id}>
                <span className="font-mono text-[13px] font-semibold text-slate-900">{p.step_id}</span>: {p.note}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

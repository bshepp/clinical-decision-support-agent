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

const NONE = <p className="text-sm text-gray-500">None.</p>;

function Badge({ outcome }: { outcome: string }) {
  const s = statusStyle(outcome);
  return (
    <span
      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-semibold border ${s.bg} ${s.color} ${s.border}`}
    >
      <span aria-hidden>{s.icon}</span>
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
    <li className={`p-2 rounded border ${s.bg} ${s.border}`}>
      <div className="flex flex-wrap items-center gap-2">
        <Badge outcome={check.outcome} />
        <span className="text-xs uppercase tracking-wide text-gray-500">{check.lock}</span>
        <span className="text-sm text-gray-800">{check.text}</span>
      </div>
      {findings.length > 0 && (
        <ul className="mt-1 ml-4 list-disc text-xs text-gray-700">
          {findings.map((f, i) => (
            <li key={i}>{findingLine(f)}</li>
          ))}
        </ul>
      )}
      {check.lock === "interaction" && check.compared_item_ids.length > 0 && (
        <p className="mt-1 ml-4 text-xs text-gray-700">
          Compared against: {itemRefList(checks, check.compared_item_ids)}
        </p>
      )}
      {check.lock === "interaction" && check.unchecked_item_ids.length > 0 && (
        <p className="mt-1 ml-4 text-xs text-gray-700">
          Not compared: {itemRefList(checks, check.unchecked_item_ids)}
        </p>
      )}
      {check.receipts.length > 0 && (
        <ul className="mt-1 ml-4 text-xs text-gray-600 font-mono">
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
    <li className="p-3 bg-white rounded-lg border border-gray-200">
      <div className="font-medium text-gray-900">{itemName(item)}</div>
      <div className="text-xs text-gray-500 mb-2">
        {item.provenance.map((p) => PROVENANCE_LABEL[p] ?? p).join("; ")}
        {item.intent ? ` · ${item.intent}` : ""}
      </div>
      {item.checks.length === 0 ? (
        NONE
      ) : (
        <ul className="space-y-1">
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
    <section className="mb-4">
      <h4 className="text-sm font-semibold text-gray-700 mb-2">{title}</h4>
      {items.length === 0 ? (
        NONE
      ) : (
        <ul className="space-y-2">
          {items.map((it) => (
            <ItemCard key={it.item_id} item={it} checks={checks} />
          ))}
        </ul>
      )}
      {note && items.length > 0 && <p className="text-xs text-gray-500 mt-2 italic">{note}</p>}
    </section>
  );
}

function StringList({ title, values }: { title: string; values: string[] }) {
  return (
    <div className="mb-2">
      <h5 className="text-xs font-semibold text-gray-600">{title}</h5>
      {values.length === 0 ? (
        NONE
      ) : (
        <ul className="ml-4 list-disc text-sm text-gray-700">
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
    <li className={`p-3 rounded-lg border ${s.bg} ${s.border}`}>
      <div className="flex flex-wrap items-center gap-2">
        <Badge outcome={q.check.outcome} />
        <span className="text-xs text-gray-500">
          {q.entry_title ?? `${q.cited_id_as_written} (cited as written by the model)`} ({q.origin})
        </span>
      </div>
      {q.quoted_text !== null ? (
        <blockquote className="mt-2 pl-3 border-l-4 border-gray-400 text-sm italic text-gray-800">
          {q.quoted_text}
        </blockquote>
      ) : null}
      <p className="mt-1 text-sm text-gray-800">{q.check.text}</p>
      {q.check.receipts.length > 0 && (
        <ul className="mt-1 ml-4 text-xs text-gray-600 font-mono">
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
      <div className="bg-slate-50 rounded-xl border-2 border-slate-400 p-5">
        <h3 className="text-base font-bold text-slate-800 mb-4">{checks.heading}</h3>
        <ItemList title="Held" items={checks.held} checks={checks} />
        <ItemList title="Released" items={checks.released} note={checks.released_footnote} checks={checks} />
        <ItemList title={CURRENT_MEDICATIONS_HEADING} items={checks.current_medications} checks={checks} />
        <ItemList title="Also mentioned in the model's text" items={checks.mentions} checks={checks} />
        <section className="mb-4">
          <h4 className="text-sm font-semibold text-gray-700 mb-2">Not checked by this system</h4>
          {checks.not_checked_by_this_system.length === 0 ? (
            NONE
          ) : (
            <ul className="ml-4 list-disc text-sm text-gray-700">
              {checks.not_checked_by_this_system.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          )}
        </section>
        <section>
          <h4 className="text-sm font-semibold text-gray-700 mb-2">Scan notes</h4>
          {checks.scan_note ? <p className="text-sm text-gray-800 mb-2">{checks.scan_note}</p> : null}
          <StringList title="Allergies as written" values={checks.allergies_as_written} />
          <StringList
            title="Words the medication scan ignores (the substances among them are still read in allergy statements)"
            values={checks.scan_ignores}
          />
        </section>
      </div>

      {/* Guideline quotes */}
      <div className="bg-white rounded-xl border border-gray-200 p-5">
        <h3 className="text-sm font-semibold text-gray-700 mb-3">Guideline quotes</h3>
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
      <div className="bg-amber-50 rounded-xl border-2 border-dashed border-amber-400 p-5">
        <h3 className="text-base font-bold text-amber-900 mb-2">{opinion.heading}</h3>
        {report.scripted_note && (
          <p className="text-sm text-amber-800 italic mb-2">{report.scripted_note}</p>
        )}
        {opinion.incomplete_note && (
          <p className="text-sm text-amber-800 italic mb-2">{opinion.incomplete_note}</p>
        )}

        <h4 className="text-sm font-semibold text-gray-700 mt-3 mb-1">Patient summary</h4>
        {opinion.patient_summary ? (
          <p className="text-sm text-gray-800 whitespace-pre-wrap">{opinion.patient_summary}</p>
        ) : (
          NONE
        )}

        <h4 className="text-sm font-semibold text-gray-700 mt-3 mb-1">Differential diagnosis</h4>
        {opinion.differential_diagnosis.length === 0 ? (
          NONE
        ) : (
          <ul className="space-y-2">
            {opinion.differential_diagnosis.map((d, i) => (
              <li key={i} className="text-sm text-gray-800">
                <strong>{d.diagnosis}</strong> ({d.likelihood})
                {d.reasoning && <p className="text-xs text-gray-600">{d.reasoning}</p>}
                {d.supporting_evidence.length > 0 && (
                  <p className="text-xs text-gray-600">Evidence: {d.supporting_evidence.join("; ")}</p>
                )}
              </li>
            ))}
          </ul>
        )}

        <h4 className="text-sm font-semibold text-gray-700 mt-3 mb-1">Suggested next steps</h4>
        {opinion.suggested_next_steps.length === 0 ? (
          NONE
        ) : (
          <ul className="ml-4 list-disc text-sm text-gray-800">
            {opinion.suggested_next_steps.map((a, i) => (
              <li key={i}>
                [{a.priority}] {a.action}
                {a.rationale ? ` - ${a.rationale}` : ""}
              </li>
            ))}
          </ul>
        )}

        <h4 className="text-sm font-semibold text-gray-700 mt-3 mb-1">Guideline recommendations</h4>
        {opinion.guideline_recommendations.length === 0 ? (
          NONE
        ) : (
          <ul className="ml-4 list-disc text-sm text-gray-800">
            {opinion.guideline_recommendations.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        )}

        <h4 className="text-sm font-semibold text-gray-700 mt-3 mb-1">Medication proposals</h4>
        {opinion.medication_proposals.length === 0 ? (
          NONE
        ) : (
          <ul className="ml-4 list-disc text-sm text-gray-800">
            {opinion.medication_proposals.map((m, i) => (
              <li key={i}>
                {m.drug_name} ({m.intent}){m.dose_text ? `, ${m.dose_text}` : ""}
                {m.rationale ? ` - ${m.rationale}` : ""}
              </li>
            ))}
          </ul>
        )}

        <h4 className="text-sm font-semibold text-gray-700 mt-3 mb-1">Possible gaps</h4>
        {opinion.possible_gaps.length === 0 ? (
          NONE
        ) : (
          <ul className="space-y-2">
            {opinion.possible_gaps.map((g, i) => (
              <li key={i} className="text-sm text-gray-800">
                <strong>
                  {g.gap_type} ({g.severity})
                </strong>
                : {g.description}
                {g.patient_data && <p className="text-xs text-gray-600">Patient data: {g.patient_data}</p>}
                {g.suggested_resolution && (
                  <p className="text-xs text-gray-600">Suggested resolution: {g.suggested_resolution}</p>
                )}
                {g.quote && (
                  <blockquote className="pl-3 border-l-4 border-amber-300 text-xs italic">
                    {g.quote.guideline_id}: {g.quote.quoted_text}
                  </blockquote>
                )}
              </li>
            ))}
          </ul>
        )}

        <h4 className="text-sm font-semibold text-gray-700 mt-3 mb-1">Quotes the model claims</h4>
        {opinion.quotes.length === 0 ? (
          NONE
        ) : (
          <ul className="space-y-1">
            {opinion.quotes.map((q, i) => (
              <li key={i}>
                <blockquote className="pl-3 border-l-4 border-amber-300 text-xs italic">
                  {q.guideline_id}: {q.quoted_text}
                </blockquote>
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Sources */}
      <div className="bg-white rounded-xl border border-gray-200 p-5">
        <h3 className="text-sm font-semibold text-gray-700 mb-3">Sources</h3>
        {report.sources.length === 0 ? (
          NONE
        ) : (
          <ul className="space-y-2 text-sm text-gray-800">
            {report.sources.map((s) => (
              <li key={s.id}>
                <span className="font-mono">
                  {s.id} {s.version}
                </span>{" "}
                ({s.licence}): {s.standing}
                {s.attribution && <p className="text-xs text-gray-500">{s.attribution}</p>}
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Pipeline */}
      <div className="bg-white rounded-xl border border-gray-200 p-5">
        <h3 className="text-sm font-semibold text-gray-700 mb-3">Pipeline</h3>
        {report.pipeline.length === 0 ? (
          NONE
        ) : (
          <ul className="text-sm text-gray-800">
            {report.pipeline.map((p) => (
              <li key={p.step_id}>
                <span className="font-mono">{p.step_id}</span>: {p.note}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

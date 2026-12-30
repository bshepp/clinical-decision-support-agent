"use client";

import { useState, useCallback } from "react";
import { PatientInput, type Submission } from "@/components/PatientInput";
import { AgentPipeline } from "@/components/AgentPipeline";
import { InterlockReport } from "@/components/InterlockReport";
import { FeedbackWidget } from "@/components/FeedbackWidget";
import { WarningBanner } from "@/components/WarningBanner";
import { useAgentWebSocket } from "@/hooks/useAgentWebSocket";
import { reportToMarkdown } from "@/lib/reportToMarkdown";

const LINK =
  "font-medium text-slate-900 underline decoration-slate-300 underline-offset-4 hover:decoration-slate-900";

function Spinner({ tone }: { tone: "blue" | "amber" }) {
  const ring = tone === "amber" ? "border-amber-200" : "border-blue-200";
  const arc = tone === "amber" ? "border-amber-500" : "border-blue-600";
  return (
    <div className="relative mx-auto h-10 w-10" aria-hidden>
      <div className={`absolute inset-0 rounded-full border-4 ${ring}`} />
      <div className={`absolute inset-0 animate-spin rounded-full border-4 ${arc} border-t-transparent`} />
    </div>
  );
}

export default function Home() {
  const { steps, report, isRunning, isWarmingUp, warmUpMessage, error, submitCase, reset } = useAgentWebSocket();
  const [hasSubmitted, setHasSubmitted] = useState(false);

  const [lastSubmission, setLastSubmission] = useState<Submission | null>(null);

  const handleSubmit = useCallback(
    (submission: Submission) => {
      setHasSubmitted(true);
      setLastSubmission(submission);
      submitCase({
        ...submission,
        include_drug_check: true,
        include_guidelines: true,
      });
    },
    [submitCase]
  );

  const handleNewCase = useCallback(() => {
    reset();
    setHasSubmitted(false);
    setLastSubmission(null);
  }, [reset]);

  const handleRetry = useCallback(() => {
    if (lastSubmission) {
      handleSubmit(lastSubmission);
    }
  }, [lastSubmission, handleSubmit]);

  const handleDownload = useCallback(() => {
    if (!report) return;
    const md = reportToMarkdown(report);
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `cds-report-${new Date().toISOString().slice(0, 19).replace(/:/g, "-")}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, [report]);

  return (
    <main className="flex min-h-screen flex-col">
      <WarningBanner />

      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <span
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-white"
              aria-hidden
            >
              {/* Two links of a chain: the model proposes, a lookup releases. */}
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-6 w-6"
              >
                <rect x="1.5" y="7" width="12.5" height="10" rx="5" />
                <rect x="10" y="7" width="12.5" height="10" rx="5" />
              </svg>
            </span>
            <div>
              <h1 className="text-lg font-semibold leading-tight tracking-tight text-slate-900">
                CDS Agent
              </h1>
              <p className="text-sm leading-tight text-slate-500">
                Clinical Decision Support powered by MedGemma
              </p>
            </div>
          </div>
          <span className="hidden rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600 sm:inline-flex">
            HAI-DEF · Agentic Workflow
          </span>
        </div>
      </header>

      {/* Main content */}
      <div className="mx-auto w-full max-w-7xl flex-1 px-6 py-10">
        {!hasSubmitted ? (
          /* Input view */
          <div className="mx-auto max-w-3xl">
            <div className="mb-6">
              <h2 className="text-3xl font-semibold tracking-tight text-slate-900">
                Submit a Patient Case
              </h2>
              <p className="mt-3 text-base leading-7 text-slate-600">
                Enter a patient case description. The agent pipeline will
                parse, reason, check interactions, retrieve guidelines, and
                synthesize a clinical decision support report.
              </p>
            </div>

            {/* Backend availability notice */}
            <div className="mb-6 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm text-slate-700">
              <p className="flex items-center gap-2.5">
                <span className="h-2 w-2 shrink-0 rounded-full bg-amber-500" aria-hidden />
                <span>
                  The MedGemma backend is currently paused.{" "}
                  <strong className="font-semibold text-slate-900">
                    Contact me to spin it up for a live demo.
                  </strong>
                </span>
              </p>
              <div className="flex items-center gap-4">
                <a
                  href="https://github.com/bshepp/clinical-decision-support-agent"
                  target="_blank"
                  rel="noopener noreferrer"
                  className={LINK}
                >
                  GitHub Repo
                </a>
                <a
                  href="https://huggingface.co/bshepp"
                  target="_blank"
                  rel="noopener noreferrer"
                  className={LINK}
                >
                  Hugging Face Profile
                </a>
              </div>
            </div>

            <PatientInput onSubmit={handleSubmit} isLoading={isRunning} />
          </div>
        ) : (
          /* Pipeline + Results view */
          <div className="grid grid-cols-1 gap-8 lg:grid-cols-3">
            {/* Agent Pipeline (left): on a wide screen it stays in view under the warning
                bar while the report scrolls. If the window is too short for all of it, the
                step list scrolls and the buttons under it stay in reach. */}
            <div className="lg:col-span-1">
              <div className="lg:sticky lg:top-32 lg:flex lg:max-h-[calc(100vh-9rem)] lg:flex-col xl:top-28 xl:max-h-[calc(100vh-8rem)]">
              <div className="lg:min-h-0 lg:overflow-y-auto lg:rounded-xl lg:[scrollbar-width:thin]">
                <AgentPipeline steps={steps} isRunning={isRunning} />
              </div>

              {/* Error display with retry/reset */}
              {error && (
                <div className="mt-4 shrink-0 rounded-xl border border-red-200 bg-red-50 p-4">
                  <p className="mb-3 text-sm text-red-800">{error}</p>
                  <div className="flex gap-2">
                    <button onClick={handleRetry} className="btn-danger">
                      Try Again
                    </button>
                    <button onClick={handleNewCase} className="btn-secondary">
                      New Case
                    </button>
                  </div>
                </div>
              )}

              {/* New Case button when pipeline finished (not running, no error) */}
              {!isRunning && !error && steps.length > 0 && (
                <div className="mt-4 flex shrink-0 gap-2">
                  <button onClick={handleNewCase} className="btn-primary flex-1">
                    New Case
                  </button>
                  {report && (
                    <button
                      onClick={handleDownload}
                      className="btn-secondary"
                      title="Download report as Markdown"
                    >
                      Download .md
                    </button>
                  )}
                </div>
              )}
              </div>
            </div>

            {/* CDS Report (right) */}
            <div className="lg:col-span-2">
              {report ? (
                <InterlockReport report={report} />
              ) : isWarmingUp ? (
                <div className="card flex min-h-64 items-center justify-center p-8">
                  <div className="max-w-lg text-center">
                    <div className="mb-5">
                      <Spinner tone="amber" />
                    </div>
                    <p className="text-lg font-semibold text-slate-900">
                      MedGemma 27B is Loading
                    </p>
                    <p className="mt-1 text-sm font-medium text-amber-700">
                      {warmUpMessage || "Waiting for MedGemma endpoint..."}
                    </p>
                    <p className="mt-4 text-sm leading-relaxed text-slate-600">
                      This is a 27-billion parameter medical AI model running on
                      dedicated GPUs. It scales to zero when inactive to save costs,
                      so it needs <strong>3-5 minutes</strong> to load on first visit.
                    </p>
                    <p className="mt-2 text-sm leading-relaxed text-slate-600">
                      Please wait — the analysis will start automatically once the model is ready.
                    </p>
                    <p className="mt-4 text-xs leading-relaxed text-slate-500">
                      While you wait: this pipeline will parse the patient case, generate
                      a differential diagnosis, look up drug interactions and allergies in the installed sources, retrieve clinical guidelines, and detect care gaps.
                    </p>
                  </div>
                </div>
              ) : isRunning ? (
                <div className="card flex min-h-64 items-center justify-center p-8">
                  <div className="text-center">
                    <div className="mb-4">
                      <Spinner tone="blue" />
                    </div>
                    <p className="font-semibold text-slate-900">Agent pipeline running...</p>
                    <p className="mt-1 text-sm text-slate-600">
                      Watch the steps on the left — the report will appear here when done.
                    </p>
                    <p className="mt-3 text-xs text-slate-500">
                      Full analysis typically takes 2–4 minutes across 7 steps.
                    </p>
                  </div>
                </div>
              ) : error && steps.length === 0 ? (
                /* Full-screen error when nothing has even started (e.g. WS connection failed) */
                <div className="card flex min-h-64 items-center justify-center p-8">
                  <div className="max-w-sm text-center">
                    <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-full bg-red-100">
                      <span className="text-xl font-bold text-red-600">!</span>
                    </div>
                    <p className="mb-1 font-semibold text-slate-900">Connection Failed</p>
                    <p className="mb-4 text-sm text-slate-600">{error}</p>
                    <div className="flex justify-center gap-2">
                      <button onClick={handleRetry} className="btn-primary">
                        Try Again
                      </button>
                      <button onClick={handleNewCase} className="btn-secondary">
                        New Case
                      </button>
                    </div>
                  </div>
                </div>
              ) : null}
            </div>
          </div>
        )}
      </div>

      {/* Feedback widget */}
      <FeedbackWidget />

      {/* Footer: the short disclaimer and the privacy note */}
      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-7xl px-6 py-6 text-xs leading-5 text-slate-500">
          <p>
            <span className="font-semibold text-slate-700">Not for clinical use.</span>{" "}
            AI-generated clinical decision support — for demonstration purposes
            only. Does not replace professional medical judgment.
          </p>
          <p className="mt-1">
            Privacy: No patient data is stored. Case data is processed in-memory only and
            discarded after your session. Text is sent to a hosted LLM endpoint for processing.
          </p>
        </div>
      </footer>
    </main>
  );
}

"use client";

import { useEffect, useRef, useState } from "react";

interface Step {
  step_id: string;
  step_name: string;
  status: "pending" | "running" | "completed" | "failed" | "skipped";
  tool_name?: string;
  output_summary?: string;
  duration_ms?: number;
  error?: string;
}

interface AgentPipelineProps {
  steps: Step[];
  isRunning: boolean;
}

const GLYPH = {
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 3,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  viewBox: "0 0 24 24",
  className: "h-3 w-3",
};

/** The marker at the left of a step: a ring, a spinner, a tick, a cross or a dash. */
function StepMarker({ status }: { status: Step["status"] }) {
  if (status === "running") {
    return (
      <span className="relative block h-5 w-5">
        <span className="absolute inset-0 rounded-full border-2 border-blue-200" />
        <span className="absolute inset-0 animate-spin rounded-full border-2 border-blue-600 border-t-transparent" />
      </span>
    );
  }
  if (status === "completed") {
    return (
      <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-600 text-white">
        <svg {...GLYPH}>
          <path d="M5 12.5 10 17.5 19 7" />
        </svg>
      </span>
    );
  }
  if (status === "failed") {
    return (
      <span className="flex h-5 w-5 items-center justify-center rounded-full bg-red-600 text-white">
        <svg {...GLYPH}>
          <path d="M7 7l10 10M17 7 7 17" />
        </svg>
      </span>
    );
  }
  if (status === "skipped") {
    return (
      <span className="flex h-5 w-5 items-center justify-center rounded-full border-2 border-slate-300 bg-white text-slate-400">
        <svg {...GLYPH}>
          <path d="M7 12h10" />
        </svg>
      </span>
    );
  }
  return <span className="block h-5 w-5 rounded-full border-2 border-slate-300 bg-white" />;
}

const ROW_TONE: Record<Step["status"], string> = {
  pending: "",
  running: "bg-blue-50 ring-1 ring-inset ring-blue-200",
  completed: "",
  failed: "bg-red-50 ring-1 ring-inset ring-red-200",
  skipped: "",
};

const STEP_MESSAGES: Record<string, string[]> = {
  parse: [
    "Extracting demographics, medications, labs...",
    "Identifying chief complaint and history...",
    "Structuring patient data...",
  ],
  reason: [
    "Analyzing symptoms and history...",
    "Generating differential diagnosis...",
    "Evaluating clinical evidence...",
  ],
  drugs: [
    "Looking up drug names...",
    "Checking the interaction source...",
    "Checking recorded allergies...",
  ],
  guidelines: [
    "Searching clinical guideline database...",
    "Retrieving relevant excerpts...",
    "Matching guidelines to diagnosis...",
  ],
  conflicts: [
    "Cross-referencing care plan with guidelines...",
    "Detecting care gaps...",
    "Checking for contraindications...",
  ],
  final_checks: [
    "Re-running every lookup on the final text...",
    "Assembling the report from the lookups...",
  ],
  synthesize: [
    "Compiling analysis results...",
    "Generating clinical report...",
    "Finalizing recommendations...",
  ],
};

function formatElapsed(seconds: number): string {
  if (seconds < 60) return `${seconds}s`;
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${m}m ${s}s`;
}

export function AgentPipeline({ steps, isRunning }: AgentPipelineProps) {
  const [tick, setTick] = useState(0);
  const startTimes = useRef<Record<string, number>>({});

  // Track when steps start running
  useEffect(() => {
    const now = Date.now();
    steps.forEach((step) => {
      if (step.status === "running" && !startTimes.current[step.step_id]) {
        startTimes.current[step.step_id] = now;
      }
      if (step.status !== "running" && startTimes.current[step.step_id]) {
        delete startTimes.current[step.step_id];
      }
    });
  }, [steps]);

  // Tick every second when any step is running
  useEffect(() => {
    const hasRunning = steps.some((s) => s.status === "running");
    if (!hasRunning) return;

    const interval = setInterval(() => setTick((t) => t + 1), 1000);
    return () => clearInterval(interval);
  }, [steps.map((s) => s.status).join(",")]);

  const getElapsed = (stepId: string): number => {
    const start = startTimes.current[stepId];
    if (!start) return 0;
    return Math.floor((Date.now() - start) / 1000);
  };

  const getActivityMessage = (stepId: string, elapsed: number): string => {
    const messages = STEP_MESSAGES[stepId];
    if (!messages) return "Processing...";
    // Cycle through messages every 8 seconds
    const idx = Math.floor(elapsed / 8) % messages.length;
    return messages[idx];
  };

  return (
    <div className="card p-5">
      <h3 className="eyebrow mb-4">Agent Pipeline</h3>

      <ol>
        {steps.map((step, index) => {
          const elapsed = step.status === "running" ? getElapsed(step.step_id) : 0;
          const isLast = index === steps.length - 1;
          return (
            <li key={step.step_id} className="relative flex gap-3 pb-1 last:pb-0">
              {/* Connector line */}
              {!isLast && (
                <span className="absolute bottom-0 left-[9px] top-7 w-px bg-slate-200" aria-hidden />
              )}

              {/* Status marker */}
              <span className="relative mt-1.5 shrink-0">
                <StepMarker status={step.status} />
              </span>

              {/* Step info */}
              <div
                className={`min-w-0 flex-1 rounded-lg px-3 py-1.5 transition-colors duration-300 ${ROW_TONE[step.status]}`}
              >
                <div className="flex items-baseline justify-between gap-3">
                  <span
                    className={`text-sm font-medium ${
                      step.status === "pending" || step.status === "skipped"
                        ? "text-slate-500"
                        : "text-slate-900"
                    }`}
                  >
                    {step.step_name}
                  </span>
                  {step.status === "running" && elapsed > 0 && (
                    <span className="font-mono text-xs tabular-nums text-blue-700">
                      {formatElapsed(elapsed)}
                    </span>
                  )}
                  {step.duration_ms != null && step.status !== "running" && (
                    <span className="font-mono text-xs tabular-nums text-slate-500">
                      {(step.duration_ms / 1000).toFixed(1)}s
                    </span>
                  )}
                </div>

                {step.status === "running" && (
                  <p className="mt-1 animate-pulse text-xs text-blue-700">
                    {getActivityMessage(step.step_id, elapsed)}
                  </p>
                )}

                {step.tool_name && step.status !== "running" && (
                  <span className="font-mono text-xs text-slate-400">{step.tool_name}</span>
                )}

                {step.output_summary && (
                  <p className="mt-1 text-xs leading-5 text-slate-600">{step.output_summary}</p>
                )}

                {step.error && <p className="mt-1 text-xs leading-5 text-red-700">{step.error}</p>}
              </div>
            </li>
          );
        })}
      </ol>

      {steps.length === 0 && (
        <p className="py-8 text-center text-sm text-slate-500">
          Pipeline will appear here once a case is submitted
        </p>
      )}
    </div>
  );
}

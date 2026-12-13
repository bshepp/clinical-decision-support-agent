"use client";

import { useCallback, useRef, useState } from "react";
import type { InterlockedReport } from "@/lib/reportTypes";

interface Step {
  step_id: string;
  step_name: string;
  status: "pending" | "running" | "completed" | "failed" | "skipped";
  tool_name?: string;
  output_summary?: string;
  duration_ms?: number;
  error?: string;
}

interface CaseSubmission {
  patient_text: string;
  include_drug_check: boolean;
  include_guidelines: boolean;
  demo_case?: string;
  simulate_outage?: string;
}

interface UseAgentWebSocketReturn {
  steps: Step[];
  report: InterlockedReport | null;
  isRunning: boolean;
  isWarmingUp: boolean;
  warmUpMessage: string | null;
  error: string | null;
  submitCase: (submission: CaseSubmission) => void;
  reset: () => void;
}

function getWsUrl(): string {
  // If explicitly set via env, use it
  const envUrl = process.env.NEXT_PUBLIC_WS_URL;
  if (envUrl) return envUrl;

  // In browser: derive from current location (works for any deployment)
  if (typeof window !== "undefined") {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/ws/agent`;
  }

  // SSR fallback
  return "ws://localhost:8002/ws/agent";
}

/** The backend's HTTP address, derived from the same URL the WebSocket uses. */
export function getHttpBase(): string {
  return getWsUrl().replace(/^ws/, "http").replace(/\/ws\/agent\/?$/, "");
}

export function useAgentWebSocket(): UseAgentWebSocketReturn {
  const [steps, setSteps] = useState<Step[]>([]);
  const [report, setReport] = useState<InterlockedReport | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isWarmingUp, setIsWarmingUp] = useState(false);
  const [warmUpMessage, setWarmUpMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const submitCase = useCallback((submission: CaseSubmission) => {
    // Reset state
    setSteps([]);
    setReport(null);
    setError(null);
    setIsRunning(true);
    setIsWarmingUp(false);
    setWarmUpMessage(null);

    // Close existing connection
    if (wsRef.current) {
      wsRef.current.close();
    }

    const ws = new WebSocket(getWsUrl());
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(JSON.stringify(submission));
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);

      switch (data.type) {
        case "ack":
          // Pipeline acknowledged. In demo mode no model_ready follows, and
          // none is waited for: progress and the report show as they arrive.
          break;

        case "warming_up":
          setIsWarmingUp(true);
          setWarmUpMessage(data.message);
          break;

        case "model_ready":
          setIsWarmingUp(false);
          setWarmUpMessage(null);
          break;

        case "step_update":
          setSteps((prev) => {
            const existing = prev.findIndex(
              (s) => s.step_id === data.step.step_id
            );
            if (existing >= 0) {
              const updated = [...prev];
              updated[existing] = data.step;
              return updated;
            }
            return [...prev, data.step];
          });
          break;

        case "report":
          setReport(data.report);
          break;

        case "complete":
          setIsRunning(false);
          break;

        case "error":
          setError(data.message);
          setIsRunning(false);
          break;
      }
    };

    ws.onerror = () => {
      setError("WebSocket connection failed. Is the backend running?");
      setIsRunning(false);
    };

    ws.onclose = () => {
      setIsRunning(false);
    };
  }, []);

  const reset = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setSteps([]);
    setReport(null);
    setError(null);
    setIsRunning(false);
    setIsWarmingUp(false);
    setWarmUpMessage(null);
  }, []);

  return { steps, report, isRunning, isWarmingUp, warmUpMessage, error, submitCase, reset };
}

"""
Upgrade benchmark — paired A/B comparison of two MedGemma endpoints (baseline vs
candidate) on a SHARED sample of MedQA cases, scored with the SAME type-aware
path the production validation harness uses (MCQ selection + differential
matching) rather than a hardcoded "diagnostic" scorer.

Because both endpoints score the identical cases, the comparison is PAIRED. We
report McNemar's test on the discordant pairs plus a 95% CI on the paired
accuracy delta, and the gate keys off that CI bound — far more powerful than
comparing two independent means at small n.

Typical use — evidence a model decision, e.g. the current 27B-text model vs the
newer 4B MedGemma 1.5 (text). NOTE the 1.5 4B model is smaller + multimodal and
is expected to score BELOW 27B-text on text MedQA; this harness quantifies by how
much, with rigor, so "stay on 27B-text" is an evidenced decision:

    python upgrade_benchmark.py \
        --baseline-url  $BASE_URL  --baseline-key  $KEY --baseline-model tgi \
        --candidate-url $CAND_URL  --candidate-key $KEY \
        --candidate-model google/medgemma-1.5-4b-it \
        --max-cases 150 --seed 42 \
        --min-candidate-top1 0.70 --out upgrade_benchmark_results.json

This script makes LIVE calls to both endpoints — it is intended to be run by an
operator against running endpoints, not in CI/offline. The pure statistical
functions (wilson_interval / mcnemar_test / paired_accuracy_delta_ci /
evaluate_gate) are unit-tested offline.

Exit codes:
    0 — candidate passes all gates
    1 — candidate fails one or more gates
    2 — execution error (no cases scored on a side)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import statistics
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.config import settings
from validation.base import ValidationSummary
from validation.harness_medqa import fetch_medqa, validate_medqa

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger("upgrade_benchmark")
logger.setLevel(logging.INFO)

# Primary correctness metric for the paired comparison (production MedQA headline).
PRIMARY_METRIC = "mcq_accuracy"
FALLBACK_METRIC = "top1_accuracy"


# ──────────────────────────────────────────────
# Pure statistics (unit-tested offline)
# ──────────────────────────────────────────────

def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_test(baseline_correct: List[bool], candidate_correct: List[bool]) -> Dict[str, float]:
    """McNemar's test on paired correctness.

    b = baseline correct & candidate wrong; c = baseline wrong & candidate correct.
    Uses the exact binomial (sign) test on the discordant pairs.
    """
    b = sum(1 for bc, cc in zip(baseline_correct, candidate_correct) if bc and not cc)
    c = sum(1 for bc, cc in zip(baseline_correct, candidate_correct) if cc and not bc)
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "pvalue": 1.0}
    try:
        from scipy.stats import binomtest
        pvalue = binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
    except Exception:  # pragma: no cover - scipy always present here, defensive only
        zscore = (abs(b - c) - 1) / math.sqrt(n)
        pvalue = math.erfc(max(0.0, zscore) / math.sqrt(2))
    return {"b": b, "c": c, "pvalue": float(pvalue)}


def paired_accuracy_delta_ci(
    baseline_correct: List[bool], candidate_correct: List[bool], z: float = 1.96
) -> Tuple[float, Tuple[float, float]]:
    """Mean paired accuracy delta (candidate - baseline) and its CI.

    Each case contributes a difference in {-1, 0, +1}; the CI uses the standard
    error of those per-case differences (a paired-proportion interval).
    """
    n = len(baseline_correct)
    if n == 0:
        return 0.0, (0.0, 0.0)
    diffs = [
        (1 if cc else 0) - (1 if bc else 0)
        for bc, cc in zip(baseline_correct, candidate_correct)
    ]
    mean = sum(diffs) / n
    se = math.sqrt(statistics.variance(diffs) / n) if n > 1 else 0.0
    return mean, (mean - z * se, mean + z * se)


def evaluate_gate(
    baseline_acc: float,
    candidate_acc: float,
    delta_ci: Tuple[float, float],
    p95_baseline_ms: float,
    p95_candidate_ms: float,
    min_candidate_acc: float,
    max_accuracy_regression: float,
    max_latency_regression_pct: float,
) -> Tuple[bool, List[str]]:
    """Decide whether the candidate may be promoted. Gates on an absolute accuracy
    floor, the CI lower bound of the paired delta, and p95 latency regression."""
    failures: List[str] = []

    if candidate_acc < min_candidate_acc:
        failures.append(
            f"candidate accuracy {candidate_acc:.3f} < absolute floor {min_candidate_acc:.3f}"
        )

    ci_low = delta_ci[0]
    if ci_low < -max_accuracy_regression:
        failures.append(
            f"95% CI lower bound of accuracy delta {ci_low:+.3f} is below the "
            f"allowed -{max_accuracy_regression:.3f} (candidate may be significantly worse)"
        )

    if p95_baseline_ms > 0:
        pct = (p95_candidate_ms - p95_baseline_ms) / p95_baseline_ms
        if pct > max_latency_regression_pct:
            failures.append(
                f"p95 latency regression {pct:+.1%} exceeds +{max_latency_regression_pct:.1%}"
            )

    return (len(failures) == 0, failures)


def _p95(values: List[float]) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    idx = max(0, int(round(0.95 * len(s))) - 1)
    return s[idx]


# ──────────────────────────────────────────────
# Live side runner (reuses production scoring)
# ──────────────────────────────────────────────

@dataclass
class SideResult:
    label: str
    base_url: str
    model_id: str
    correct_by_case: Dict[str, bool] = field(default_factory=dict)
    latency_by_case: Dict[str, float] = field(default_factory=dict)
    success_rate: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)


async def _run_side(
    label: str,
    base_url: str,
    api_key: str,
    model_id: str,
    cases,
    delay: float,
    include_drug_check: bool,
    include_guidelines: bool,
) -> SideResult:
    """Point settings at this endpoint and score all cases via validate_medqa."""
    print(f"\n{'=' * 60}")
    print(f"Running {label}: {model_id} @ {base_url}")
    print(f"{'=' * 60}")

    settings.medgemma_base_url = base_url
    settings.medgemma_api_key = api_key
    settings.medgemma_model_id = model_id

    summary: ValidationSummary = await validate_medqa(
        cases,
        include_drug_check=include_drug_check,
        include_guidelines=include_guidelines,
        delay_between_cases=delay,
        resume=False,
    )

    side = SideResult(label=label, base_url=base_url, model_id=model_id, metrics=summary.metrics)
    side.success_rate = (
        summary.successful_cases / summary.total_cases if summary.total_cases else 0.0
    )
    for r in summary.per_case:
        metric = PRIMARY_METRIC if PRIMARY_METRIC in r.scores else FALLBACK_METRIC
        side.correct_by_case[r.case_id] = bool(r.success and r.scores.get(metric, 0.0) >= 0.5)
        if r.success:
            side.latency_by_case[r.case_id] = float(r.pipeline_time_ms)
    return side


def _print_comparison(
    baseline: SideResult,
    candidate: SideResult,
    common: List[str],
    baseline_acc: float,
    candidate_acc: float,
    mcnemar: Dict[str, float],
    delta: float,
    delta_ci: Tuple[float, float],
) -> None:
    b_lo, b_hi = wilson_interval(sum(baseline.correct_by_case[c] for c in common), len(common))
    c_lo, c_hi = wilson_interval(sum(candidate.correct_by_case[c] for c in common), len(common))
    print("\n" + "=" * 60)
    print(f"Paired comparison on {len(common)} shared cases ({PRIMARY_METRIC})")
    print("=" * 60)
    print(f"  baseline  accuracy : {baseline_acc:.3f}  (95% CI {b_lo:.3f}–{b_hi:.3f})")
    print(f"  candidate accuracy : {candidate_acc:.3f}  (95% CI {c_lo:.3f}–{c_hi:.3f})")
    print(f"  paired delta       : {delta:+.3f}  (95% CI {delta_ci[0]:+.3f}–{delta_ci[1]:+.3f})")
    print(f"  McNemar b/c        : {mcnemar['b']} / {mcnemar['c']}  (p={mcnemar['pvalue']:.4g})")
    print(f"  baseline p95 ms    : {_p95(list(baseline.latency_by_case.values())):.0f}")
    print(f"  candidate p95 ms   : {_p95(list(candidate.latency_by_case.values())):.0f}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

async def main() -> int:
    parser = argparse.ArgumentParser(description="Paired A/B benchmark of two MedGemma endpoints")
    parser.add_argument("--baseline-url", required=True)
    parser.add_argument("--baseline-key", default="")
    parser.add_argument("--baseline-model", default="tgi")
    parser.add_argument("--candidate-url", required=True)
    parser.add_argument("--candidate-key", default="")
    parser.add_argument("--candidate-model", default="tgi")
    parser.add_argument("--max-cases", type=int, default=100,
                        help="Shared MedQA cases per side (default 100; use >=100 for a real decision)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--no-drugs", action="store_true")
    parser.add_argument("--no-guidelines", action="store_true")
    parser.add_argument("--min-candidate-top1", type=float, default=0.70,
                        help="Absolute accuracy floor the candidate must clear (default 0.70)")
    parser.add_argument("--max-accuracy-regression", type=float, default=0.05,
                        help="Max tolerated drop at the CI lower bound (default 0.05 = 5pp)")
    parser.add_argument("--max-latency-regression", type=float, default=0.20,
                        help="Max tolerated p95 latency increase (default 0.20 = 20%%)")
    parser.add_argument("--out", default="upgrade_benchmark_results.json")
    args = parser.parse_args()

    orig = (settings.medgemma_base_url, settings.medgemma_api_key, settings.medgemma_model_id)

    print(f"Fetching {args.max_cases} MedQA cases (seed={args.seed})...")
    cases = await fetch_medqa(max_cases=args.max_cases, seed=args.seed)
    print(f"Loaded {len(cases)} cases.")

    try:
        baseline = await _run_side(
            "baseline", args.baseline_url, args.baseline_key, args.baseline_model,
            cases, args.delay, not args.no_drugs, not args.no_guidelines,
        )
        candidate = await _run_side(
            "candidate", args.candidate_url, args.candidate_key, args.candidate_model,
            cases, args.delay, not args.no_drugs, not args.no_guidelines,
        )
    finally:
        settings.medgemma_base_url, settings.medgemma_api_key, settings.medgemma_model_id = orig

    common = [c for c in baseline.correct_by_case if c in candidate.correct_by_case]
    if not common:
        print("ERROR: no shared scored cases across both sides", file=sys.stderr)
        return 2

    base_arr = [baseline.correct_by_case[c] for c in common]
    cand_arr = [candidate.correct_by_case[c] for c in common]
    baseline_acc = sum(base_arr) / len(base_arr)
    candidate_acc = sum(cand_arr) / len(cand_arr)
    mcnemar = mcnemar_test(base_arr, cand_arr)
    delta, delta_ci = paired_accuracy_delta_ci(base_arr, cand_arr)

    _print_comparison(baseline, candidate, common, baseline_acc, candidate_acc,
                       mcnemar, delta, delta_ci)

    passed, failures = evaluate_gate(
        baseline_acc=baseline_acc,
        candidate_acc=candidate_acc,
        delta_ci=delta_ci,
        p95_baseline_ms=_p95(list(baseline.latency_by_case.values())),
        p95_candidate_ms=_p95(list(candidate.latency_by_case.values())),
        min_candidate_acc=args.min_candidate_top1,
        max_accuracy_regression=args.max_accuracy_regression,
        max_latency_regression_pct=args.max_latency_regression,
    )

    print("\n" + "=" * 60)
    print("Upgrade gate")
    print("=" * 60)
    if passed:
        print("  PASS  candidate is suitable for promotion")
    else:
        print("  FAIL  candidate did not meet all gates:")
        for f in failures:
            print(f"        - {f}")

    payload = {
        "args": vars(args),
        "n_shared_cases": len(common),
        "primary_metric": PRIMARY_METRIC,
        "baseline": {
            "label": baseline.label, "model_id": baseline.model_id,
            "accuracy": round(baseline_acc, 4), "success_rate": round(baseline.success_rate, 4),
            "p95_latency_ms": round(_p95(list(baseline.latency_by_case.values())), 1),
            "metrics": baseline.metrics,
        },
        "candidate": {
            "label": candidate.label, "model_id": candidate.model_id,
            "accuracy": round(candidate_acc, 4), "success_rate": round(candidate.success_rate, 4),
            "p95_latency_ms": round(_p95(list(candidate.latency_by_case.values())), 1),
            "metrics": candidate.metrics,
        },
        "paired_delta": round(delta, 4),
        "paired_delta_ci95": [round(delta_ci[0], 4), round(delta_ci[1], 4)],
        "mcnemar": mcnemar,
        "gate_passed": passed,
        "gate_failures": failures,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\nResults written to {args.out}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

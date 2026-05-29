"""
Shared, pure evaluation metrics used by the agentic-tool eval suites
(drug-interaction accuracy, conflict detection, RAG retrieval, calibration).

All functions are deterministic and side-effect-free so they can be unit-tested
offline without a model endpoint.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Set, Tuple


def precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Precision, recall, F1 from raw counts. Returns 0.0 for undefined ratios."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def prf1_from_sets(predicted: Set, gold: Set) -> Tuple[float, float, float]:
    """Precision/recall/F1 treating predicted vs gold as sets of items."""
    predicted, gold = set(predicted), set(gold)
    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    return precision_recall_f1(tp, fp, fn)


def recall_at_k(ranked: Sequence, relevant: Iterable, k: int) -> float:
    """Fraction of relevant items appearing in the top-k of `ranked`."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    topk = set(ranked[:k])
    return len(topk & relevant) / len(relevant)


def precision_at_k(ranked: Sequence, relevant: Iterable, k: int) -> float:
    """Fraction of the top-k that are relevant."""
    if k <= 0:
        return 0.0
    relevant = set(relevant)
    topk = list(ranked[:k])
    if not topk:
        return 0.0
    return sum(1 for x in topk if x in relevant) / len(topk)


def ndcg_at_k(ranked: Sequence, relevant: Iterable, k: int) -> float:
    """Binary-relevance nDCG@k."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    dcg = 0.0
    for i, item in enumerate(ranked[:k]):
        if item in relevant:
            dcg += 1.0 / math.log2(i + 2)  # rank i is 0-indexed -> position i+1
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg else 0.0


def reciprocal_rank(ranked: Sequence, relevant: Iterable) -> float:
    """Reciprocal rank of the first relevant item (0.0 if none)."""
    relevant = set(relevant)
    for i, item in enumerate(ranked):
        if item in relevant:
            return 1.0 / (i + 1)
    return 0.0


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10
) -> float:
    """Expected Calibration Error: weighted mean gap between confidence and
    empirical accuracy across `n_bins` equal-width bins on [0, 1]."""
    n = len(confidences)
    if n == 0:
        return 0.0
    bins: List[List[Tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for conf, ok in zip(confidences, correct):
        idx = min(n_bins - 1, max(0, int(conf * n_bins)))
        bins[idx].append((conf, bool(ok)))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_conf = sum(c for c, _ in b) / len(b)
        acc = sum(1 for _, ok in b if ok) / len(b)
        ece += (len(b) / n) * abs(avg_conf - acc)
    return ece


def accuracy_by_label(labels: Sequence[str], correct: Sequence[bool]) -> Dict[str, float]:
    """Empirical accuracy grouped by an ordinal/categorical label (e.g. a
    Confidence bucket). Useful to check whether 'high' confidence is actually
    correct more often than 'low'."""
    buckets: Dict[str, List[bool]] = {}
    for label, ok in zip(labels, correct):
        buckets.setdefault(label, []).append(bool(ok))
    return {label: (sum(v) / len(v) if v else 0.0) for label, v in buckets.items()}

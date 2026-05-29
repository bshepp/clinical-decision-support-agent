"""
Statistical core of the model-upgrade A/B benchmark.

Both endpoints run the SAME cases, so the comparison is paired — McNemar's test
on discordant pairs plus a CI on the paired accuracy delta is far more powerful
than comparing two independent means, and the gate keys off the CI bound.
"""
import upgrade_benchmark as ub


def test_wilson_interval_brackets_estimate():
    lo, hi = ub.wilson_interval(8, 10)
    assert 0.0 <= lo < 0.8 < hi <= 1.0


def test_wilson_interval_empty_is_zero():
    assert ub.wilson_interval(0, 0) == (0.0, 0.0)


def test_mcnemar_detects_strong_difference():
    res = ub.mcnemar_test([True] * 20, [False] * 20)
    assert res["b"] == 20 and res["c"] == 0
    assert res["pvalue"] < 0.001


def test_mcnemar_identical_sides_not_significant():
    base = [True, False] * 10
    res = ub.mcnemar_test(base, list(base))
    assert res["b"] == 0 and res["c"] == 0
    assert res["pvalue"] == 1.0


def test_paired_delta_ci_positive_when_candidate_better():
    base = [True] * 10 + [False] * 10
    cand = [True] * 15 + [False] * 5
    delta, (lo, hi) = ub.paired_accuracy_delta_ci(base, cand)
    assert delta > 0
    assert lo <= delta <= hi


def test_gate_fails_on_accuracy_floor_and_ci_regression():
    passed, failures = ub.evaluate_gate(
        baseline_acc=0.88,
        candidate_acc=0.69,
        delta_ci=(-0.25, -0.13),
        p95_baseline_ms=1000.0,
        p95_candidate_ms=1100.0,
        min_candidate_acc=0.75,
        max_accuracy_regression=0.05,
        max_latency_regression_pct=0.20,
    )
    assert passed is False
    assert failures  # at least the floor + CI failures


def test_gate_passes_when_equivalent():
    passed, failures = ub.evaluate_gate(
        baseline_acc=0.88,
        candidate_acc=0.89,
        delta_ci=(-0.02, 0.04),
        p95_baseline_ms=1000.0,
        p95_candidate_ms=1050.0,
        min_candidate_acc=0.75,
        max_accuracy_regression=0.05,
        max_latency_regression_pct=0.20,
    )
    assert passed is True
    assert failures == []

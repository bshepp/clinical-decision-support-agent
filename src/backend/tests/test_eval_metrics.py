"""Pure evaluation metrics shared by the new eval suites."""
import math

import pytest

from validation import eval_metrics as em


def test_precision_recall_f1_basic():
    p, r, f1 = em.precision_recall_f1(tp=2, fp=1, fn=1)
    assert p == pytest.approx(2 / 3)
    assert r == pytest.approx(2 / 3)
    assert f1 == pytest.approx(2 / 3)


def test_precision_recall_f1_no_predictions_or_gold():
    assert em.precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)


def test_prf1_from_sets():
    p, r, f1 = em.prf1_from_sets({"a", "b", "c"}, {"b", "c", "d"})
    # tp=2 (b,c), fp=1 (a), fn=1 (d)
    assert p == pytest.approx(2 / 3)
    assert r == pytest.approx(2 / 3)


def test_recall_at_k():
    assert em.recall_at_k(["a", "b", "c"], {"b", "x"}, k=2) == pytest.approx(0.5)
    assert em.recall_at_k(["a", "b", "c"], {"b", "c"}, k=3) == pytest.approx(1.0)


def test_precision_at_k():
    assert em.precision_at_k(["a", "b", "c"], {"b", "x"}, k=2) == pytest.approx(0.5)


def test_ndcg_at_k_relevant_at_rank_two():
    # relevant doc at rank 2 -> DCG=1/log2(3); IDCG=1/log2(2)=1
    val = em.ndcg_at_k(["a", "b"], {"b"}, k=2)
    assert val == pytest.approx(1.0 / math.log2(3))


def test_ndcg_at_k_perfect():
    assert em.ndcg_at_k(["b", "a"], {"b"}, k=2) == pytest.approx(1.0)


def test_ndcg_at_k_no_relevant():
    assert em.ndcg_at_k(["a", "b"], set(), k=2) == 0.0


def test_reciprocal_rank():
    assert em.reciprocal_rank(["a", "b", "c"], {"b"}) == pytest.approx(0.5)
    assert em.reciprocal_rank(["a", "b"], {"z"}) == 0.0


def test_expected_calibration_error_overconfident():
    # All predictions claim confidence 1.0 but only half are correct -> ECE = 0.5
    ece = em.expected_calibration_error([1.0, 1.0], [True, False], n_bins=10)
    assert ece == pytest.approx(0.5)


def test_expected_calibration_error_perfectly_calibrated():
    # conf 0.5 with exactly half correct, in the same bin -> ECE = 0
    ece = em.expected_calibration_error([0.5, 0.5, 0.5, 0.5], [True, False, True, False], n_bins=10)
    assert ece == pytest.approx(0.0)


def test_accuracy_by_label_is_monotonic_input():
    labels = ["high", "high", "low", "low"]
    correct = [True, True, False, True]
    acc = em.accuracy_by_label(labels, correct)
    assert acc["high"] == pytest.approx(1.0)
    assert acc["low"] == pytest.approx(0.5)

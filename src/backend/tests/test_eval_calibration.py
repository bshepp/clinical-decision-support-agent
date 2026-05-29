"""
Confidence calibration: is a 'very high' top diagnosis actually correct more
often than a 'low' one? Reports per-label accuracy, ECE, and monotonicity.
"""
from validation import eval_calibration as ec


def test_confidence_score_ordering():
    assert ec.confidence_to_score("very high") > ec.confidence_to_score("moderate")
    assert ec.confidence_to_score("moderate") > ec.confidence_to_score("very low")


def test_calibration_report_monotonic():
    labels = ["very low", "low", "moderate", "high", "very high"]
    correct = [False, False, True, True, True]
    r = ec.calibration_report(labels, correct)
    assert r["monotonic"] is True
    assert 0.0 <= r["ece"] <= 1.0
    assert r["per_label_accuracy"]["very high"] == 1.0


def test_calibration_report_non_monotonic():
    # low confidence correct, high confidence wrong -> miscalibrated
    r = ec.calibration_report(["low", "high"], [True, False])
    assert r["monotonic"] is False


def test_unrecognized_label_does_not_crash():
    r = ec.calibration_report(["unrecognized — requires review"], [True])
    assert "ece" in r and r["n"] == 1

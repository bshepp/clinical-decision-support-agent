"""
The unified runner's --regression / --all path must not crash on the
run_regression_suite() return contract (it returns a 2-tuple, not 3 values).
"""
import validation.run_validation as rv
from validation.base import ValidationSummary


class _FakeReg:
    def __init__(self, case_id, passed):
        self.case_id = case_id
        self.passed = passed


async def test_regression_branch_handles_two_tuple(monkeypatch):
    summary = ValidationSummary(
        dataset="regression",
        total_cases=2,
        successful_cases=1,
        failed_cases=1,
        metrics={},
        per_case=[],
        run_duration_sec=0.0,
    )

    async def fake_suite(*args, **kwargs):
        return ([_FakeReg("c1", True), _FakeReg("c2", False)], summary)

    monkeypatch.setattr(rv, "run_regression_suite", fake_suite)
    monkeypatch.setattr(rv, "_print_combined_summary", lambda *a, **k: None)
    monkeypatch.setattr(rv, "_save_combined_report", lambda *a, **k: None)

    results = await rv.run_all_validations(
        run_medqa=False,
        run_mtsamples=False,
        run_pmc=False,
        run_regression=True,
        fetch_only=False,
    )

    assert results["regression"]["total"] == 2
    assert results["regression"]["passed"] == 1
    assert results["regression"]["failures"] == ["c2"]


async def test_run_extra_evals_noop_when_all_flags_off():
    # With every flag off, no eval module is imported or executed.
    assert await rv.run_extra_evals(rag_quality=False, ddi_eval=False, safety=False) == {}

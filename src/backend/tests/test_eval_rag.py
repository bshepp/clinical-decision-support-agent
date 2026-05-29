"""RAG retrieval-quality eval: recall@k / nDCG@k / MRR over gold judgments."""
import pytest

from validation import eval_rag as er


def test_evaluate_retrieval_aggregates():
    gold = {"q1": {"g1"}, "q2": {"g2", "g3"}}
    ranked = {"q1": ["g1", "x"], "q2": ["z", "g2"]}

    def fake(query, k):
        return ranked[query][:k]

    res = er.evaluate_retrieval(fake, gold, k=2)
    assert res["recall@k"] == pytest.approx((1.0 + 0.5) / 2)
    assert res["mrr"] == pytest.approx((1.0 + 0.5) / 2)
    assert res["no_relevant_rate"] == 0.0
    assert res["n_queries"] == 2


def test_no_relevant_returned_is_counted():
    gold = {"q1": {"g1"}}

    def fake(query, k):
        return ["x", "y"]

    res = er.evaluate_retrieval(fake, gold, k=2)
    assert res["recall@k"] == 0.0
    assert res["no_relevant_rate"] == 1.0


def test_gold_judgments_are_nonempty_and_well_formed():
    gold = er.build_gold_judgments()
    assert len(gold) >= 8
    assert all(isinstance(v, set) and v for v in gold.values())

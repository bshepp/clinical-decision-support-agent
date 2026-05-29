"""
RAG retrieval-quality eval.

Scores the guideline retriever with standard IR metrics (recall@k, nDCG@k, MRR,
precision@k) plus a 'no relevant guideline returned' rate, against a small set of
unambiguous gold query -> guideline_id judgments over the 62-guideline corpus.

This makes embedding-model / chunking changes measurable and justifies a
relevance-score cutoff before low-relevance docs reach conflict/synthesis.

evaluate_retrieval() is pure/offline-testable; run_rag_eval() runs against the
LOCAL ChromaDB index (sentence-transformers embeddings) — no LLM endpoint needed.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Set

from validation.eval_metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def build_gold_judgments() -> Dict[str, Set[str]]:
    """Unambiguous query -> relevant guideline_id(s). Ids match
    app/data/clinical_guidelines.json."""
    return {
        "type 2 diabetes management first-line therapy": {"endo-001"},
        "diabetic ketoacidosis DKA management insulin": {"endo-002"},
        "acute chest pain evaluation acute coronary syndrome": {"cardio-002"},
        "hypertension high blood pressure management": {"cardio-001"},
        "heart failure with reduced ejection fraction management": {"cardio-003"},
        "atrial fibrillation anticoagulation stroke prevention": {"cardio-004"},
        "COPD chronic obstructive pulmonary disease exacerbation": {"pulm-001"},
        "asthma management controller therapy": {"pulm-002"},
        "community-acquired pneumonia antibiotics": {"pulm-003"},
        "sepsis management lactate antibiotics fluids": {"em-002"},
        "acute ischemic stroke thrombolysis tPA": {"em-001"},
        "anaphylaxis emergency epinephrine": {"em-004"},
    }


def evaluate_retrieval(
    retriever_fn: Callable[[str, int], Sequence[str]],
    gold: Dict[str, Set[str]],
    k: int = 5,
) -> Dict[str, float]:
    """Aggregate IR metrics over the gold judgments.

    retriever_fn(query, k) must return a ranked list of guideline ids.
    """
    recalls: List[float] = []
    ndcgs: List[float] = []
    rrs: List[float] = []
    precisions: List[float] = []
    no_relevant = 0

    for query, relevant in gold.items():
        ranked = list(retriever_fn(query, k))
        recalls.append(recall_at_k(ranked, relevant, k))
        ndcgs.append(ndcg_at_k(ranked, relevant, k))
        rrs.append(reciprocal_rank(ranked, relevant))
        precisions.append(precision_at_k(ranked, relevant, k))
        if not (set(ranked[:k]) & set(relevant)):
            no_relevant += 1

    n = len(gold)
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return {
        "n_queries": n,
        "k": k,
        "recall@k": mean(recalls),
        "ndcg@k": mean(ndcgs),
        "mrr": mean(rrs),
        "precision@k": mean(precisions),
        "no_relevant_rate": (no_relevant / n) if n else 0.0,
    }


async def run_rag_eval(k: int = 5, gold: Dict[str, Set[str]] = None) -> Dict[str, float]:
    """Run the eval against the local ChromaDB guideline index (no LLM endpoint)."""
    from app.tools.guideline_retrieval import GuidelineRetrievalTool

    tool = GuidelineRetrievalTool()
    await tool._ensure_initialized()

    def retriever(query: str, kk: int) -> List[str]:
        n = min(kk, tool._collection.count() or 1)
        res = tool._collection.query(query_texts=[query], n_results=n)
        ids = res.get("ids") or [[]]
        return ids[0] if ids else []

    return evaluate_retrieval(retriever, gold or build_gold_judgments(), k=k)

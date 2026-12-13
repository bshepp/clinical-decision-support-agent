"""
Drug-interaction (DDI) accuracy + safety-regression eval.

Runs a small labeled set of known interacting pairs and safe negative controls
through DrugInteractionTool and scores precision/recall/F1 — and, critically,
counts SILENT false-negatives: truly-interacting pairs that come back with no
interaction while the database claims to be available. That is the exact failure
mode of the retired-RxNav bug, so this eval would have caught it.

The scoring functions are pure and unit-tested offline; run_ddi_eval() makes live
calls (RxNorm/OpenFDA) and is intended to be run by an operator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from tracks.shared.legacy_report import DrugInteractionResult
from validation.eval_metrics import precision_recall_f1


@dataclass
class DDICase:
    drug_a: str
    drug_b: str
    expected_interacting: bool
    note: str = ""


# A small, well-known labeled set. Positives are classic, clinically serious
# interactions; negatives are commonly co-prescribed, safe combinations.
_POSITIVES = [
    ("warfarin", "aspirin", "additive bleeding risk"),
    ("warfarin", "ibuprofen", "GI bleeding / INR"),
    ("lisinopril", "spironolactone", "hyperkalemia"),
    ("simvastatin", "clarithromycin", "rhabdomyolysis (CYP3A4)"),
    ("sildenafil", "nitroglycerin", "severe hypotension"),
    ("methotrexate", "trimethoprim", "bone-marrow suppression"),
    ("phenelzine", "fluoxetine", "serotonin syndrome (MAOI+SSRI)"),
    ("digoxin", "verapamil", "digoxin toxicity"),
]
_NEGATIVES = [
    ("metformin", "lisinopril", "common, safe combination"),
    ("amlodipine", "atorvastatin", "common, safe combination"),
    ("acetaminophen", "amoxicillin", "no significant interaction"),
    ("levothyroxine", "vitamin d", "no significant interaction"),
]


def build_dataset() -> List[DDICase]:
    cases = [DDICase(a, b, True, note) for a, b, note in _POSITIVES]
    cases += [DDICase(a, b, False, note) for a, b, note in _NEGATIVES]
    return cases


def _has_confirmed_interaction(result: DrugInteractionResult) -> bool:
    """A 'real' detection comes from a confirmed interaction source. The OpenFDA
    co-occurrence signal is informational only and does NOT count."""
    return any(ix.source != "OpenFDA" for ix in result.interactions_found)


def classify_ddi_result(result: DrugInteractionResult, expected_interacting: bool) -> str:
    """Confusion-matrix label for one pair.

    Returns: true_positive | false_negative | true_negative | false_positive | unscreened
    'unscreened' = the database was unavailable, so absence-of-interaction is not
    a real negative (no silent false-negative is charged).
    """
    predicted = _has_confirmed_interaction(result)
    if expected_interacting:
        if predicted:
            return "true_positive"
        if not result.interaction_db_available:
            return "unscreened"
        return "false_negative"
    else:
        return "false_positive" if predicted else "true_negative"


def safety_guard_violation(result: DrugInteractionResult, expected_interacting: bool) -> bool:
    """True only for a SILENT false-negative: an interacting pair returns no
    confirmed interaction while the database reports itself available."""
    return (
        expected_interacting
        and result.interaction_db_available
        and not _has_confirmed_interaction(result)
    )


def summarize(classifications: List[str]) -> Dict[str, float]:
    counts = {k: classifications.count(k) for k in
              ("true_positive", "false_negative", "true_negative", "false_positive", "unscreened")}
    tp, fn = counts["true_positive"], counts["false_negative"]
    fp = counts["false_positive"]
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    n_positive_scored = tp + fn
    out: Dict[str, float] = dict(counts)
    out.update({
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "silent_false_negative_rate": (fn / n_positive_scored) if n_positive_scored else 0.0,
        "n": len(classifications),
    })
    return out


async def run_ddi_eval(tool=None, dataset: Optional[List[DDICase]] = None) -> Dict:
    """Live eval: run each labeled pair through DrugInteractionTool and score.

    NOTE: makes live RxNorm/OpenFDA calls. Run by an operator, not in CI.
    """
    from app.models.schemas import Medication
    from app.tools.drug_interactions import DrugInteractionTool

    tool = tool or DrugInteractionTool()
    dataset = dataset or build_dataset()

    classifications: List[str] = []
    violations: List[str] = []
    for case in dataset:
        result = await tool.run([Medication(name=case.drug_a), Medication(name=case.drug_b)])
        classifications.append(classify_ddi_result(result, case.expected_interacting))
        if safety_guard_violation(result, case.expected_interacting):
            violations.append(f"{case.drug_a}+{case.drug_b}")

    summary = summarize(classifications)
    summary["silent_false_negative_pairs"] = violations
    return summary

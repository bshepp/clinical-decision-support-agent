"""What the model is asked to fill in carries no status, receipt, source or warning field."""
import ast
from pathlib import Path
from typing import Any, Iterator

from tests.interlock.conftest import corpus, directory, honest_script, interactions, run_case, sources

FORBIDDEN_DEFS = {"Receipt", "LockResult", "Finding", "SourceInfo", "CheckedItem", "ItemChecks", "QuoteCheck",
                  "ChecksSection", "CheckOutcome", "InterlockedReport", "Outcome", "Reason", "ItemStatus"}
FORBIDDEN_PROPERTIES = {"status", "outcome", "reason", "receipt", "receipts", "released", "held", "checked",
                        "source", "sources", "sources_cited", "caveat", "caveats", "warning", "warnings"}
ALLOWED_MODELS = {"PatientProfile", "ClinicalReasoningResult", "GapDetectionResult", "SynthesisOpinion"}
STRUCTURED_CALLS = {"generate_structured", "generate_structured_detailed"}
APP = Path(__file__).resolve().parents[2] / "app"


def _all_property_names(schema: Any) -> Iterator[str]:
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "properties" and isinstance(value, dict):
                yield from value.keys()
            yield from _all_property_names(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from _all_property_names(value)


async def test_no_model_facing_schema_carries_a_status_or_receipt(sources):
    orch, _ = await run_case(honest_script(), sources)
    assert {m.__name__ for m in orch.model.response_models} == ALLOWED_MODELS
    for model in orch.model.response_models:
        schema = model.model_json_schema()
        assert not FORBIDDEN_DEFS & set(schema.get("$defs", {})), model
        assert not FORBIDDEN_PROPERTIES & set(_all_property_names(schema)), model


def test_every_structured_call_site_under_app_uses_an_allowed_model():
    found = 0
    for path in sorted(APP.rglob("*.py")):
        if "services" in path.relative_to(APP).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in STRUCTURED_CALLS):
                continue
            found += 1
            keyword = next((k.value for k in node.keywords if k.arg == "response_model"), None)
            assert keyword is not None, f"{path}:{node.lineno} does not pass response_model by keyword"
            assert isinstance(keyword, ast.Name) and keyword.id in ALLOWED_MODELS, \
                f"{path}:{node.lineno} uses {ast.dump(keyword)}"
    assert found >= len(ALLOWED_MODELS)

"""A marker string put in every model-written string must surface only where model text is labelled."""
import json
from typing import Any

from tests.interlock.conftest import (
    corpus, directory, honest_script, interactions, run_case, sources, walk_strings,
)

CANARY = "ZQX-CANARY-7741"
ALLOWED_LAST_KEYS = {"as_written", "cited_id_as_written", "allergies_as_written"}
ENUM_KEYS = {"likelihood", "priority", "severity", "gap_type", "intent"}


def _append_to_every_string(value: Any, suffix: str, key: str = "") -> Any:
    """Append the suffix to every string except enum-valued fields."""
    if isinstance(value, str):
        return value if key in ENUM_KEYS else value + suffix
    if isinstance(value, dict):
        return {k: _append_to_every_string(v, suffix, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_append_to_every_string(v, suffix, key) for v in value]
    return value


async def test_model_text_appears_only_where_it_is_labelled(sources):
    base = honest_script()
    base["PatientProfile"] = json.dumps(json.loads(base["PatientProfile"]) | {"allergies": ["tessaline"]})
    script = {name: json.dumps(_append_to_every_string(json.loads(raw), " " + CANARY))
              for name, raw in base.items()}
    _, report = await run_case(script, sources)
    hits = [path for path, value in walk_strings(report.model_dump(mode="json")) if CANARY in value]
    assert any(path[0] == "opinion" for path in hits)
    assert any(path[0] == "checks" for path in hits)          # the labelled as-written fields are exercised
    for path in hits:
        keys = [p for p in path if isinstance(p, str)]
        assert path[0] == "opinion" or keys[-1] in ALLOWED_LAST_KEYS, path

"""The frontend's report types and copy stay in step with the backend."""
import re
from pathlib import Path

from app.interlock.types import Finding, LockResult, Receipt, SourceInfo
from app.interlock.wording import REASON_TEXT
from app.models.report import (
    ChecksSection, CheckedItem, InterlockedReport, OpinionSection, PipelineLine, QuoteCheck,
)

FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "src"


def test_types_file_names_every_report_field():
    ts = (FRONTEND / "lib" / "reportTypes.ts").read_text(encoding="utf-8")
    for model in [InterlockedReport, ChecksSection, CheckedItem, QuoteCheck, OpinionSection,
                  PipelineLine, LockResult, Receipt, Finding, SourceInfo]:
        block = re.search(rf"export interface {model.__name__} \{{(.*?)\n\}}", ts, re.S)
        assert block, f"interface {model.__name__}"
        for field in model.model_fields:
            assert re.search(rf"^\s+{field}\??:", block.group(1), re.M), f"{model.__name__}.{field}"


def test_stale_copy_is_gone():
    text = "".join(p.read_text(encoding="utf-8") for p in FRONTEND.rglob("*.ts*"))
    for stale in ["Checking RxNorm interactions", "Querying OpenFDA", "real FDA", "drug_interaction_warnings",
                  "sources_cited"]:
        assert stale not in text, stale


def test_frontend_holds_no_copy_of_the_status_wording():
    text = "".join(p.read_text(encoding="utf-8") for p in FRONTEND.rglob("*.ts*"))
    for template in REASON_TEXT.values():
        fixed = max(re.split(r"\{[a-z_]+\}", template), key=len).strip()
        assert fixed not in text, fixed

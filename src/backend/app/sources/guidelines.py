"""The bundled guideline file, exposed as a source the quote lock can check against."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from app.interlock.sources import GuidelineEntry, SourceUnavailable
from app.interlock.types import SourceInfo

CORPUS_PATH = Path(__file__).parent.parent / "data" / "clinical_guidelines.json"


class GuidelineCorpus:
    def __init__(self, path: Path = CORPUS_PATH) -> None:
        try:
            raw = Path(path).read_bytes()
            data = json.loads(raw.decode("utf-8"))
            entries = [
                GuidelineEntry(id=str(g["id"]), title=str(g["title"]), source=str(g["source"]),
                               text=str(g["text"]), url=g.get("url") or None)
                for g in data
            ]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise SourceUnavailable(f"cannot read guideline corpus {path}: {exc}") from exc
        self._entries = entries
        self._by_id = {e.id: e for e in entries}
        self.info = SourceInfo(
            id="demo-guideline-corpus",
            version=hashlib.sha256(raw).hexdigest()[:12],
            licence="written for this project",
            standing="demo corpus: summaries written for this project, not the guidelines themselves",
        )

    def entries(self) -> list[GuidelineEntry]:
        return list(self._entries)

    def get(self, entry_id: str) -> Optional[GuidelineEntry]:
        return self._by_id.get(entry_id)

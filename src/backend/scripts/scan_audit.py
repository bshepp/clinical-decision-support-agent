"""Print every name the text scan finds in the guideline texts and demo case texts."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.sources.registry import load_sources  # noqa: E402

CASES_DIR = Path(__file__).resolve().parent.parent / "app" / "demo" / "cases"


def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def _texts(sources):
    if sources.corpus is not None:
        for entry in sources.corpus.entries():
            yield f"guideline {entry.id}", entry.text
    if CASES_DIR.is_dir():
        for case in sorted(CASES_DIR.glob("*.json")):
            try:
                data = json.loads(case.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for text in _strings(data):
                yield f"case {case.name}", text


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sources = load_sources()
    scanner = sources.scanner
    print(f"scanner vocabulary: {scanner.vocabulary_size}; stoplisted names seen: "
          f"{len(scanner.ignored)}")
    counts: Counter[str] = Counter()
    example: dict[str, str] = {}
    for label, text in _texts(sources):
        lines = text.splitlines() or [text]
        for line in lines:
            for name in scanner.names_in(line):
                counts[name] += 1
                at = max(line.lower().find(name), 0)
                snippet = line[max(at - 60, 0):at + len(name) + 60].replace("\n", " ")
                example.setdefault(name, f"[{label}] ...{snippet}...")
    for name, count in counts.most_common():
        print(f"{count:5d}  {name}  |  {example[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

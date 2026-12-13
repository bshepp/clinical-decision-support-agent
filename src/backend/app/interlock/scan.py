"""Deterministic text scan: drug names and allergy statements in free text.

The scan may over-find; it is never the reason anything is cleared. The model
can widen what is checked, never narrow it. Standard library only.
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping, Optional

SCAN_STOPLIST: frozenset[str] = frozenset({
    "glucose", "potassium", "sodium", "calcium", "magnesium", "iron", "oxygen",
    "water", "urea", "creatinine", "cholesterol", "albumin", "lactate",
    "bicarbonate", "phosphate", "chloride", "ethanol", "alcohol", "caffeine",
    "nicotine", "air", "today", "thrive",
})

ALLERGY_CLASS_ALIASES: dict[str, str] = {
    "sulfa": "Sulfonamides",
    "sulfa drugs": "Sulfonamides",
    "sulfonamide": "Sulfonamides",
    "sulfonamides": "Sulfonamides",
    "pcn": "Penicillins",
    "penicillin": "Penicillins",
    "penicillins": "Penicillins",
    "cephalosporin": "Cephalosporins",
    "cephalosporins": "Cephalosporins",
}

# A word is a run of letters/digits; anything else (space, hyphen, punctuation,
# underscore) is a boundary. Matching whole tokens gives "not preceded or
# followed by a letter or digit" without one giant regex alternation.
_TOKEN = re.compile(r"[^\W_]+")
_SENTENCE_END = re.compile(r"[.;\n]")

Table = dict[tuple[str, ...], str]


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _scan(tokens: list[str], table: Table, longest: int) -> list[str]:
    """Longest match at each position; a consumed token is not matched again.
    Returns distinct table values in order of first appearance."""
    found: list[str] = []
    seen: set[str] = set()
    i, n = 0, len(tokens)
    while i < n:
        for size in range(min(longest, n - i), 0, -1):
            value = table.get(tuple(tokens[i:i + size]))
            if value is not None:
                if value not in seen:
                    seen.add(value)
                    found.append(value)
                i += size
                break
        else:
            i += 1
    return found


class DrugNameScanner:
    def __init__(
        self,
        names: Iterable[str],
        stoplist: Iterable[str] = SCAN_STOPLIST,
        min_length: int = 4,
    ) -> None:
        stop = {s.strip().lower() for s in stoplist}
        self._table: Table = {}
        self._longest = 0
        ignored: set[str] = set()
        for raw in names:
            name = " ".join(raw.lower().split())
            if len(name) < min_length:
                continue
            if name in stop:
                ignored.add(name)
                continue
            toks = tuple(_tokens(name))
            if not toks:
                continue
            self._table[toks] = name
            self._longest = max(self._longest, len(toks))
        self.ignored: list[str] = sorted(ignored)
        self.vocabulary_size: int = len(self._table)

    def names_in(self, text: str) -> list[str]:
        return _scan(_tokens(text), self._table, self._longest)


_NO_ALLERGY_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bNKDA\b",
        r"\bNKA\b",
        r"\bno known (?:drug |medication )?allergies\b",
        r"\bdenies (?:any )?(?:drug |medication )?allergies\b",
        r"\ballergies:\s*(?:none|nil|no known|nka|nkda)",
    )
]


def states_no_known_allergies(text: str) -> Optional[str]:
    """The matched phrase if the text says there are no known allergies."""
    for pattern in _NO_ALLERGY_PATTERNS:
        m = pattern.search(text)
        if m:
            return m.group(0)
    return None


_PLACEHOLDERS = frozenset({"none", "none known", "nil", "n/a"})


def is_no_allergy_placeholder(value: str) -> bool:
    v = " ".join(value.strip().lower().rstrip(".").split())
    if v in _PLACEHOLDERS:
        return True
    m = states_no_known_allergies(v)
    return m is not None and m.lower() == v


_ALLERGY_SENTENCE = re.compile(r"allerg|anaphyla", re.IGNORECASE)


def allergy_context_names(
    text: str,
    scanner: DrugNameScanner,
    aliases: Mapping[str, str] = ALLERGY_CLASS_ALIASES,
) -> list[str]:
    """Drug names and alias keys found in sentences that are about allergy.
    Negation is ignored on purpose: it can only widen the check."""
    table: Table = dict(scanner._table)
    longest = scanner._longest
    for key in aliases:
        toks = tuple(_tokens(key))
        if toks:
            table[toks] = key
            longest = max(longest, len(toks))
    found: list[str] = []
    seen: set[str] = set()
    for sentence in _SENTENCE_END.split(text):
        if not _ALLERGY_SENTENCE.search(sentence):
            continue
        for value in _scan(_tokens(sentence), table, longest):
            if value not in seen:
                seen.add(value)
                found.append(value)
    return found

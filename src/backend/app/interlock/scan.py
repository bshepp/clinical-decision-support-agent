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
    # added after the scan audit of the real sources (everyday word, severity
    # grade, mnemonic or lab analyte in the guideline texts; never a medication there)
    "lead", "gold", "hydrogen", "thrombin", "lipase", "amylase",
})

# Words that are plain English (or a severity grade), not substances: only these
# are also ignored inside allergy statements. Every other stoplisted name (iron,
# sodium, ...) is still read there, because an allergy to it can be real.
SCAN_EVERYDAY_WORDS: frozenset[str] = frozenset({"air", "today", "thrive", "water", "lead"})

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

Table = dict[tuple[str, ...], str]


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _scan(tokens: list[str], table: Table, longest: int) -> list[str]:
    """Longest match at each start position, then advance one token, so a name
    that starts inside a longer match is still found. Returns distinct table
    values in order of first appearance."""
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
                break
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
        self._allergy_only: Table = {}   # stoplisted names that are not everyday words
        for raw in names:
            name = " ".join(raw.lower().split())
            if len(name) < min_length:
                continue
            toks = tuple(_tokens(name))
            if not toks:
                continue
            if name in stop:
                ignored.add(name)
                if name not in SCAN_EVERYDAY_WORDS:
                    self._allergy_only[toks] = name
                continue
            self._table[toks] = name
            self._longest = max(self._longest, len(toks))
        self.ignored: list[str] = sorted(ignored)
        self.vocabulary_size: int = len(self._table)

    def allergy_table(self, aliases: Iterable[str] = ()) -> tuple[Table, int]:
        """The name table for allergy statements: every name except the everyday words,
        plus each alias mapped to itself, and the longest entry in words."""
        table: Table = {**self._allergy_only, **self._table}
        longest = max([self._longest, *(len(t) for t in self._allergy_only)])
        for key in aliases:
            toks = tuple(_tokens(key))
            if toks:
                table[toks] = key
                longest = max(longest, len(toks))
        return table, longest

    def names_in(self, text: str) -> list[str]:
        return _scan(_tokens(text), self._table, self._longest)


_NO_ALLERGY_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bNKDA\b",
        r"\bNKA\b",
        r"\bno known (?:drug |medication )?allergies\b",
        r"\bdenies (?:any )?(?:drug |medication )?allergies\b",
        r"\ballergies:\s*(?:none(?: known)?|nil(?: known)?|no known|nka|nkda)(?=\s*(?:[.;,\n]|$))",
    )
]


_EXCEPTION_WORDS = re.compile(
    r"\b(?:except|other than|apart from|aside from|besides|but)\b", re.IGNORECASE
)


def states_no_known_allergies(text: str) -> Optional[str]:
    """The matched phrase if the text says there are no known allergies.
    A statement with an exception in the same sentence ("NKDA except codeine")
    is not one: this is the only path that can clear an empty allergy list."""
    for pattern in _NO_ALLERGY_PATTERNS:
        m = pattern.search(text)
        if m:
            end = _SENTENCE_END.search(text, m.end())
            rest = text[m.end():end.start() if end else len(text)]
            if _EXCEPTION_WORDS.search(rest):
                return None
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
# A sentence ends at a newline, or at a "." followed by whitespace or the end
# that does not directly follow a digit ("1." and decimals do not split).
_SENTENCE_END = re.compile(r"\n|(?<!\d)\.(?=\s|$)")
_ALLERGY_HEADER = re.compile(r"allerg[^:.;\n]{0,40}:", re.IGNORECASE)
_LIST_MARKER = re.compile(r"\s*(?:[-*\u2022]|\d+[.)])")
_LABEL_ONLY = re.compile(r"[^:]*:\s*")

SECTION_LABELS: frozenset[str] = frozenset({
    "medications", "medication", "meds", "current medications", "current meds",
    "home medications", "home meds", "medication list", "pmh",
    "past medical history", "medical history", "history", "hpi",
    "history of present illness", "social history", "family history",
    "surgical history", "psh", "vitals", "vital signs", "labs", "laboratory",
    "lab results", "exam", "physical exam", "examination", "assessment", "plan",
    "assessment and plan", "impression", "diagnosis", "diagnoses",
    "problem list", "problems", "chief complaint", "cc", "ros",
    "review of systems", "imaging", "procedures", "immunizations",
    "vaccinations",
})
_SECTION_LINE = re.compile(
    r"\s*(" + "|".join(re.escape(x) for x in sorted(SECTION_LABELS, key=len, reverse=True))
    + r")\s*:",
    re.IGNORECASE,
)


def _allergy_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the text that are allergy context: sentences about
    allergy, plus lists that follow an allergy header."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in list(_SENTENCE_END.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        if _ALLERGY_SENTENCE.search(text, start, end):
            spans.append((start, end))
        if m:
            start = m.end()
    mode: Optional[str] = None  # None, "all" or "marked"
    pos = 0
    for line in text.split("\n"):
        end = pos + len(line)
        header = _ALLERGY_HEADER.search(line)
        if header:
            mode = "all" if not line[header.end():].strip() else "marked"
        elif mode is not None:
            marked = _LIST_MARKER.match(line) is not None
            if (
                not line.strip()
                or (not marked and _LABEL_ONLY.fullmatch(line))
                or (not marked and _SECTION_LINE.match(line))
            ):
                mode = None
            elif mode == "all" or marked:
                spans.append((pos, end))
        pos = end + 1
    spans.sort()
    merged: list[tuple[int, int]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def allergy_context_names(
    text: str,
    scanner: DrugNameScanner,
    aliases: Mapping[str, str] = ALLERGY_CLASS_ALIASES,
) -> list[str]:
    """Drug names and alias keys found in allergy context (sentences about
    allergy and lists under an allergy header). Negation is ignored on
    purpose: it can only widen the check."""
    table, longest = scanner.allergy_table(aliases)
    found: list[str] = []
    seen: set[str] = set()
    for a, b in _allergy_spans(text):
        for value in _scan(_tokens(text[a:b]), table, longest):
            if value not in seen:
                seen.add(value)
                found.append(value)
    return found

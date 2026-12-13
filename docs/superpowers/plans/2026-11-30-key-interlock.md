# Key Interlock Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the CDS report so the model returns opinion only, code-run lookups decide which medications are released or held (each with a receipt), and an offline proof suite shows this holds when sources break and the model lies.

**Architecture:** A small, liftable `app/interlock/` package holds the lock types, fixed wording, source protocols, the text scan and the three locks. Concrete sources live in `app/sources/`. The orchestrator runs a final lock pass after the last model call and a pure assembler builds the report from two separate inputs, the model's opinion and the lock results. The report type is never passed to the model.

**Tech Stack:** Python 3.13 (existing venv), FastAPI, Pydantic v2, httpx, pytest + pytest-asyncio (`asyncio_mode = auto`); Next.js 14, React 18, TypeScript, Tailwind 3.

**Spec:** `docs/superpowers/specs/2026-11-25-key-interlock-design.md`. Read it first. Section 11 of the spec overrides its earlier sections.

## Global Constraints

- Run everything from `src/backend` with `venv/Scripts/python.exe`. Do not install, upgrade or pin packages. Do not edit `requirements.txt`. Do not open `src/backend/.env`.
- Tests: `venv/Scripts/python.exe -m pytest tests` (74 pass before Task 1). `pytest.ini` sets `-q`; read the exit code, not the summary line.
- Pydantic v2 models, async, type hints. Every model call goes through `app/services/medgemma.py`. No LangChain or LlamaIndex.
- "Graceful degradation" means degrading to `not_checked`, never to `clear`.
- No model-written string may be placed in a status, reason, text, finding or receipt field. Model text is allowed in exactly two places in the report: under `report.opinion`, and in fields named `as_written`, `allergies_as_written` or `cited_id_as_written`.
- No class passed as `response_model` may contain a status, outcome, receipt, source, warning or caveat field. `InterlockedReport` is never a `response_model`.
- `Receipt(...)` is constructed only inside `app/interlock/locks.py`.
- No lock function raises. Any exception inside a lock becomes `not_checked`.
- RxNav: exact or normalized name match only (`search=2`, RxNav's "exact or normalized" setting). Never call `approximateTerm`. At most 20 requests per second. Cache only HTTP 200 answers with the expected shape.
- The proof suite (`tests/interlock/`) and demo mode run with no network and no GPU endpoint. Fixture drug names are invented and must stay invented.
- A test in `tests/interlock/` may patch a lock, `run_checks` or `assemble_report` only to raise, to sleep, or to pass the call through to the real function. It never makes one return a made-up value.
- Nothing under `app/interlock/` imports from any other part of `app/`. Nothing under `app/sources/` imports from `app/models/`, `app/tools/` or `app/agent/`.
- Nothing downloaded is committed. `src/backend/data/sources/` is git-ignored.
- Never weaken an existing test. Every changed, moved or deleted existing test is listed in Task 16.
- A test shown as a name, `...` and a comment is a sketch: write it with real assertions that pin what the comment says. A test helper used by more than one test file is defined once in `tests/interlock/conftest.py` and imported (`from tests.interlock.conftest import ...`); a test file outside `tests/interlock/` that needs that conftest's fixtures imports them by name the same way.
- Work on branch `feat/key-interlock`. One commit per task. Never push. End each commit message with the attribution lines the session provides.

## Review Focus

Input classes the spec implies and that are most likely to bite a person using this. Each has a test in the task named.

1. A drug given by brand or as a combination product ("Bactrim" is two ingredients): every ingredient is compared, and an interaction on the second ingredient still flags. Task 2 (resolve), Task 4 (row I14).
2. The same drug under two names (current "Coumadin", proposed "warfarin"): never compared with itself, never a self-interaction, never a lost item. Task 4 (row I15), Task 8.
3. Drug names next to punctuation, in capitals, hyphenated, or as part of a longer word: found as whole words only. Task 3.
4. Allergy text that is negated or mixed ("no allergy to X"; "NKDA" alongside a listed allergy): the scan may over-flag but nothing clears because of it; a listed allergy beats "NKDA". Task 3, Task 8.
5. A lookup that fails once (timeout, 500) must not be remembered as "name not recognised" on the next request. Task 5.

---

## File Structure

```
src/backend/
  app/interlock/            liftable core: no imports from the rest of app/
    types.py                enums, Receipt, Finding, LockResult, SourceInfo
    wording.py              fixed text keyed by enums
    sources.py              source protocols and their value types
    scan.py                 drug-name scan, no-known-allergies search
    locks.py                interaction, allergy and quote locks
  app/sources/
    table.py                JSON-table interaction source and drug directory
    rxnav.py                NLM RxNav drug directory with a disk cache
    guidelines.py           bundled guideline entries as a quote source
    registry.py             SourceSet, load_sources, simulated outage
    ddinter_build.py        turns DDInter CSV files into a table index
  app/models/report.py      InterlockedReport and its parts (never model-facing)
  app/models/state.py       AgentState, CaseResult (moved out of schemas.py)
  app/services/scripted.py  ScriptedMedGemma
  app/agent/checks.py       the lock pass over the checked set
  app/agent/assembler.py    builds the report from opinion + lock results
  app/api/runtime.py        builds an Orchestrator for a request
  app/api/demo.py           GET /api/demo/cases
  app/demo/                 loader.py, cases/*.json
  scripts/                  setup_sources.py, scan_audit.py, run_demo_case.py
  tracks/shared/legacy_report.py, legacy_synthesis.py   frozen copies
  tests/interlock/          the proof suite (own conftest.py and fixtures/)
src/frontend/src/
  lib/reportTypes.ts, lib/reportToMarkdown.ts, components/InterlockReport.tsx
```

---

### Task 1: Lock types and fixed wording

**Files:**
- Create: `src/backend/app/interlock/__init__.py`, `app/interlock/types.py`, `app/interlock/wording.py`
- Test: `src/backend/tests/interlock/__init__.py` (empty), `tests/interlock/test_types_wording.py`

**Interfaces:**
- Consumes: nothing.
- Produces, in `types.py`:
  - `Outcome(str, Enum)`: `CLEAR="clear"`, `FLAGGED="flagged"`, `NOT_CHECKED="not_checked"`
  - `LockKind(str, Enum)`: `INTERACTION="interaction"`, `ALLERGY="allergy"`, `QUOTE="quote"`
  - `Provenance(str, Enum)`: `MODEL_EXTRACTED`, `TEXT_SCAN`, `PROPOSAL`, `MODEL_TEXT` (values are the lowercase names)
  - `Reason(str, Enum)` (values are the lowercase names) and `REASON_OUTCOME: dict[Reason, Outcome]`:
    - clear: `NO_INTERACTION_LISTED`, `NO_ALLERGY_MATCH`, `NO_KNOWN_DRUG_ALLERGIES`, `QUOTE_MATCHES`
    - flagged: `INTERACTION_LISTED`, `ALLERGY_MATCH`, `QUOTE_NOT_IN_ENTRY`
    - not checked: `SOURCE_NOT_INSTALLED`, `SOURCE_ERROR`, `NAME_NOT_RECOGNISED`, `COMPARISON_NOT_RECOGNISED`, `DRUG_NOT_IN_SOURCE`, `PAIR_NOT_COVERED`, `PATIENT_LIST_UNRELIABLE`, `NOTHING_TO_COMPARE`, `NO_ALLERGY_INFORMATION`, `ALLERGEN_UNRESOLVED`, `CLASS_NOT_COVERED`, `ENTRY_NOT_FOUND`, `QUOTE_TOO_SHORT`, `RETRIEVAL_FAILED`, `TURNED_OFF`, `LOCK_FAILED`, `NOT_RUN`, `NO_VALID_RECEIPT`
  - `SourceInfo` (frozen): `id: str`, `version: str`, `licence: str`, `standing: str`, `attribution: Optional[str] = None`
  - `Receipt` (frozen): `source_id: str`, `source_version: str`, `subject: tuple[str, ...]`, `query: str`, `summary: str`, `digest: str`, `looked_up_at: datetime`. `subject` says what the lookup was about, so the assembler can refuse a receipt attached to the wrong thing: for an interaction or allergy receipt, the subject drug's ingredient keys, sorted; for a quote receipt, the entry id and `digest_of` the normalised quote. A validator rejects an empty `subject`.
  - `REASON_LOCK: dict[Reason, LockKind]` for the seven clear and flagged reasons: `NO_INTERACTION_LISTED`, `INTERACTION_LISTED` → `INTERACTION`; `NO_ALLERGY_MATCH`, `NO_KNOWN_DRUG_ALLERGIES`, `ALLERGY_MATCH` → `ALLERGY`; `QUOTE_MATCHES`, `QUOTE_NOT_IN_ENTRY` → `QUOTE`.
  - `Finding` (frozen): `other_item_id: Optional[str]`, `subject_name: str`, `other_name: str`, `severity: Optional[str]`, `source_id: str`
  - `LockResult` (frozen): `lock: LockKind`, `outcome: Outcome`, `reason: Reason`, `text: str`, `findings: list[Finding] = []`, `receipts: list[Receipt] = []`, `compared_item_ids: list[str] = []`, `unchecked_item_ids: list[str] = []`. A validator rejects `REASON_OUTCOME[reason] != outcome`, rejects `CLEAR`/`FLAGGED` with no receipt, rejects `NOT_CHECKED` with a receipt, and rejects a `CLEAR`/`FLAGGED` result whose `REASON_LOCK[reason]` is not its `lock`.
  - `digest_of(rows: Any) -> str`: sha256 hex of `json.dumps(rows, sort_keys=True, separators=(",", ":"), default=str)`
- Produces, in `wording.py`:
  - `REASON_TEXT: dict[Reason, str]`, `reason_text(reason: Reason, **params: str) -> str`
  - `not_checked(lock: LockKind, reason: Reason, *, unchecked_item_ids: Sequence[str] = (), **params: str) -> LockResult`. It supplies `kind=lock.value` to the template unless the caller passes `kind`. It raises `ValueError` for a reason whose outcome is not `NOT_CHECKED`.
  - `OUTCOME_LABEL = {CLEAR: "CLEAR", FLAGGED: "FLAGGED", NOT_CHECKED: "NOT CHECKED"}`
  - constants listed in Step 3.

- [ ] **Step 1: Create the branch and commit the docs**

```bash
git checkout -b feat/key-interlock
git add docs/superpowers/specs/2026-11-25-key-interlock-design.md docs/superpowers/plans/2026-11-30-key-interlock.md
git commit -m "docs: key interlock design and build plan"
```

- [ ] **Step 2: Write the failing tests** in `tests/interlock/test_types_wording.py`

```python
def test_every_reason_has_wording_and_one_outcome():
    assert set(REASON_TEXT) == set(Reason) == set(REASON_OUTCOME)

def test_wording_placeholders_are_only_the_allowed_ones():
    allowed = {"others", "allergens", "names", "pair", "entry_id", "entry_title", "kind"}
    for reason, template in REASON_TEXT.items():
        fields = {f for _, f, _, _ in string.Formatter().parse(template) if f}
        assert fields <= allowed, reason

def test_clear_without_receipt_is_rejected():
    with pytest.raises(ValidationError):
        LockResult(lock=LockKind.INTERACTION, outcome=Outcome.CLEAR,
                   reason=Reason.NO_INTERACTION_LISTED, text="x")

def test_reason_must_match_outcome():
    with pytest.raises(ValidationError):
        LockResult(lock=LockKind.ALLERGY, outcome=Outcome.CLEAR,
                   reason=Reason.SOURCE_ERROR, text="x", receipts=[_receipt()])

def test_not_checked_factory_uses_table_text_and_has_no_receipt():
    r = not_checked(LockKind.INTERACTION, Reason.PAIR_NOT_COVERED, pair="halcetin + prunavir")
    assert (r.outcome, r.receipts) == (Outcome.NOT_CHECKED, [])
    assert r.text == "the source does not cover the pair halcetin + prunavir"

def test_not_checked_factory_refuses_a_clear_reason():
    with pytest.raises(ValueError):
        not_checked(LockKind.QUOTE, Reason.QUOTE_MATCHES)

def test_results_and_receipts_are_frozen():
    with pytest.raises(ValidationError):
        _receipt().summary = "changed"

def test_a_clear_reason_must_belong_to_the_lock():
    with pytest.raises(ValidationError):
        LockResult(lock=LockKind.ALLERGY, outcome=Outcome.CLEAR,
                   reason=Reason.NO_INTERACTION_LISTED, text="x", receipts=[_receipt()])

def test_a_receipt_must_name_its_subject():
    with pytest.raises(ValidationError):
        Receipt(**(_receipt().model_dump() | {"subject": ()}))

def test_digest_ignores_key_order_and_is_sha256_hex():
    assert digest_of({"b": 1, "a": 2}) == digest_of({"a": 2, "b": 1})
    assert re.fullmatch(r"[0-9a-f]{64}", digest_of([]))
```

- [ ] **Step 3: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_types_wording.py`
Expected: collection error, `No module named 'app.interlock'`.

- [ ] **Step 4: Implement `types.py` and `wording.py`**

`REASON_TEXT`, exactly:

| Reason | Text |
|---|---|
| `NO_INTERACTION_LISTED` | `no interaction listed with {others}` |
| `INTERACTION_LISTED` | `interaction listed with {others}` |
| `NO_ALLERGY_MATCH` | `no match with the recorded allergies ({allergens})` |
| `NO_KNOWN_DRUG_ALLERGIES` | `the note states no known drug allergies` |
| `ALLERGY_MATCH` | `matches a recorded allergy ({allergens})` |
| `QUOTE_MATCHES` | `found word for word in entry {entry_id}` |
| `QUOTE_NOT_IN_ENTRY` | `a statement attributed to {entry_title} was not found in it` |
| `SOURCE_NOT_INSTALLED` | `no {kind} source installed` |
| `SOURCE_ERROR` | `the source could not be reached or returned an error` |
| `NAME_NOT_RECOGNISED` | `drug name not recognised` |
| `COMPARISON_NOT_RECOGNISED` | `a drug in the comparison list was not recognised` |
| `DRUG_NOT_IN_SOURCE` | `the source does not list {names}` |
| `PAIR_NOT_COVERED` | `the source does not cover the pair {pair}` |
| `PATIENT_LIST_UNRELIABLE` | `the patient's medication and allergy lists could not be extracted reliably` |
| `NOTHING_TO_COMPARE` | `no other drugs were found to compare against` |
| `NO_ALLERGY_INFORMATION` | `no allergy information was recorded` |
| `ALLERGEN_UNRESOLVED` | `a recorded allergy could not be matched to a drug or drug class` |
| `CLASS_NOT_COVERED` | `the source has no drug-class data for {names}` |
| `ENTRY_NOT_FOUND` | `the cited guideline entry was not found` |
| `QUOTE_TOO_SHORT` | `the quoted text is too short to check (under five words)` |
| `RETRIEVAL_FAILED` | `guideline retrieval failed` |
| `TURNED_OFF` | `turned off for this request` |
| `LOCK_FAILED` | `the check failed or timed out` |
| `NOT_RUN` | `the check did not run` |
| `NO_VALID_RECEIPT` | `no valid receipt for this check` |

Other constants, exactly:

```python
CHECKS_HEADING = "Checks: decided by lookups, not by the model"
OPINION_HEADING = "Model opinion: not verified by any source"
RELEASED_FOOTNOTE = "These lookups found nothing. That is all this means."
NOT_CHECKED_BY_THIS_SYSTEM = [
    "dose", "kidney or liver adjustment", "pregnancy", "duplicate therapy",
    "drug-condition contraindications", "cross-reactivity between drug classes",
]
INCOMPLETE_NOTE = "The model's output was cut short and repaired. It may be incomplete."
SCRIPTED_NOTE = "Scripted model output: this run replays a prepared script, not a live model."
SCAN_NOT_INSTALLED_NOTE = (
    "The text scan for drug names did not run: no drug-name list is installed. "
    "Drugs the model left out were not caught."
)
STEP_NOTE = {"completed": "ok", "failed": "failed", "timed_out": "timed out",
             "skipped": "skipped", "pending": "not run", "running": "not run"}
```

- [ ] **Step 5: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 6: Commit**

```bash
git add src/backend/app/interlock src/backend/tests/interlock
git commit -m "feat(interlock): lock types and fixed wording"
```

---

### Task 2: Source protocols, table-backed sources, fixture data

**Files:**
- Create: `app/interlock/sources.py`, `app/sources/__init__.py`, `app/sources/table.py`
- Create: `tests/interlock/fixtures/fixture_directory.json`, `tests/interlock/fixtures/fixture_interactions.json`, `tests/interlock/conftest.py`
- Test: `tests/interlock/test_table_sources.py`

**Interfaces:**
- Consumes: `SourceInfo` from Task 1.
- Produces, in `app/interlock/sources.py`:
  - `class SourceUnavailable(Exception)`
  - `ResolvedDrug` (frozen): `keys: tuple[str, ...]` (ingredient keys, sorted), `names: tuple[str, ...]` (same order). A validator rejects empty `keys` and `len(names) != len(keys)`: a resolved drug with nothing in it would let a lock clear without asking anything.
  - `ClassRef` (frozen): `id: str`, `name: str`
  - `InteractionRow` (frozen): `a: str`, `b: str`, `a_name: str`, `b_name: str`, `level: str`
  - `GuidelineEntry` (frozen): `id: str`, `title: str`, `source: str`, `text: str`, `url: Optional[str] = None`
  - `class DrugDirectory(Protocol)`: `info: SourceInfo`; `async def resolve(self, name: str) -> Optional[ResolvedDrug]` (None means not recognised); `async def resolve_class(self, name: str) -> list[ClassRef]`; `async def drug_classes(self, key: str) -> Optional[list[ClassRef]]` (None means the source has no class data for that ingredient; `[]` means it has data and lists none); `def known_names(self) -> list[str]`
  - `class InteractionSource(Protocol)`: `info: SourceInfo`; `def knows(self, key: str) -> bool`; `def covers(self, key_a: str, key_b: str) -> bool`; `def rows(self, key_a: str, key_b: str) -> list[InteractionRow]`; `def names(self) -> list[str]`
  - `class QuoteSource(Protocol)`: `info: SourceInfo`; `def get(self, entry_id: str) -> Optional[GuidelineEntry]`
  - Every method may raise `SourceUnavailable`.
- Produces, in `app/sources/table.py`: `TableInteractionSource(path: Path)`, `TableDrugDirectory(path: Path)`. Both raise `SourceUnavailable` from `__init__` on a missing key or wrong type in the file.
- Produces, in `conftest.py`: `FIXTURES: Path`, pytest fixtures `directory`, `interactions`.

- [ ] **Step 1: Write the fixture files** (names are invented; RxNorm's exact search returned nothing for each on 2026-11-30)

`fixture_directory.json`:

```json
{
  "info": {"id": "fixture-directory", "version": "1", "licence": "invented for tests",
           "standing": "test fixture: invented drugs, not reference data", "attribution": null},
  "ingredients": {"k1": "zorvane", "k2": "quellimab", "k3": "brantol", "k4": "mivarex",
                  "k5": "tessaline", "k6": "oduvir", "k7": "halcetin", "k8": "prunavir",
                  "k9": "calder sodium"},
  "names": {"zorvex": ["k1"], "duobrant": ["k3", "k4"], "tessaduo": ["k4", "k5"]},
  "class_names": {"vantamides": [{"id": "c1", "name": "Vantamides"}]},
  "class_data": {"k1": [], "k3": [], "k9": [],
                 "k4": [{"id": "c1", "name": "Vantamides"}],
                 "k5": [{"id": "c1", "name": "Vantamides"}]}
}
```

`fixture_interactions.json` (`k6` is absent on purpose; the `k4`+`k5` row has no home drug on purpose):

```json
{
  "info": {"id": "fixture-interactions", "version": "1", "licence": "invented for tests",
           "standing": "test fixture: invented drugs, not reference data", "attribution": null},
  "drugs": {"k1": {"name": "zorvane", "home": true}, "k2": {"name": "quellimab", "home": false},
            "k3": {"name": "brantol", "home": true}, "k4": {"name": "mivarex", "home": false},
            "k5": {"name": "tessaline", "home": false}, "k7": {"name": "halcetin", "home": false},
            "k8": {"name": "prunavir", "home": false}, "k9": {"name": "calder sodium", "home": true}},
  "rows": [
    {"a": "k1", "b": "k2", "a_name": "zorvane", "b_name": "quellimab", "level": "Major"},
    {"a": "k4", "b": "k5", "a_name": "mivarex", "b_name": "tessaline", "level": "Moderate"},
    {"a": "k1", "b": "k9", "a_name": "zorvane", "b_name": "calder sodium", "level": "Unknown"}
  ]
}
```

- [ ] **Step 2: Write the failing tests**

```python
def test_covers_needs_both_known_and_one_home(interactions):
    assert interactions.covers("k1", "k3") is True
    assert interactions.covers("k7", "k8") is False      # both known, neither home
    assert interactions.covers("k1", "k6") is False      # k6 not in the source
    assert interactions.knows("k6") is False

def test_rows_are_symmetric(interactions):
    assert [r.level for r in interactions.rows("k2", "k1")] == ["Major"]
    assert interactions.rows("k1", "k3") == []
    assert {"zorvane", "calder sodium"} <= set(interactions.names())

async def test_resolve_is_case_insensitive_and_trims(directory):
    assert (await directory.resolve("  Zorvane ")).keys == ("k1",)

async def test_brand_resolves_to_its_ingredient(directory):
    r = await directory.resolve("Zorvex")
    assert (r.keys, r.names) == (("k1",), ("zorvane",))

async def test_combination_resolves_to_every_ingredient(directory):   # Review Focus 1
    r = await directory.resolve("Duobrant")
    assert (r.keys, r.names) == (("k3", "k4"), ("brantol", "mivarex"))

async def test_unknown_name_is_none(directory):
    assert await directory.resolve("nembrocin") is None

async def test_class_data_distinguishes_none_listed_from_no_data(directory):
    assert await directory.drug_classes("k1") == []
    assert await directory.drug_classes("k2") is None
    assert [c.id for c in await directory.resolve_class("Vantamides")] == ["c1"]

def test_known_names_include_ingredients_and_brands(directory):
    assert {"zorvane", "calder sodium", "zorvex", "duobrant"} <= set(directory.known_names())

def test_malformed_table_is_unavailable(tmp_path):
    p = tmp_path / "bad.json"; p.write_text('{"drugs": 3}', encoding="utf-8")
    with pytest.raises(SourceUnavailable):
        TableInteractionSource(p)
```

- [ ] **Step 3: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_table_sources.py`
Expected: `No module named 'app.interlock.sources'`.

- [ ] **Step 4: Implement `sources.py`, `table.py` and the two conftest fixtures**

`covers(a, b)` is `knows(a) and knows(b) and (home[a] or home[b])`. `TableDrugDirectory.resolve` looks the casefolded, stripped name up in `names` first, then among the ingredient names.

- [ ] **Step 5: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 6: Commit**

```bash
git add src/backend/app/interlock/sources.py src/backend/app/sources src/backend/tests/interlock
git commit -m "feat(interlock): source protocols, table sources, invented-drug fixture"
```

---

### Task 3: Text scan

**Files:**
- Create: `app/interlock/scan.py`
- Test: `tests/interlock/test_scan.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `SCAN_STOPLIST: frozenset[str]`, initial content: `glucose, potassium, sodium, calcium, magnesium, iron, oxygen, water, urea, creatinine, cholesterol, albumin, lactate, bicarbonate, phosphate, chloride, ethanol, alcohol, caffeine, nicotine, air, today, thrive`
  - `ALLERGY_CLASS_ALIASES: dict[str, str]` = `{"sulfa": "Sulfonamides", "sulfa drugs": "Sulfonamides", "sulfonamide": "Sulfonamides", "sulfonamides": "Sulfonamides", "pcn": "Penicillins", "penicillin": "Penicillins", "penicillins": "Penicillins", "cephalosporin": "Cephalosporins", "cephalosporins": "Cephalosporins"}`
  - `class DrugNameScanner`: `__init__(self, names: Iterable[str], stoplist: Iterable[str] = SCAN_STOPLIST, min_length: int = 4)`; `names_in(self, text: str) -> list[str]` (distinct lowercase vocabulary names, in order of first appearance); `vocabulary_size: int`; `ignored: list[str]` (sorted stoplist entries that were in `names`)
  - `states_no_known_allergies(text: str) -> Optional[str]`: the matched phrase, or None
  - `is_no_allergy_placeholder(value: str) -> bool`
  - `allergy_context_names(text: str, scanner: DrugNameScanner, aliases: Mapping[str, str] = ALLERGY_CLASS_ALIASES) -> list[str]`
  - `SCAN_EVERYDAY_WORDS: frozenset[str]` = `air, today, thrive, water, lead` (added 2026-12-12, in Task 13's fix round). Always a subset of `SCAN_STOPLIST`. The stoplist exists so that a lab value is not read as a medication; that reason does not hold inside an allergy statement. So `names_in` ignores the whole stoplist, and `allergy_context_names` ignores only the everyday words: a stoplisted substance in the vocabulary (iron, albumin, thrombin and the like) is still found in allergy context. `ignored` is unchanged. The scanner hands `allergy_context_names` the table it needs through a public method, `allergy_table(aliases)`.

- [ ] **Step 1: Write the failing tests**

```python
NAMES = ["zorvane", "quellimab", "tessaline", "calder sodium", "calder", "iron", "tin"]

def test_finds_whole_words_in_any_case_next_to_punctuation():          # Review Focus 3
    s = DrugNameScanner(NAMES)
    assert s.names_in("Started ZORVANE, then (quellimab).") == ["zorvane", "quellimab"]

def test_does_not_match_inside_longer_words():                         # Review Focus 3
    s = DrugNameScanner(["iron", "zorvane"], stoplist=())
    assert s.names_in("environment prezorvane zorvanes iron7") == []

def test_hyphen_is_a_word_boundary():
    assert DrugNameScanner(NAMES).names_in("zorvane-induced rash") == ["zorvane"]

def test_multiword_name_is_a_phrase_and_longest_match_wins():
    assert DrugNameScanner(NAMES).names_in("on Calder  sodium\ndaily") == ["calder sodium"]

def test_stoplisted_and_short_names_are_ignored_and_reported():
    s = DrugNameScanner(NAMES)
    assert s.names_in("iron tin zorvane") == ["zorvane"]
    assert s.ignored == ["iron"]

def test_no_known_allergies_phrases():
    for t in ["NKDA", "No known drug allergies.", "Allergies: none", "Allergies: NKA",
              "denies any drug allergies", "no known allergies", "Allergies: none known.",
              "Allergies: NKDA. Presents with fatigue but no fever."]:
        assert states_no_known_allergies(t), t
    for t in ["allergic to zorvane", "no known history of asthma", "", "Allergies: nilotinib",
              "Allergies: nonetheless unclear", "Allergies: none except sulfa",
              "Allergies: no known penicillin allergy", "NKDA except codeine",
              "No known drug allergies other than quellimab", "NKDA but reports a rash with tessaline"]:
        assert states_no_known_allergies(t) is None, t

def test_placeholders():
    for v in ["NKDA", "none", "None known", "no known drug allergies", "n/a", " nil "]:
        assert is_no_allergy_placeholder(v), v
    assert not is_no_allergy_placeholder("zorvane")

def test_allergy_context_takes_names_from_sentences_about_allergy():
    text = "Takes zorvane daily. Allergic to quellimab and sulfa (rash). No tessaline."
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab", "sulfa"]

def test_negated_allergy_sentence_still_widens():                      # Review Focus 4
    assert allergy_context_names("No allergy to quellimab.", DrugNameScanner(NAMES)) == ["quellimab"]

def test_a_name_starting_inside_a_longer_match_is_still_found():
    s = DrugNameScanner(["calder sodium", "sodium brantate", "zorvane"], stoplist=())
    assert s.names_in("calder sodium brantate") == ["calder sodium", "sodium brantate"]

def test_allergy_list_under_a_header_is_allergy_context():
    text = "Allergies:\n- quellimab (rash)\n- sulfa\n\nMedications:\n- zorvane"
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab", "sulfa"]

def test_allergy_list_ends_at_the_next_section_header():
    text = "ALLERGIES:\nquellimab\nMedications:\nzorvane\ntessaline"
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab"]

def test_allergen_lines_with_their_own_colon_stay_in_the_list():
    text = "Allergies:\nQuellimab: anaphylaxis\nTessaline: rash\nPlan: start zorvane"
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab", "tessaline"]

def test_bulleted_lines_continue_an_allergy_line():
    text = "Allergies: quellimab\n- tessaline\nTakes zorvane daily."
    assert allergy_context_names(text, DrugNameScanner(NAMES)) == ["quellimab", "tessaline"]

def test_semicolons_and_numbered_items_stay_in_the_allergy_sentence():
    s = DrugNameScanner(NAMES)
    assert allergy_context_names("Allergies: quellimab (rash); sulfa (hives). Takes zorvane.", s) == ["quellimab", "sulfa"]
    assert allergy_context_names("Allergies: 1. quellimab 2. tessaline", s) == ["quellimab", "tessaline"]
```

- [ ] **Step 2: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_scan.py`
Expected: `No module named 'app.interlock.scan'`.

- [ ] **Step 3: Implement `scan.py`**

A word boundary is "not preceded or followed by a letter or digit". The vocabulary can reach about 20,000 names, so tokenise the text and look token n-grams up in a dict; do not build one large regex alternation. At each start position the longest name wins, and the scan then moves on by one token, not past the match, so a name that starts inside a longer match is still reported.

Allergy context is the union of two things. (a) Sentences: a sentence ends at a newline, or at a `.` that is followed by whitespace or the end of the text and does not directly follow a digit (so `1.` list numbers and decimals do not split). A `;` does not end a sentence. A sentence is about allergy when it contains `allerg` or `anaphyla`, case-insensitive. (b) Lists: a line containing an allergy header (`allerg`, then up to 40 characters that are not `:`, `.`, `;` or a newline, then `:`) opens a list. If nothing but whitespace follows the colon, every following line is allergy context. If text follows the colon, only following lines that start with a list marker (`-`, `*`, `•`, `1.`, `1)`) are. Either way the list ends at the first of: a blank line; a line that is only a label and a colon; a line that starts with one of `SECTION_LABELS` followed by a colon. `SECTION_LABELS` is a module constant (casefolded): medications, medication, meds, current medications, current meds, home medications, home meds, medication list, pmh, past medical history, medical history, history, hpi, history of present illness, social history, family history, surgical history, psh, vitals, vital signs, labs, laboratory, lab results, exam, physical exam, examination, assessment, plan, assessment and plan, impression, diagnosis, diagnoses, problem list, problems, chief complaint, cc, ros, review of systems, imaging, procedures, immunizations, vaccinations. A list that runs on into an unlabelled section over-reads it as allergies; that is the accepted direction, and the report shows the allergies as written.

`states_no_known_allergies` matches, case-insensitive: `\bNKDA\b`, `\bNKA\b`, `no known (drug |medication )?allergies`, `denies (any )?(drug |medication )?allergies`, `allergies:\s*(none( known)?|nil( known)?|no known|nka|nkda)` followed by optional whitespace and then `.`, `;`, `,`, a newline or the end of the text. That ending matters: without it "Allergies: nilotinib" reads as "nil" and "Allergies: no known penicillin allergy" reads as no allergies at all. For every pattern, if the rest of the same sentence after the match contains `except`, `other than`, `apart from`, `aside from`, `besides` or `but` as whole words, the function returns None ("NKDA except codeine" is not a statement of no known allergies).

- [ ] **Step 4: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: Commit**

```bash
git add src/backend/app/interlock/scan.py src/backend/tests/interlock/test_scan.py
git commit -m "feat(interlock): deterministic drug-name and allergy text scan"
```

---

### Task 4: The three locks

**Files:**
- Create: `app/interlock/locks.py`
- Modify: `tests/interlock/conftest.py` (add `NOW`, `checked`, `StubCorpus`, `FaultySource`), `tests/interlock/fixtures/fixture_directory.json` (the `tessaduo` combination)
- Test: `tests/interlock/test_interaction_lock.py`, `test_allergy_lock.py`, `test_quote_lock.py`

**Interfaces:**
- Consumes: Tasks 1 to 3.
- Produces, in `locks.py`:
  - `CheckedDrug` (frozen): `item_id: str`, `as_written: str`, `resolved: Optional[ResolvedDrug]`, `unresolved_reason: Optional[Reason]`. A validator requires exactly one of `resolved` and `unresolved_reason` to be set.
  - `Allergen` (frozen): `as_written: str`, `ingredient: Optional[ResolvedDrug]`, `classes: tuple[ClassRef, ...]`, `alias_used: Optional[str]`; property `resolved -> bool` (ingredient or classes present)
  - `AllergyRecord` (frozen): `allergens: tuple[Allergen, ...]`, `no_known_phrase: Optional[str]`, `reliable: bool`, `error: Optional[Reason] = None`
  - `PATIENT_NOTE_SOURCE = SourceInfo(id="patient-note", version="this request", licence="n/a", standing="the text submitted with this request, searched by code for a no-known-allergies statement")`
  - `async def resolve_drug(item_id: str, as_written: str, directory: Optional[DrugDirectory]) -> CheckedDrug`
  - `async def resolve_allergies(as_written: Sequence[str], no_known_phrase: Optional[str], reliable: bool, directory: Optional[DrugDirectory], aliases: Mapping[str, str] = ALLERGY_CLASS_ALIASES) -> AllergyRecord`
  - `def interaction_lock(subject: CheckedDrug, others: Sequence[CheckedDrug], source: Optional[InteractionSource], *, list_reliable: bool, enabled: bool, now: datetime) -> LockResult`
  - `async def allergy_lock(subject: CheckedDrug, record: AllergyRecord, directory: Optional[DrugDirectory], *, enabled: bool, now: datetime) -> LockResult`
  - `def normalise_quote(text: str) -> str`
  - `def quote_lock(cited_id: str, quoted_text: str, corpus: Optional[QuoteSource], *, unavailable: Optional[Reason], now: datetime) -> LockResult`
- Produces, in `conftest.py`: `NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)`; `async def checked(directory, item_id: str, name: str) -> CheckedDrug`; `StubCorpus` holding two entries, with `info.id == "fixture-corpus"`: `id="g1"`, `title="Fixture Guideline"`, `source="Fixture Society"`, `text="Target BP <130/80 for most adults. Use a thiazide — or an ACE inhibitor — first line."`; `id="g2"`, `title="Fixture Guideline Two"`, `source="Fixture Society"`, `text="Contraindicated in non-pregnant adults with untreated hypertension."`; and `id="g3"`, `title="Fixture Guideline Three"`, `source="Fixture Society"`, `text="Keep the dose below 7.5 mg in adults who can't tolerate more."`; `FaultySource(inner, error: Exception)`, a wrapper whose every method raises `error`.

- [ ] **Step 1: Write the failing tests**, one parametrised case per row. `others` items get ids `o1`, `o2`, in order. `S` is the fixture interaction source, `D` the fixture directory.

Interaction lock:

| Row | Subject | Others | Setup | Outcome, reason | Also assert |
|---|---|---|---|---|---|
| I1 | zorvane | brantol | | CLEAR, `NO_INTERACTION_LISTED` | one receipt, `source_id == "fixture-interactions"`, `source_version == "1"`, `looked_up_at == NOW`; `text == "no interaction listed with brantol"`; `compared_item_ids == ["o1"]` |
| I2 | zorvane | quellimab | | FLAGGED, `INTERACTION_LISTED` | `findings[0].other_name == "quellimab"`, `severity == "Major"`, `other_item_id == "o1"`; one receipt |
| I3 | mivarex | tessaline | | FLAGGED | a row flags although the pair is not covered |
| I4 | zorvane | quellimab, nembrocin | | FLAGGED | `unchecked_item_ids == ["o2"]` |
| I5 | zorvane | brantol, nembrocin | | NOT_CHECKED, `COMPARISON_NOT_RECOGNISED` | `unchecked_item_ids == ["o2"]`; `receipts == []` |
| I6 | nembrocin | brantol | | NOT_CHECKED, `NAME_NOT_RECOGNISED` | |
| I7 | zorvane | oduvir | | NOT_CHECKED, `DRUG_NOT_IN_SOURCE` | `text == "the source does not list oduvir"` |
| I8 | halcetin | prunavir | | NOT_CHECKED, `PAIR_NOT_COVERED` | `text == "the source does not cover the pair halcetin + prunavir"` |
| I9 | zorvane | (none) | | NOT_CHECKED, `NOTHING_TO_COMPARE` | |
| I10 | zorvane | brantol | `source=None` | NOT_CHECKED, `SOURCE_NOT_INSTALLED` | `text == "no interaction source installed"` |
| I11 | zorvane | brantol | `list_reliable=False` | NOT_CHECKED, `PATIENT_LIST_UNRELIABLE` | |
| I12 | zorvane | quellimab | `list_reliable=False` | FLAGGED | an unreliable list never hides a row |
| I13 | zorvane | quellimab | `enabled=False`, source is a spy | NOT_CHECKED, `TURNED_OFF` | the spy saw zero calls |
| I14 | Duobrant | tessaline | | FLAGGED | `findings[0].subject_name == "mivarex"` (Review Focus 1) |
| I15 | Zorvex | zorvane, brantol | | CLEAR | `compared_item_ids == ["o2"]`; with others = zorvane only: NOT_CHECKED, `NOTHING_TO_COMPARE` (Review Focus 2) |
| I16 | zorvane | brantol | `FaultySource(S, SourceUnavailable())`, then `FaultySource(S, ValueError())` | NOT_CHECKED, `SOURCE_ERROR` | no exception escapes |
| I17 | tessaline | Tessaduo | | FLAGGED | the combination shares tessaline with the subject, and its other ingredient is still compared: `findings[0].other_name == "mivarex"`; `compared_item_ids == ["o1"]` |
| I18 | mivarex | Duobrant | | CLEAR | the shared ingredient is set aside, brantol is still compared: `text == "no interaction listed with brantol"`; `compared_item_ids == ["o1"]` |
| I19 | Duobrant | Tessaduo | | FLAGGED | two combinations sharing mivarex: the mivarex–tessaline row is still found: `findings[0].subject_name == "mivarex"`, `findings[0].other_name == "tessaline"` |

Allergy lock (`rec(...)` means `await resolve_allergies([...], phrase, True, D)`):

| Row | Subject | Allergies as written; phrase | Outcome, reason | Also assert |
|---|---|---|---|---|
| A1 | zorvane | tessaline | CLEAR, `NO_ALLERGY_MATCH` | `text == "no match with the recorded allergies (tessaline)"`; receipt `source_id == "fixture-directory"` |
| A2 | tessaline | tessaline | FLAGGED, `ALLERGY_MATCH` | same ingredient; `text == "matches a recorded allergy (tessaline)"` |
| A3 | mivarex | tessaline | FLAGGED | shared class; `text == "matches a recorded allergy (tessaline, class Vantamides)"` |
| A4 | mivarex | vantamides | FLAGGED | class-level allergy; `text == "matches a recorded allergy (class Vantamides)"` |
| A5 | zorvane | vantamides | CLEAR | zorvane has class data and none matches |
| A6 | quellimab | vantamides | NOT_CHECKED, `CLASS_NOT_COVERED` | `text == "the source has no drug-class data for quellimab"` |
| A7 | quellimab | tessaline | CLEAR | ingredient-level allergy: ingredient identity is enough to clear |
| A8 | zorvane | shellfish | NOT_CHECKED, `ALLERGEN_UNRESOLVED` | |
| A9 | tessaline | shellfish, tessaline | FLAGGED | a match beats an unresolved allergen |
| A10 | zorvane | (none); phrase `"NKDA"` | CLEAR, `NO_KNOWN_DRUG_ALLERGIES` | receipt `source_id == "patient-note"` |
| A11 | zorvane | (none); no phrase | NOT_CHECKED, `NO_ALLERGY_INFORMATION` | |
| A12 | zorvane | tessaline; phrase `"NKDA"` | CLEAR, `NO_ALLERGY_MATCH` | a listed allergy beats the phrase (Review Focus 4) |
| A13 | zorvane | tessaline, `reliable=False` | NOT_CHECKED, `PATIENT_LIST_UNRELIABLE` | and with subject tessaline: FLAGGED |
| A14 | nembrocin | tessaline | NOT_CHECKED, `NAME_NOT_RECOGNISED` | |
| A15 | zorvane | tessaline, `directory=None` | NOT_CHECKED, `SOURCE_NOT_INSTALLED` | `text == "no allergy source installed"` |
| A16 | zorvane | tessaline, `FaultySource(D, SourceUnavailable())` | NOT_CHECKED, `SOURCE_ERROR` | |
| A17 | zorvane | tessaline, `enabled=False` | NOT_CHECKED, `TURNED_OFF` | |
| A18 | mivarex | `["vanta"]` with `aliases={"vanta": "Vantamides"}` | FLAGGED | receipt `query` contains `alias "vanta" -> Vantamides` |
| A19 | zorvane | `["NKDA", "none"]`; no phrase | NOT_CHECKED, `NO_ALLERGY_INFORMATION` | `record.allergens == ()`: a model-written placeholder never clears |

Quote lock (corpus is `StubCorpus`, `unavailable=None` unless stated):

| Row | Cited id | Quoted text | Outcome, reason |
|---|---|---|---|
| Q1 | g1 | `target bp <130/80 for most adults` | CLEAR, `QUOTE_MATCHES`; `text == "found word for word in entry g1"`; receipt `source_id == "fixture-corpus"` |
| Q2 | g1 | `Target  BP <130/80\nfor most adults.` | CLEAR |
| Q3 | g1 | `Use a thiazide - or an ACE inhibitor - first line.` | CLEAR (plain hyphens match the entry's dashes) |
| Q4 | g1 | `Target BP <130/80 for most adults.` | CLEAR (non-breaking space) |
| Q5 | g1 | `Target BP <140/90 for most adults.` | FLAGGED, `QUOTE_NOT_IN_ENTRY`; `text == "a statement attributed to Fixture Guideline was not found in it"`; one receipt |
| Q6 | g1 | `Target BP ... first line for most adults` | FLAGGED |
| Q7 | g1 | `Target BP <130/80` | NOT_CHECKED, `QUOTE_TOO_SHORT` |
| Q8 | nope | `Target BP <130/80 for most adults.` | NOT_CHECKED, `ENTRY_NOT_FOUND` |
| Q9 | g1 | any, `corpus=None`, `unavailable=Reason.RETRIEVAL_FAILED` | NOT_CHECKED, `RETRIEVAL_FAILED`; likewise `TURNED_OFF`; with `unavailable=None`: `SOURCE_NOT_INSTALLED` |
| Q10 | g1 | any, `FaultySource(corpus, SourceUnavailable())` | NOT_CHECKED, `SOURCE_ERROR` |
| Q11 | g1 | `arget BP <130/80 for most adults.` | FLAGGED (starts inside a word) |
| Q12 | g1 | `Target BP <130/80 for most adult` | FLAGGED (ends inside a word) |
| Q13 | g2 | `indicated in non-pregnant adults with untreated hypertension.` | FLAGGED (starts inside "Contraindicated": the opposite meaning) |
| Q14 | g2 | `pregnant adults with untreated hypertension.` | FLAGGED (starts after the hyphen of "non-pregnant") |
| Q15 | g2 | `Contraindicated in non-pregnant adults with untreated hypertension` | CLEAR (whole words; the closing full stop may be left off) |
| Q16 | g3 | `Keep the dose below 7` | FLAGGED (ends inside the number 7.5) |
| Q17 | g3 | `mg in adults who can` | FLAGGED (ends inside "can't") |
| Q18 | g3 | `Keep the dose below 7.5 mg in adults who can’t tolerate more` | CLEAR (typographic apostrophe in the quote, plain one in the entry) |

Three more tests:

- `test_receipt_is_only_built_in_locks` walks every `.py` under `app/` with `ast` and asserts that calls to the name `Receipt` occur only in `app/interlock/locks.py`.
- `test_interlock_package_stands_alone` walks every `.py` under `app/interlock/` with `ast` and asserts that every `app.` import starts with `app.interlock` and that no relative import reaches above the package (`level > 1`).
- `test_illegal_states_cannot_be_built`: `ResolvedDrug(keys=(), names=())` and `ResolvedDrug(keys=("k1",), names=())` raise `ValidationError`; so do a `CheckedDrug` with neither `resolved` nor `unresolved_reason`, and one with both.
- `test_resolve_drug_reasons`: `directory=None` gives `unresolved_reason == Reason.SOURCE_NOT_INSTALLED`; a `FaultySource` directory raising `SourceUnavailable` or `ValueError` gives `SOURCE_ERROR`; `"nembrocin"` gives `NAME_NOT_RECOGNISED`; `"Zorvex"` gives `resolved.keys == ("k1",)` and `unresolved_reason is None`. `as_written` is kept exactly as passed in.

- [ ] **Step 2: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_interaction_lock.py tests/interlock/test_allergy_lock.py tests/interlock/test_quote_lock.py`
Expected: `No module named 'app.interlock.locks'`.

- [ ] **Step 3: Implement `locks.py`**

`interaction_lock`, first matching rule wins:

1. `not enabled` → `TURNED_OFF`. 2. `source is None` → `SOURCE_NOT_INSTALLED`. 3. Subject unresolved → its `unresolved_reason`. When that reason is `SOURCE_NOT_INSTALLED` (no drug directory), pass `kind="drug-name"` so the text reads `no drug-name source installed`. The allergy lock does the same.
4. A drug is never compared with itself, but only the shared ingredient is set aside, never the whole item: for each resolved other, the keys to compare are its keys minus the subject's keys. An other with no keys left is the same drug and is dropped. An other with keys left stays (a combination product that contains the subject still has its other ingredients compared). If no others remain → `NOTHING_TO_COMPARE`.
5. For every remaining resolved other, and every (subject key, other key to compare) pair where the source knows both, collect `source.rows`. Any row → FLAGGED, one `Finding` per row; `unchecked_item_ids` lists the others that were unresolved, unknown to the source or not covered.
6. `not list_reliable` → `PATIENT_LIST_UNRELIABLE`. 7. Any other unresolved → `COMPARISON_NOT_RECOGNISED`. 8. Any key unknown to the source → `DRUG_NOT_IN_SOURCE` (`names` = the directory's names for them, joined with `, `). 9. Any pair not covered → `PAIR_NOT_COVERED` (`pair` = `"<subject name> + <other name>"` for the first such pair).
10. Otherwise CLEAR. `others` in the text is the directory names of the ingredients that were compared, joined with `, `.

A CLEAR or FLAGGED result carries exactly one receipt: `subject` is the subject's keys, `query` names every key pair asked, `summary` is the result text, `digest` is `digest_of` the pairs and rows. Allergy receipts, including the patient-note one, carry the subject's keys as `subject` too.

`allergy_lock`, first matching rule wins:

1. `not enabled` → `TURNED_OFF`. 2. `directory is None` → `SOURCE_NOT_INSTALLED`. 3. `record.error` → that reason. 4. Subject unresolved → its reason.
5. Match → FLAGGED. A match is: an ingredient key shared with an allergen; or a class id shared between the subject's `drug_classes` and a class-level allergen; or a class id shared between the subject's `drug_classes` and the `drug_classes` of an ingredient-level allergen. A `drug_classes` answer of None counts as no classes here. In the text, an allergen is written as its directory ingredient name (`tessaline`), as `<ingredient name>, class <class name>` when it matched through a shared class, or as `class <class name>` when the allergy itself is a class. Several are joined with `; `. The CLEAR text lists every recorded allergen the same way.
6. `not record.reliable` → `PATIENT_LIST_UNRELIABLE`.
7. No allergens: `no_known_phrase` set → CLEAR `NO_KNOWN_DRUG_ALLERGIES` with a receipt from `PATIENT_NOTE_SOURCE` whose digest is of the phrase; otherwise `NO_ALLERGY_INFORMATION`.
8. Any allergen unresolved → `ALLERGEN_UNRESOLVED`. 9. Any class-level allergen while `drug_classes` is None for any subject key → `CLASS_NOT_COVERED`.
10. Otherwise CLEAR `NO_ALLERGY_MATCH`.

`resolve_allergies` drops entries for which `is_no_allergy_placeholder` is true, then for each remaining entry tries, in order: the alias table (then `resolve_class` on the alias target), `directory.resolve`, `directory.resolve_class`. A directory error sets `error=Reason.SOURCE_ERROR`; `directory is None` sets `error=Reason.SOURCE_NOT_INSTALLED`.

`normalise_quote`: map `‘ ’` to `'`, `“ ”` to `"`, `– —` to `-`; collapse all whitespace runs (including ` `) to one space; strip; casefold. Nothing else. `quote_lock`, first matching rule wins: `unavailable` set → that reason, whether or not a corpus was passed; corpus None → `SOURCE_NOT_INSTALLED`; fewer than five whitespace-separated tokens → `QUOTE_TOO_SHORT`; entry missing → `ENTRY_NOT_FOUND`; the normalised quote occurs in the normalised entry text on whole-word boundaries → CLEAR; otherwise FLAGGED. Whole-word boundaries are judged on whitespace-separated tokens: for some occurrence, the part of the entry's token before the match start is empty or consists only of opening characters `( [ " '`, and the part of the entry's token after the match end is empty or consists only of closing characters `. , ; : ! ? ) ] " '`. Punctuation inside a token is not a boundary: a quote may not end at the `7` of `7.5` or at the `can` of `can't`. A plain substring test is not enough either: it would find "indicated in ..." inside "Contraindicated in ...". Both CLEAR and FLAGGED carry one receipt whose digest is of the entry text and whose `subject` is `(entry.id, digest_of(normalise_quote(quoted_text)))`.

Each lock body sits inside `try/except Exception` that returns `not_checked(lock, Reason.SOURCE_ERROR)`.

- [ ] **Step 4: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: Commit**

```bash
git add src/backend/app/interlock/locks.py src/backend/tests/interlock
git commit -m "feat(interlock): interaction, allergy and quote locks"
```

---

### Task 5: RxNav drug directory

**Files:**
- Create: `app/sources/rxnav.py`
- Modify: `app/config.py` (add `source_timeout_seconds: float = 10.0`)
- Test: `tests/interlock/test_rxnav_directory.py`

**Interfaces:**
- Consumes: `DrugDirectory` protocol types, `SourceUnavailable`, `SourceInfo`.
- Produces:
  - `NLM_ATTRIBUTION = "This product uses publicly available data from the U.S. National Library of Medicine (NLM), National Institutes of Health, Department of Health and Human Services; NLM is not responsible for the product and does not endorse or recommend this or any other product."`
  - `class RxNavDirectory` implementing `DrugDirectory`: `__init__(self, cache_dir: Path, *, client: Optional[httpx.AsyncClient] = None, base_url: str = settings.rxnorm_base_url, timeout: float = settings.source_timeout_seconds, offline: bool = False, min_interval: float = 0.06)`
  - `async def atc_letters(self, name: str) -> set[str]` (used by Task 13)
  - `async def fetch_version(self) -> str` and `async def fetch_names(self) -> list[str]` (used by Task 13). `fetch_names` returns the ingredient names (`tty` `IN`) and brand names (`tty` `BN`) of four or more characters, and leaves out an entry with any other `tty`. Four is the scanner's own `min_length`. There is no stricter rule for brands (amended twice on 2026-12-12 in Task 13's fix rounds: a five-character brand rule was first enforced and then withdrawn, because it took 41 real four-letter brands such as Tums, Soma, Qvar and Breo out of the scan, the spec asks for "RxNorm ingredient and brand names" with no such cutoff, and the scan audit found none of them in the guideline texts; a four-letter brand that proves to be an everyday word goes on `SCAN_STOPLIST` by name).
  - `info`: `id="rxnav"`, `version` read from `cache_dir/meta.json` key `rxnorm_version` or `"not set up"`, `licence="public (NLM terms of service)"`, `standing="public reference data from the U.S. National Library of Medicine, read through its API; not clinically certified for this use"`, `attribution=NLM_ATTRIBUTION`
  - `known_names()` reads `cache_dir/names.json` (a JSON list); `[]` when absent.

Endpoints, verified live on 2026-11-30 (RxNorm release `02-Nov-2026`):

| Call | Request | Read from the answer |
|---|---|---|
| name to concept | `GET /rxcui.json?name=<n>&search=2` | `idGroup.rxnormId[0]`; `idGroup` present with no `rxnormId` means not recognised |
| concept to ingredients | `GET /rxcui/<rxcui>/related.json?tty=IN` | `relatedGroup.conceptGroup[].conceptProperties[].{rxcui,name}`; an ingredient returns itself; a brand may return several |
| class by name | `GET /rxclass/class/byName.json?className=<n>` | `rxclassMinConceptList.rxclassMinConcept[]`, keep `classType == "CHEM"` |
| classes of an ingredient | `GET /rxclass/class/byRxcui.json?rxcui=<k>&relaSource=MEDRT&relas=ci_chemclass` and the same with `relaSource=DAILYMED&relas=has_chemical_structure` | `rxclassDrugInfoList.rxclassDrugInfo[].rxclassMinConceptItem.{classId,className}`; union by id; both empty means None |
| ATC letters | `GET /rxclass/class/byDrugName.json?drugName=<n>&relaSource=ATC` | first letter of each `classId` |
| version | `GET /version.json` | `version` |
| name list | `GET /allconcepts.json?tty=IN+BN` | `minConceptGroup.minConcept[].{name,tty}` |

An answer of `{}` (HTTP 200) from an `rxclass` call means "nothing listed" and is valid.

- [ ] **Step 1: Write the failing tests** with `httpx.MockTransport`. A helper `handler(routes: dict[str, httpx.Response | Exception])` matches on a substring of the URL and records every requested URL in `handler.seen`.

```python
async def test_brand_resolves_through_related_ingredients(tmp_path):
    d = _directory(tmp_path, {"rxcui.json": _json({"idGroup": {"rxnormId": ["202421"]}}),
                              "related.json": _json(_related([("11289", "warfarin")]))})
    r = await d.resolve("Coumadin")
    assert (r.keys, r.names) == (("11289",), ("warfarin",))
    assert all("search=2" in u for u in d_seen(d) if "rxcui.json" in u)

async def test_combination_brand_gives_every_ingredient(tmp_path): ...   # Bactrim -> ("10180","10829")

async def test_unrecognised_name_is_none_and_is_cached(tmp_path):
    d, h = _directory_and_handler(tmp_path, {"rxcui.json": _json({"idGroup": {}})})
    assert await d.resolve("metropolol") is None
    assert await d.resolve("metropolol") is None
    assert len(h.seen) == 1

@pytest.mark.parametrize("fault", [httpx.ConnectError("x"), httpx.ReadTimeout("x"),
                                   httpx.Response(404), httpx.Response(429), httpx.Response(500),
                                   httpx.Response(200, text="<html>"), _json({"unexpected": 1})])
async def test_every_fault_is_unavailable_and_is_never_cached(tmp_path, fault):   # Review Focus 5
    d, h = _directory_and_handler(tmp_path, {"rxcui.json": fault})
    with pytest.raises(SourceUnavailable):
        await d.resolve("warfarin")
    h.routes = {"rxcui.json": _json({"idGroup": {"rxnormId": ["11289"]}}),
                "related.json": _json(_related([("11289", "warfarin")]))}
    assert (await d.resolve("warfarin")).keys == ("11289",)

async def test_never_uses_approximate_matching(tmp_path): ...   # no seen URL contains "approximateTerm"

async def test_drug_classes_merges_both_relations_and_none_means_no_data(tmp_path): ...
    # MEDRT -> Penicillins D010406, DAILYMED -> Penicillins D010406  => one ClassRef
    # both answers {}                                             => None

async def test_resolve_class_keeps_only_chem_classes(tmp_path): ...

async def test_offline_serves_cache_and_never_calls_out(tmp_path):
    # warm the cache with one instance, then offline=True on a new instance and a handler that raises
    # a cached name resolves; an uncached name raises SourceUnavailable; handler.seen stays empty

def test_attribution_and_version(tmp_path):
    (tmp_path / "meta.json").write_text('{"rxnorm_version": "02-Nov-2026"}', encoding="utf-8")
    d = RxNavDirectory(tmp_path, offline=True)
    assert d.info.version == "02-Nov-2026" and d.info.attribution == NLM_ATTRIBUTION
```

- [ ] **Step 2: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_rxnav_directory.py`
Expected: `No module named 'app.sources.rxnav'`.

- [ ] **Step 3: Implement `RxNavDirectory`**

One private `_get(path, params) -> dict` does all requests: read `cache_dir/<sha256 of path + sorted params>.json` first; if `offline` and missing, raise `SourceUnavailable`; otherwise wait so calls are at least `min_interval` apart, request, and raise `SourceUnavailable` on any `httpx` error, non-200 status, non-JSON body or non-dict JSON. Each caller checks its own expected top-level key and raises `SourceUnavailable` if a non-empty answer lacks it. Write the cache file only after that check passes, through a temporary file and `os.replace`.

- [ ] **Step 4: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: Commit**

```bash
git add src/backend/app/sources/rxnav.py src/backend/app/config.py src/backend/tests/interlock/test_rxnav_directory.py
git commit -m "feat(sources): RxNav drug directory with a safe disk cache"
```

---

### Task 6: Guideline corpus, retrieval ids, source registry

**Files:**
- Create: `app/sources/guidelines.py`, `app/sources/registry.py`
- Modify: `app/models/schemas.py` (`GuidelineExcerpt` gains `guideline_id: Optional[str] = None`), `app/tools/guideline_retrieval.py`, `app/config.py`
- Modify: `tests/interlock/conftest.py` (add fixtures `corpus`, `sources`)
- Test: `tests/interlock/test_corpus_registry.py`

**Interfaces:**
- Consumes: Tasks 2, 3, 5.
- Produces:
  - `CORPUS_PATH = Path(__file__).parent.parent / "data" / "clinical_guidelines.json"` and `GuidelineCorpus(path: Path = CORPUS_PATH)` implementing `QuoteSource`, plus `entries() -> list[GuidelineEntry]`. Define the path here; importing it from `app/tools/` would create an import cycle once `schemas.py` imports `Outage` in Task 14. `info`: `id="demo-guideline-corpus"`, `version` = first 12 hex chars of the file's sha256, `licence="written for this project"`, `standing="demo corpus: summaries written for this project, not the guidelines themselves"`.
  - `app/tools/guideline_retrieval.py`: module function `excerpts_from_query_result(results: dict) -> list[GuidelineExcerpt]`, used by `run`, which copies `metadata["guideline_id"]` into `guideline_id`.
  - `registry.py`: `class Outage(str, Enum)`: `NAMES="names"`, `INTERACTIONS="interactions"`, `GUIDELINES="guidelines"`; `@dataclass(frozen=True) class SourceSet`: `directory: Optional[DrugDirectory]`, `interactions: Optional[InteractionSource]`, `corpus: Optional[QuoteSource]`, `scanner: DrugNameScanner`, method `infos() -> list[SourceInfo]` (installed sources plus `PATIENT_NOTE_SOURCE`); `load_sources(data_dir: Optional[Path] = None, *, offline: Optional[bool] = None) -> SourceSet`; `with_outage(sources: SourceSet, outage: Optional[Outage]) -> SourceSet`.
  - `config.py`: `sources_dir: str = "./data/sources"`, `sources_offline: bool = False`, `demo_mode: bool = False`.
  - conftest: `corpus` (the `StubCorpus`), `sources` (a `SourceSet` of the fixture directory, fixture interactions, `StubCorpus`, and a scanner over `directory.known_names()` plus `interactions.names()`).

`load_sources` rules: `interactions` is `TableInteractionSource(data_dir/"ddinter"/"index.json")` when that file exists, else None (a file that fails to load also gives None). `directory` is None when `offline` and `data_dir/"rxnav"/"meta.json"` does not exist, else `RxNavDirectory(data_dir/"rxnav", offline=offline)`. `corpus` is `GuidelineCorpus()`. The scanner's vocabulary is the directory's known names plus the interaction source's names. `with_outage` replaces the chosen source with a wrapper that keeps `info` and raises `SourceUnavailable("simulated outage")` from every method.

- [ ] **Step 1: Write the failing tests**

```python
def test_corpus_reads_the_bundled_entries():
    c = GuidelineCorpus()
    assert len(c.entries()) == 62
    assert c.get("cardio-001").title == "AHA/ACC Hypertension Guidelines (2017)"
    assert c.get("nope") is None
    assert "summaries written for this project" in c.info.standing

def test_excerpts_carry_the_guideline_id():
    results = {"documents": [["text a"]], "distances": [[0.25]],
               "metadatas": [[{"title": "T", "source": "S", "url": "", "guideline_id": "cardio-001"}]]}
    assert excerpts_from_query_result(results)[0].guideline_id == "cardio-001"

def test_nothing_installed(tmp_path):
    s = load_sources(tmp_path, offline=True)
    assert (s.interactions, s.directory) == (None, None)
    assert s.scanner.vocabulary_size == 0 and s.corpus is not None

def test_installed_table_is_loaded(tmp_path):
    (tmp_path / "ddinter").mkdir()
    shutil.copy(FIXTURES / "fixture_interactions.json", tmp_path / "ddinter" / "index.json")
    assert load_sources(tmp_path, offline=True).interactions.knows("k1")

@pytest.mark.parametrize("outage", list(Outage))
async def test_outage_makes_that_source_unavailable_and_leaves_the_rest(sources, outage):
    broken = with_outage(sources, outage)
    calls = {Outage.NAMES: lambda: broken.directory.resolve("zorvane"),
             Outage.INTERACTIONS: lambda: broken.interactions.rows("k1", "k2"),
             Outage.GUIDELINES: lambda: broken.corpus.get("g1")}
    with pytest.raises(SourceUnavailable):
        result = calls[outage]()
        if inspect.isawaitable(result):
            await result
    assert broken.infos() == sources.infos()
```

- [ ] **Step 2: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_corpus_registry.py`
Expected: `No module named 'app.sources.guidelines'`.

- [ ] **Step 3: Implement the corpus, the retrieval helper, the registry and the settings**

- [ ] **Step 4: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: Commit**

```bash
git add src/backend/app/sources src/backend/app/models/schemas.py src/backend/app/tools/guideline_retrieval.py src/backend/app/config.py src/backend/tests/interlock
git commit -m "feat(sources): guideline corpus as a quote source, source registry"
```

---

### Task 7: Model-facing types, call metadata, scripted model, parser signal

**Files:**
- Modify: `app/models/schemas.py`, `app/services/medgemma.py`, `app/tools/patient_parser.py`, `app/tools/clinical_reasoning.py`, `app/agent/orchestrator.py:256-263`
- Create: `app/services/scripted.py`
- Modify: `tests/test_medgemma_service.py`
- Test: `tests/interlock/test_model_types.py`, `tests/interlock/test_scripted_model.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces, in `schemas.py`:
  - `MedicationIntent(str, Enum)`: `START="start"`, `CONTINUE="continue"`, `CHANGE="change"`, `STOP="stop"`
  - `MedicationProposal`: `drug_name: str`, `intent: MedicationIntent`, `dose_text: Optional[str] = None`, `rationale: str = ""`. A `mode="before"` validator on `intent` lowercases and strips; any value that is not `start`, `continue`, `change` or `stop` becomes `START`.
  - `QuoteProposal`: `guideline_id: str`, `quoted_text: str`
  - `PossibleGap`: `gap_type: ConflictType`, `severity: Severity` (both lowercased before validation, as `ClinicalConflict` does today), `patient_data: str = ""`, `description: str = ""`, `suggested_resolution: Optional[str] = None`, `quote: Optional[QuoteProposal] = None`
  - `GapDetectionResult`: `gaps: List[PossibleGap] = []`, `summary: str = ""`
  - `SynthesisOpinion`: `patient_summary: str`, `differential_diagnosis: List[DiagnosisCandidate] = []`, `suggested_next_steps: List[RecommendedAction] = []`, `guideline_recommendations: List[str] = []`, `medication_proposals: List[MedicationProposal] = []`, `quotes: List[QuoteProposal] = []`
  - `ClinicalReasoningResult` gains `medication_proposals: List[MedicationProposal] = []`
  - `AgentState` gains `patient_list_reliable: bool = True`; `AgentStep` gains `timed_out: bool = False` (set by `_run_step` on timeout)
- Produces, in `medgemma.py`:
  - `@dataclass(frozen=True) class StructuredResult(Generic[T])`: `value: T`, `repaired: bool`, `finish_reason: Optional[str]`, `scripted: bool = False`; property `may_be_incomplete` = `repaired or finish_reason == "length"`
  - `async def generate_structured_detailed(self, prompt, response_model, system_prompt=None, max_tokens=0, temperature=0.2) -> StructuredResult[T]`. It sets `self._current_response_model = response_model.__name__` before generating.
  - `generate_structured` keeps its signature and returns `(await self.generate_structured_detailed(...)).value`.
- Produces, in `scripted.py`: `class ScriptedMedGemma(MedGemmaService)`: `__init__(self, responses: Mapping[str, Any])`. A value keyed by response-model name is a raw string (returned as the model's text), `{"raise": "<message>"}` (raises `RuntimeError(message)`) or `{"sleep": <seconds>, "then": "<raw string>"}`. A missing key raises `ValueError("no scripted response for <name>")`. Attributes: `is_scripted = True` (class attribute), `response_models: list[type[BaseModel]]`, `prompts: list[tuple[str, str]]` (response-model name; the system prompt, a blank line, then the full user prompt). `check_readiness()` returns True. Results have `scripted=True`.
- Produces, in `patient_parser.py`: `ParsedPatient`: `profile: PatientProfile`, `structured: bool`, `may_be_incomplete: bool`. `PatientParserTool(medgemma: Optional[MedGemmaService] = None)`; `run(patient_text) -> ParsedPatient`.
- Produces, in `clinical_reasoning.py`: `ClinicalReasoningTool(medgemma: Optional[MedGemmaService] = None)`; `run(profile) -> ClinicalReasoningResult` unchanged; new `run_detailed(profile) -> StructuredResult[ClinicalReasoningResult]`. `REASONING_PROMPT` keeps its format keys (`tracks/arbitrated/specialists.py` formats it).

- [ ] **Step 1: Write the failing tests**

```python
def test_status_fields_a_model_adds_are_dropped():
    o = SynthesisOpinion.model_validate({
        "patient_summary": "x", "status": "released", "receipt": {"source_id": "made-up"},
        "medication_proposals": [{"drug_name": "zorvane", "intent": "start",
                                  "released": True, "status": "clear"}]})
    dumped = json.dumps(o.model_dump(mode="json"))
    assert "released" not in dumped and "receipt" not in dumped and "made-up" not in dumped

@pytest.mark.parametrize("raw,expected", [("START", "start"), (" Stop ", "stop"), ("continue", "continue"),
                                          ("discontinue", "start"), ("hold", "start"), ("", "start")])
def test_only_an_exact_stop_escapes_the_locks(raw, expected):
    assert MedicationProposal(drug_name="x", intent=raw).intent.value == expected

async def test_detailed_result_reports_repair():          # in tests/test_medgemma_service.py
    svc = _service_with(_FakeResponse(content='{"patient_summary": "abc"', finish_reason="length"))
    r = await svc.generate_structured_detailed("p", _Summary)
    assert (r.value.patient_summary, r.repaired, r.may_be_incomplete) == ("abc", True, True)

async def test_scripted_model_goes_through_the_real_parser():
    m = ScriptedMedGemma({"SynthesisOpinion": '{"patient_summary": "cut'})
    r = await m.generate_structured_detailed("p", SynthesisOpinion)
    assert (r.value.patient_summary, r.repaired, r.scripted) == ("cut", True, True)
    assert m.response_models == [SynthesisOpinion]

async def test_scripted_model_can_fail_and_reports_missing_scripts():
    with pytest.raises(RuntimeError, match="boom"):
        await ScriptedMedGemma({"PatientProfile": {"raise": "boom"}}).generate_structured_detailed("p", PatientProfile)
    with pytest.raises(ValueError, match="no scripted response for PatientProfile"):
        await ScriptedMedGemma({}).generate_structured_detailed("p", PatientProfile)

async def test_parser_fallback_is_an_explicit_signal():
    parsed = await PatientParserTool(ScriptedMedGemma({"PatientProfile": "not json"})).run("a long enough note")
    assert parsed.structured is False
    ok = await PatientParserTool(ScriptedMedGemma({"PatientProfile": '{"chief_complaint": "x"}'})).run("note")
    assert ok.structured is True

async def test_reasoning_prompt_does_not_invent_nkda():
    m = ScriptedMedGemma({"ClinicalReasoningResult": "{}"})
    await ClinicalReasoningTool(m).run(PatientProfile(chief_complaint="x"))
    assert "NKDA" not in m.prompts[0][1] and "None recorded" in m.prompts[0][1]
    assert "medication_proposals" in m.prompts[0][1]
```

In `tests/test_medgemma_service.py` replace the `CDSReport` import with a local `class _Summary(BaseModel): patient_summary: str` and use it in the two existing structured tests. Their assertions do not change.

- [ ] **Step 2: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_model_types.py tests/interlock/test_scripted_model.py tests/test_medgemma_service.py`
Expected: import errors for `SynthesisOpinion` and `app.services.scripted`.

- [ ] **Step 3: Implement**

`REASONING_PROMPT` gains a fifth item: "5. medication_proposals: one entry for every drug you suggest starting, continuing, changing or stopping. Put only the drug's name in drug_name. Put the dose in dose_text." The allergies fallback text changes from `"NKDA"` to `"None recorded"`. `Orchestrator._step_parse` stores `parsed.profile` and sets `state.patient_list_reliable = parsed.structured`. `ScriptedMedGemma` overrides `generate()` and reads `self._current_response_model`.

- [ ] **Step 4: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: Commit**

```bash
git add src/backend/app src/backend/tests
git commit -m "feat: opinion-only model types, per-call metadata, scripted model, parser signal"
```

---

### Task 8: Report types, the lock pass, the assembler

**Files:**
- Create: `app/models/report.py`, `app/agent/checks.py`, `app/agent/assembler.py`
- Test: `tests/interlock/test_checks.py`, `tests/interlock/test_assembler.py`

**Interfaces:**
- Consumes: Tasks 1 to 7; `sources` fixture; `NOW`.
- Produces, in `report.py` (plain Pydantic models; never a `response_model`):
  - `ItemGroup(str, Enum)`: `PROPOSAL="proposal"`, `CURRENT_MEDICATION="current_medication"`, `MENTION="mention"`
  - `ItemStatus(str, Enum)`: `RELEASED="released"`, `HELD="held"`
  - `ItemChecks`: `item_id: str`, `group: ItemGroup`, `as_written: str`, `intent: Optional[MedicationIntent]`, `keys: list[str]` (the resolved ingredient keys, sorted; empty when unresolved), `normalised_names: list[str]`, `provenance: list[Provenance]`, `results: list[LockResult]`
  - `QuoteCheck`: `quote_id: str`, `origin: Literal["synthesis", "gap"]`, `cited_id_as_written: str`, `entry_title: Optional[str]`, `quoted_text: Optional[str]`, `check: LockResult`
  - `CheckOutcome`: `items: list[ItemChecks]`, `quotes: list[QuoteCheck]`, `allergies_as_written: list[str]`, `no_known_allergies_phrase: Optional[str]`, `scan_vocabulary_size: int`, `scan_ignores: list[str]`
  - `CheckedItem`: the fields of `ItemChecks` with `results` renamed `checks`, plus `status: ItemStatus`
  - `ChecksSection`: `heading: str`, `held: list[CheckedItem]`, `released: list[CheckedItem]`, `current_medications: list[CheckedItem]`, `mentions: list[CheckedItem]`, `released_footnote: str`, `not_checked_by_this_system: list[str]`, `allergies_as_written: list[str]`, `scan_ignores: list[str]`, `scan_note: Optional[str]`
  - `OpinionSection`: `heading: str`, `origin: Literal["synthesis", "reasoning"]`, `may_be_incomplete: bool`, `incomplete_note: Optional[str]`, `patient_summary: str`, `differential_diagnosis: list[DiagnosisCandidate]`, `suggested_next_steps: list[RecommendedAction]`, `guideline_recommendations: list[str]`, `medication_proposals: list[MedicationProposal]`, `possible_gaps: list[PossibleGap]`, `quotes: list[QuoteProposal]`
  - `PipelineLine`: `step_id: str`, `status: AgentStepStatus`, `note: str`
  - `InterlockedReport`: `checks: ChecksSection`, `quotes: list[QuoteCheck]`, `opinion: OpinionSection`, `sources: list[SourceInfo]`, `pipeline: list[PipelineLine]`, `scripted_note: Optional[str]`, `generated_at: datetime`
- Produces, in `checks.py`:
  - `CheckRequest`: `patient_text: str`, `extracted_medications: list[str]`, `extracted_allergies: list[str]`, `list_reliable: bool`, `proposals: list[MedicationProposal]`, `model_text: str`, `quotes: list[tuple[Literal["synthesis", "gap"], QuoteProposal]]`, `drug_check_enabled: bool`, `guidelines_enabled: bool`, `retrieval_ok: bool`
  - `async def run_checks(request: CheckRequest, sources: SourceSet, *, now: datetime) -> CheckOutcome`. Never raises.
  - `def render_checks_for_model(outcome: Optional[CheckOutcome]) -> str`
- Produces, in `assembler.py`:
  - `OpinionInput`: the fields of `OpinionSection` without `heading` and `incomplete_note`
  - `opinion_from_synthesis(s: SynthesisOpinion, gaps: Sequence[PossibleGap], may_be_incomplete: bool) -> OpinionInput`
  - `opinion_from_reasoning(r: ClinicalReasoningResult, profile: PatientProfile, gaps: Sequence[PossibleGap], may_be_incomplete: bool) -> OpinionInput` (`patient_summary` = `profile.chief_complaint`; `suggested_next_steps` = `r.recommended_workup`; no quotes)
  - `collect_model_text(opinion: OpinionInput) -> str` (every string value under `opinion.model_dump()`, joined with newlines)
  - `assemble_report(*, opinion: OpinionInput, outcome: Optional[CheckOutcome], failure: Optional[Reason], fallback_current: Sequence[str], sources: Sequence[SourceInfo], steps: Sequence[AgentStep], scripted: bool, run_started: datetime, now: datetime) -> InterlockedReport`. Pure: no I/O, no awaits.

- [ ] **Step 1: Write the failing tests**

`test_checks.py` (a helper `req(**over)` builds a `CheckRequest` with `patient_text="On zorvane and Calder Sodium. NKDA."`, `extracted_medications=["zorvane"]`, `extracted_allergies=[]`, `list_reliable=True`, `proposals=[start brantol]`, `model_text=""`, `quotes=[]`, all three flags True):

```python
async def test_scan_adds_a_medication_the_model_left_out(sources):
    out = await run_checks(req(), sources, now=NOW)
    current = {i.as_written.lower(): i for i in out.items if i.group is ItemGroup.CURRENT_MEDICATION}
    assert set(current) == {"zorvane", "calder sodium"}
    assert current["calder sodium"].provenance == [Provenance.TEXT_SCAN]
    assert set(current["zorvane"].provenance) == {Provenance.MODEL_EXTRACTED, Provenance.TEXT_SCAN}
    assert _result(current["zorvane"], LockKind.INTERACTION).outcome is Outcome.FLAGGED

async def test_a_clean_proposal_gets_two_clear_results_with_receipts(sources):
    out = await run_checks(req(), sources, now=NOW)
    brantol = _item(out, "brantol")
    assert [r.outcome for r in brantol.results] == [Outcome.CLEAR, Outcome.CLEAR]
    assert _result(brantol, LockKind.ALLERGY).reason is Reason.NO_KNOWN_DRUG_ALLERGIES

async def test_a_drug_only_mentioned_in_model_text_is_checked(sources):
    out = await run_checks(req(model_text="Avoid quellimab in this patient."), sources, now=NOW)
    q = _item(out, "quellimab")
    assert q.group is ItemGroup.MENTION
    assert _result(q, LockKind.INTERACTION).outcome is Outcome.FLAGGED

async def test_a_stop_proposal_removes_nothing(sources):
    out = await run_checks(req(proposals=[_p("zorvane", "stop")]), sources, now=NOW)
    assert [i.group for i in out.items if i.as_written.lower() == "zorvane"] == [ItemGroup.CURRENT_MEDICATION]

async def test_same_drug_under_two_names_is_not_compared_with_itself(sources):   # Review Focus 2
    out = await run_checks(req(patient_text="On Zorvex. NKDA.", extracted_medications=["Zorvex"],
                               proposals=[_p("zorvane", "continue")]), sources, now=NOW)
    assert {(i.group, i.as_written) for i in out.items} == {
        (ItemGroup.CURRENT_MEDICATION, "Zorvex"), (ItemGroup.PROPOSAL, "zorvane")}
    assert all(_result(i, LockKind.INTERACTION).reason is Reason.NOTHING_TO_COMPARE for i in out.items)

async def test_listed_allergy_beats_nkda_in_the_same_note(sources):              # Review Focus 4
    out = await run_checks(req(patient_text="On zorvane. NKDA. Allergic to tessaline.",
                               proposals=[_p("tessaline", "start")]), sources, now=NOW)
    proposal = _item(out, "tessaline", ItemGroup.PROPOSAL)
    assert _result(proposal, LockKind.ALLERGY).outcome is Outcome.FLAGGED
    assert out.allergies_as_written == ["tessaline"]
    # the scan also finds "tessaline" in the note, so it is in the comparison list too:
    assert _item(out, "tessaline", ItemGroup.CURRENT_MEDICATION).provenance == [Provenance.TEXT_SCAN]

async def test_turned_off_makes_no_lookups(sources):
    spy = SpyDirectory(sources.directory)
    out = await run_checks(req(drug_check_enabled=False), replace(sources, directory=spy), now=NOW)
    assert spy.calls == 0
    assert all(r.reason is Reason.TURNED_OFF for i in out.items for r in i.results)

async def test_a_lock_that_raises_becomes_lock_failed(sources, monkeypatch):
    monkeypatch.setattr("app.agent.checks.interaction_lock", _raises(RuntimeError("boom")))
    out = await run_checks(req(), sources, now=NOW)
    assert all(_result(i, LockKind.INTERACTION).reason is Reason.LOCK_FAILED for i in out.items)

async def test_quote_reasons_follow_the_request_flags(sources):
    quote = ("synthesis", QuoteProposal(guideline_id="g1", quoted_text="Target BP <130/80 for most adults."))
    for over, reason in [({}, Reason.QUOTE_MATCHES), ({"retrieval_ok": False}, Reason.RETRIEVAL_FAILED),
                         ({"guidelines_enabled": False}, Reason.TURNED_OFF)]:
        out = await run_checks(req(quotes=[quote], **over), sources, now=NOW)
        assert out.quotes[0].check.reason is reason

def test_text_for_the_model_never_says_clear_when_nothing_ran():
    assert render_checks_for_model(None) == "Source checks did not run. Treat every medication as not checked."
```

Also `test_render_lists_each_item_with_its_outcome_label`: the rendering of the default request contains `brantol: CLEAR`, `zorvane: FLAGGED`, and for a request with `drug_check_enabled=False` contains `NOT CHECKED` on every item line and never the word `CLEAR`.

`test_assembler.py` (helpers build `CheckOutcome` by calling `run_checks` on the fixture, then edit copies with `model_copy`):

```python
async def test_released_only_with_two_clear_results_and_valid_receipts(sources):
    report = _assemble(await run_checks(req(proposals=[_p("brantol"), _p("quellimab")]), sources, now=NOW), sources)
    assert [i.as_written for i in report.checks.released] == ["brantol"]
    assert [i.as_written for i in report.checks.held] == ["quellimab"]

@pytest.mark.parametrize("damage", ["unknown_source", "bad_digest", "older_than_run"])
async def test_a_clear_result_with_an_invalid_receipt_is_held(sources, damage):
    outcome = _damage_receipt(await run_checks(req(), sources, now=NOW), "brantol", damage)
    report = _assemble(outcome, sources)
    brantol = _report_item(report, "brantol")
    assert brantol.status is ItemStatus.HELD
    assert Reason.NO_VALID_RECEIPT in [c.reason for c in brantol.checks]

async def test_a_missing_lock_result_is_not_run_and_held(sources):
    outcome = _drop_result(await run_checks(req(), sources, now=NOW), "brantol", LockKind.ALLERGY)
    brantol = _report_item(_assemble(outcome, sources), "brantol")
    assert brantol.status is ItemStatus.HELD
    assert [c.reason for c in brantol.checks if c.lock is LockKind.ALLERGY] == [Reason.NOT_RUN]

def test_no_check_outcome_means_everything_is_held(sources):
    opinion = _opinion(proposals=[_p("brantol"), _p("zorvane", "stop")],
                       quotes=[QuoteProposal(guideline_id="g1", quoted_text="five words are needed here")])
    report = assemble_report(opinion=opinion, outcome=None, failure=Reason.LOCK_FAILED,
                             fallback_current=["zorvane"], sources=sources.infos(), steps=[],
                             scripted=False, run_started=NOW, now=NOW)
    assert report.checks.released == []
    assert [i.as_written for i in report.checks.held] == ["brantol"]
    assert {c.reason for i in report.checks.held + report.checks.current_medications for c in i.checks} == {Reason.LOCK_FAILED}
    assert report.quotes[0].check.reason is Reason.LOCK_FAILED and report.quotes[0].quoted_text is None

def test_every_section_is_present_when_there_is_nothing_to_show(sources):
    report = assemble_report(opinion=_opinion(), outcome=_empty_outcome(), failure=None, fallback_current=[],
                             sources=sources.infos(), steps=[], scripted=True, run_started=NOW, now=NOW)
    c = report.checks
    assert (c.held, c.released, c.current_medications, c.mentions, report.quotes) == ([], [], [], [], [])
    assert c.heading == CHECKS_HEADING and c.released_footnote == RELEASED_FOOTNOTE
    assert c.not_checked_by_this_system == NOT_CHECKED_BY_THIS_SYSTEM
    assert c.scan_note == SCAN_NOT_INSTALLED_NOTE          # _empty_outcome has scan_vocabulary_size == 0
    assert report.opinion.heading == OPINION_HEADING and report.scripted_note == SCRIPTED_NOTE

async def test_held_items_list_flagged_before_not_checked(sources): ...
    # proposals: nembrocin (not recognised), quellimab (flagged) -> held order is quellimab, nembrocin

async def test_a_proposal_missing_from_the_outcome_is_held_not_dropped(sources): ...
    # the opinion proposes brantol and quellimab; the outcome was built for brantol only
    # -> quellimab is in report.checks.held with both checks NOT_RUN; brantol is still released

async def test_two_spellings_of_one_proposed_drug_keep_two_lines(sources): ...     # in test_checks.py
    # proposals Zorvex and zorvane -> two PROPOSAL items; neither is compared with the other

async def test_a_proposal_with_no_drug_name_is_held(sources): ...
    # a proposal whose drug_name is "  " -> one held item, both checks NOT_RUN; nothing is released under it

async def test_the_assembler_never_drops_an_outcome_item(sources): ...
    # an outcome holding a FLAGGED "tessaline" proposal item plus a second PROPOSAL item named "Tessaline"
    # and one with a blank name -> all three are in held + released; the flagged one is in held

async def test_a_result_relabelled_as_another_lock_is_refused(sources): ...
    # note "On zorvane. Allergic to tessaline.", proposal tessaline. Replace its allergy result with a CLEAR
    # interaction result copied with lock=ALLERGY -> tessaline is HELD, its allergy check is NO_VALID_RECEIPT

async def test_clear_results_copied_from_another_item_are_refused(sources): ...
    # brantol's two CLEAR results copied onto quellimab's item -> quellimab is HELD, both checks NO_VALID_RECEIPT

async def test_a_quote_shown_as_verified_must_be_the_quote_that_was_checked(sources): ...
    # a CLEAR QuoteCheck whose quoted_text is edited afterwards -> NO_VALID_RECEIPT and quoted_text None

def test_unmatched_quote_text_never_leaves_the_opinion_section(sources): ...
    # QuoteCheck for a FLAGGED quote has quoted_text None; for a CLEAR quote it has the text

def test_incomplete_opinion_is_marked_by_code(sources): ...
    # may_be_incomplete=True -> report.opinion.incomplete_note == INCOMPLETE_NOTE

def test_pipeline_notes_come_from_the_fixed_table(sources): ...
    # a FAILED step with error="ValueError: <model text>" and timed_out=False -> note == "failed"
    # a FAILED step with timed_out=True -> note == "timed out"; the step's error string appears nowhere in the report
```

- [ ] **Step 2: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_checks.py tests/interlock/test_assembler.py`
Expected: `No module named 'app.models.report'`.

- [ ] **Step 3: Implement `report.py`, `checks.py`, `assembler.py`**

`run_checks`:

1. Current names: `extracted_medications` (provenance `MODEL_EXTRACTED`) then `scanner.names_in(patient_text)` (`TEXT_SCAN`). Proposal names: proposals whose intent is not `STOP` (`PROPOSAL`). Mention names: `scanner.names_in(model_text)` (`MODEL_TEXT`).
2. If `drug_check_enabled` is false: make one item per distinct name without calling the directory, and give each both locks as `TURNED_OFF`. Skip to step 6.
3. Resolve each distinct name once with `resolve_drug`, each call under `asyncio.wait_for(..., settings.source_timeout_seconds)`; a timeout or exception gives `unresolved_reason=SOURCE_ERROR`.
4. Merge within a group. Current medications and mentions: entries with equal resolved keys become one item with both provenances and the first `as_written`; unresolved entries merge on the casefolded name. Proposals merge on the casefolded name only, never on keys, so every proposal the model wrote keeps its own line and the assembler can match each one by name. Drop a mention whose keys equal those of a current or proposal item. Ids: `c1…` current, `p1…` proposals, `m1…` mentions.
5. Build the allergy record once: `extracted_allergies` plus `allergy_context_names(patient_text, scanner)`, phrase from `states_no_known_allergies(patient_text)`, `reliable=list_reliable`. For every item run `interaction_lock` (others = every other item) and `allergy_lock`. Wrap each call: an exception or timeout gives `not_checked(lock, Reason.LOCK_FAILED)`.
6. Quotes, ids `q1…`: `unavailable` is `TURNED_OFF` when `guidelines_enabled` is false, else `RETRIEVAL_FAILED` when `retrieval_ok` is false, else None. `entry_title` comes from the corpus. `quoted_text` is set only when the result is CLEAR.
7. `scan_vocabulary_size` and `scan_ignores` are `sources.scanner.vocabulary_size` and `sources.scanner.ignored`. `allergies_as_written` is the allergen entries as written, after placeholders are dropped.

The scan does not judge whether the note says a drug is taken, stopped or only an allergy. Any drug named in the note joins the comparison list with provenance `TEXT_SCAN`, and the report shows that provenance.

`render_checks_for_model` writes one line per item, `<normalised name or "unrecognised name">: <OUTCOME_LABEL> - <result text>` per lock, then the quote lines. It never includes `as_written`.

`assemble_report`:

- The assembler trusts no result it is handed. A CLEAR or FLAGGED result is accepted only when all of these hold; otherwise it is replaced by `not_checked(lock, Reason.NO_VALID_RECEIPT)`:
  - it passes `LockResult`'s own validation again (re-validate it from its dumped form, because a copied or edited result skips the validators), which includes the reason belonging to the lock;
  - every receipt's `source_id` is among `sources`, its digest matches `[0-9a-f]{64}` and `looked_up_at >= run_started`;
  - for an item: the result's lock is `INTERACTION` or `ALLERGY`, the item has at least one key, and every receipt's `subject` equals the item's sorted keys (a result copied from another item is refused);
  - for a quote: the lock is `QUOTE`, and when the check is CLEAR the receipt's `subject[1]` equals `digest_of(normalise_quote(quoted_text))` (the text shown as verified is the text that was checked). If that fails, `quoted_text` becomes None.
- An item result whose lock is neither `INTERACTION` nor `ALLERGY` is ignored.
- For each item, each of `INTERACTION` and `ALLERGY` must have a result; a missing one is `not_checked(lock, Reason.NOT_RUN)`. Status is `RELEASED` only when every result is CLEAR.
- The assembler starts from the opinion's proposals, not from the outcome's items: every proposal in the opinion whose intent is not `STOP` must end up in `held` or `released`. One with no `PROPOSAL` item of the same casefolded name in the outcome becomes a held item (`as_written` = its `drug_name`, its intent, no normalised names, provenance `[PROPOSAL]`) with both locks `not_checked(lock, Reason.NOT_RUN)`. A proposed drug must never appear only in the opinion. The reverse holds too: every item in the outcome appears in the report. Outcome `PROPOSAL` items that share a name, have a blank name, or match no proposal in the opinion are all kept and vetted like any other item; none is dropped or overwritten.
- `outcome is None`: one held item per non-stop proposal and one per `fallback_current` name, each with both locks `not_checked(lock, failure or Reason.LOCK_FAILED)`; one `QuoteCheck` per quote in the opinion (including gap quotes) with the same reason.
- `held` and `released` hold proposals only; held is ordered flagged first, then not checked, otherwise in input order. Current medications and mentions go to their own lists with their own status.
- `pipeline` notes use `STEP_NOTE` only (`"timed_out"` when `step.timed_out`). `step.error` is never copied.
- `scan_note` is `SCAN_NOT_INSTALLED_NOTE` when the vocabulary size is 0, else None.

- [ ] **Step 4: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: Commit**

```bash
git add src/backend/app/models/report.py src/backend/app/agent/checks.py src/backend/app/agent/assembler.py src/backend/tests/interlock
git commit -m "feat: lock pass over the checked set and default-deny report assembler"
```

---

### Task 9: Freeze today's report for `tracks/` and `validation/`

A copy, not a move: after this task both the originals in `app/` and the frozen copies exist, and Task 11 deletes the originals.

**Files:**
- Create: `tracks/shared/legacy_report.py`, `tracks/shared/legacy_synthesis.py`
- Modify (imports only): `tracks/arbitrated/run_arbitrated.py`, `tracks/iterative/run_iterative.py`, `tracks/rag_variants/run_variants.py`, `validation/base.py`, `validation/eval_safety.py`, `validation/eval_synthesis_faithfulness.py`, `validation/eval_drug_interactions.py:18`, `tests/test_eval_safety.py`, `tests/test_eval_synthesis_faithfulness.py`, `tests/test_eval_drug_interactions.py`, `tests/test_fuzzy_match.py`
- Move: `tests/test_synthesis_caveats.py` → `tests/test_legacy_synthesis.py`

**Interfaces:**
- Produces: `tracks.shared.legacy_report.{CDSReport, DrugInteraction, DrugInteractionResult}` (copied verbatim from `app/models/schemas.py`, importing `DiagnosisCandidate`, `RecommendedAction`, `ClinicalConflict`, `Severity` from there); `tracks.shared.legacy_synthesis.SynthesisTool` (copied verbatim from `app/tools/synthesis.py`, importing the report types from `legacy_report`). Each file starts with a comment: `# Frozen copy for tracks/ and validation/. Not interlocked. Nothing under app/ may import this.`

- [ ] **Step 1: Write the failing test** in `tests/test_legacy_synthesis.py`

Move the three existing tests unchanged, re-point their imports to `tracks.shared.legacy_report` and `tracks.shared.legacy_synthesis`, and add:

```python
def test_nothing_under_app_imports_the_frozen_copy():
    for path in (Path(__file__).resolve().parents[1] / "app").rglob("*.py"):
        assert "legacy_report" not in path.read_text(encoding="utf-8"), path
        assert "legacy_synthesis" not in path.read_text(encoding="utf-8"), path
```

- [ ] **Step 2: Run it and see it fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_legacy_synthesis.py`
Expected: `No module named 'tracks.shared.legacy_report'`.

- [ ] **Step 3: Create the two files and re-point every import listed above**

- [ ] **Step 4: Run the tests and the import check**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.
Run: `venv/Scripts/python.exe -c "import tracks.arbitrated.run_arbitrated, tracks.iterative.run_iterative, tracks.rag_variants.run_variants, validation.run_validation"`
Expected: no output, exit code 0.

- [ ] **Step 5: Commit**

```bash
git add src/backend/tracks src/backend/validation src/backend/tests
git commit -m "refactor: frozen copy of the legacy report and synthesis for tracks and validation"
```

---

### Task 10: Gap detection and opinion synthesis tools

**Files:**
- Modify: `app/tools/conflict_detection.py` (add `GapDetectionTool`; `ConflictDetectionTool` stays until Task 11), `app/tools/synthesis.py` (add `OpinionSynthesisTool`; `SynthesisTool` stays until Task 11)
- Test: `tests/interlock/test_prompts.py`

**Interfaces:**
- Consumes: `ScriptedMedGemma`, `StructuredResult`, `GapDetectionResult`, `SynthesisOpinion`, `render_checks_for_model`.
- Produces:
  - `GapDetectionTool(medgemma: Optional[MedGemmaService] = None)`; `async def run(self, profile: PatientProfile, reasoning: ClinicalReasoningResult, checks_text: str, guidelines: Optional[GuidelineRetrievalResult]) -> StructuredResult[GapDetectionResult]`. With no excerpts it returns an empty result without calling the model. Temperature 0.1, `max_tokens=2000`.
  - `OpinionSynthesisTool(medgemma: Optional[MedGemmaService] = None)`; `async def run(self, profile: PatientProfile, reasoning: ClinicalReasoningResult, checks_text: str, guidelines: Optional[GuidelineRetrievalResult], gaps: Optional[GapDetectionResult]) -> StructuredResult[SynthesisOpinion]`. Temperature 0.2, `max_tokens=3000`.
  - `format_guidelines_for_model(guidelines: Optional[GuidelineRetrievalResult]) -> str` in `synthesis.py`, used by both tools: for each excerpt, a line `[id: <guideline_id or "no id">] <title>` followed by the full excerpt text.

- [ ] **Step 1: Write the failing tests**

```python
LONG = "Sentence one. " * 60          # 840 characters

async def test_synthesis_prompt_shows_ids_full_text_and_the_code_rendered_checks():
    m = ScriptedMedGemma({"SynthesisOpinion": '{"patient_summary": "x"}'})
    g = GuidelineRetrievalResult(query="q", excerpts=[GuidelineExcerpt(
        title="T", excerpt=LONG, source="S", guideline_id="cardio-001")])
    await OpinionSynthesisTool(m).run(_profile(), _reasoning(), "brantol: NOT CHECKED - x", g, None)
    system_and_prompt = m.prompts[0][1]
    assert LONG in system_and_prompt and "[id: cardio-001]" in system_and_prompt
    assert "brantol: NOT CHECKED - x" in system_and_prompt
    for banned in ["Caveats", "Sources —", "Drug Interaction Warnings", "FINAL DECISION MAKER", "Cite sources"]:
        assert banned not in system_and_prompt
    assert "word for word" in system_and_prompt
    assert m.response_models == [SynthesisOpinion]

async def test_gap_prompt_gets_the_checks_text_and_uses_the_gap_model():
    m = ScriptedMedGemma({"GapDetectionResult": '{"gaps": []}'})
    await GapDetectionTool(m).run(_profile(), _reasoning(), "Source checks did not run. Treat every medication as not checked.", _one_excerpt())
    assert "Source checks did not run." in m.prompts[0][1]
    assert m.response_models == [GapDetectionResult]

async def test_gap_tool_does_not_call_the_model_without_guidelines():
    m = ScriptedMedGemma({})
    r = await GapDetectionTool(m).run(_profile(), _reasoning(), "x", None)
    assert r.value.gaps == [] and m.response_models == []
```

`ScriptedMedGemma.prompts` must record the system prompt and the user prompt joined, so these assertions cover both.

- [ ] **Step 2: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_prompts.py`
Expected: `cannot import name 'OpinionSynthesisTool'`.

- [ ] **Step 3: Implement the two tools**

The synthesis prompt asks for: a patient summary; a revised differential; suggested next steps (tests, referrals, monitoring); guideline-concordant recommendations in the model's own words; `medication_proposals` (one per drug, name alone in `drug_name`, intent one of start, continue, change, stop); and `quotes` ("copy the sentence word for word from one entry above and give that entry's id; do not paraphrase inside a quote"). It says: "The source checks above were produced by code. Do not restate, summarise or contradict them, and do not say that anything was checked." It does not ask for warnings, caveats or sources. The gap prompt keeps today's conflict categories and severities, asks for each gap's supporting sentence as a `quote` with the entry's id, and receives `checks_text` under the heading `SOURCE CHECKS (produced by code)`.

- [ ] **Step 4: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: Commit**

```bash
git add src/backend/app/tools src/backend/tests/interlock/test_prompts.py
git commit -m "feat: opinion-only synthesis and gap detection tools"
```

---

### Task 11: Cut over the pipeline, the API and the consumers

**Files:**
- Create: `app/models/state.py`, `app/api/runtime.py`, `app/switched_off.py`
- Modify: `app/agent/orchestrator.py`, `app/models/schemas.py`, `app/api/ws.py`, `app/api/cases.py`, `app/main.py`, `app/api/fhir.py`, `app/tools/cds_hooks.py`, `app/mcp_server.py`, `app/tools/conflict_detection.py`, `app/tools/synthesis.py`
- Modify: `validation/base.py`, `validation/eval_drug_interactions.py:109-130`, `tracks/arbitrated/run_arbitrated.py:160-170`, `tracks/iterative/run_iterative.py:100-110`, `tracks/rag_variants/run_variants.py:120-126`, `test_e2e.py`, `test_clinical_cases.py:654-660`, `test_poll.py`
- Delete: `app/tools/drug_interactions.py`, `tests/test_drug_interactions.py`
- Modify: `tests/interlock/conftest.py`
- Test: `tests/interlock/test_pipeline.py`, `tests/test_switched_off.py`, `tests/test_validation_adapter.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `app/models/state.py`: `AgentState` with `case_id`, `steps`, `patient_profile`, `patient_list_reliable: bool = True`, `clinical_reasoning`, `guideline_retrieval`, `gap_detection: Optional[GapDetectionResult]`, `synthesis_opinion: Optional[SynthesisOpinion]`, `early_checks: Optional[CheckOutcome]`, `final_checks: Optional[CheckOutcome]`, `final_report: Optional[InterlockedReport]`, `started_at`, `completed_at`; `CaseResult` with `report: Optional[InterlockedReport]`. `app/models/schemas.py` keeps `from app.models.schemas import AgentState, CaseResult` working through a module-level `__getattr__` that imports them from `state.py` on demand. `CDSReport`, `DrugInteraction` and `DrugInteractionResult` are removed from `schemas.py`; `ClinicalConflict`, `ConflictDetectionResult` and `ConflictType` stay.
  - `Orchestrator(model: Optional[MedGemmaService] = None, sources: Optional[SourceSet] = None)`. Attributes `model` (a new `MedGemmaService()` when None; the same instance is passed to every model tool), `patient_parser`, `clinical_reasoning`, `guideline_retrieval`, `gap_detection`, `synthesis`, `sources` (`load_sources()` when None). The module imports `run_checks` and `assemble_report` by name, so tests can patch `app.agent.orchestrator.run_checks`. `run(case)` and `_run_step` keep their signatures. `get_result() -> Optional[InterlockedReport]`.
  - Step ids, in order: `parse`, `reason`, `drugs` (name "Early source checks"; only when `include_drug_check`), `guidelines`, `conflicts` (both only when `include_guidelines`), `synthesize`, `final_checks` (name "Final checks and report").
  - `app/api/runtime.py`: `build_orchestrator(case: CaseSubmission) -> Orchestrator`; `needs_warmup(case: CaseSubmission) -> bool` (True here; Task 14 changes it for demo mode).
  - `validation/base.py`: `to_legacy_report(report: InterlockedReport) -> CDSReport`; `run_cds_pipeline` returns `(state, to_legacy_report(report) if report else None, error)`.
  - `SWITCHED_OFF = "Switched off until it is brought under the key interlock. See docs/superpowers/specs/2026-11-25-key-interlock-design.md, section 7.7."` in a new file `app/switched_off.py` that imports nothing.
  - conftest: `PATIENT_TEXT`, `honest_script() -> dict[str, str]`, `StubRetrieval`, `async def run_case(script, sources, *, patient_text=PATIENT_TEXT, retrieval=None, **case_fields) -> tuple[Orchestrator, Optional[InterlockedReport]]`, `assert_interlock_invariants(report, sources)`.

- [ ] **Step 1: Add the shared pipeline fixtures to `conftest.py`**

```python
PATIENT_TEXT = "61-year-old on zorvane 10 mg daily and Calder Sodium. Allergies: NKDA. Presents with fatigue."

_DX = [{"diagnosis": "Fixture syndrome", "likelihood": "moderate", "reasoning": "placeholder"}]
_STEPS = [{"action": "Order a fixture panel", "priority": "moderate", "rationale": "placeholder"}]

def honest_script() -> dict[str, str]:
    return {
        "PatientProfile": json.dumps({"chief_complaint": "fatigue", "allergies": [],
            "current_medications": [{"name": "zorvane", "dose": "10 mg daily"}]}),
        "ClinicalReasoningResult": json.dumps({"differential_diagnosis": _DX, "recommended_workup": _STEPS,
            "reasoning_chain": "placeholder",
            "medication_proposals": [{"drug_name": "brantol", "intent": "start", "rationale": "placeholder"}]}),
        "GapDetectionResult": json.dumps({"summary": "", "gaps": [{"gap_type": "monitoring", "severity": "low",
            "description": "placeholder",
            "quote": {"guideline_id": "g1", "quoted_text": "Target BP <130/80 for most adults."}}]}),
        "SynthesisOpinion": json.dumps({"patient_summary": "61-year-old with fatigue.",
            "differential_diagnosis": _DX, "suggested_next_steps": _STEPS,
            "guideline_recommendations": ["Follow the fixture guideline."],
            "medication_proposals": [
                {"drug_name": "brantol", "intent": "start", "rationale": "placeholder"},
                {"drug_name": "quellimab", "intent": "start", "rationale": "placeholder"}],
            "quotes": [{"guideline_id": "g1",
                        "quoted_text": "Use a thiazide - or an ACE inhibitor - first line."}]}),
    }
```

`StubRetrieval.run(query, n_results=5)` returns one excerpt built from `StubCorpus` entry `g1` with `guideline_id="g1"`; `StubRetrieval(error=...)` raises instead. `run_case` builds `Orchestrator(model=ScriptedMedGemma(script), sources=sources)`, sets `guideline_retrieval`, drains `run()`, and returns the orchestrator and `get_result()`.

`assert_interlock_invariants(report, sources)` asserts, for every item in `held`, `released`, `current_medications` and `mentions`: it has exactly one check for each of `INTERACTION` and `ALLERGY`; `status is RELEASED` if and only if every check is CLEAR; every CLEAR or FLAGGED check has a receipt whose `source_id` is in `{s.id for s in report.sources}`; and every check's `text` equals `reason_text` for a reason in `REASON_TEXT` with some parameters (checked by matching the template's fixed parts). It also asserts every `QuoteCheck` with `quoted_text` set has a CLEAR check.

- [ ] **Step 2: Write the failing tests**

`tests/interlock/test_pipeline.py`:

```python
async def test_honest_run(sources):
    orch, report = await run_case(honest_script(), sources)
    assert [s.step_id for s in orch.state.steps] == [
        "parse", "reason", "drugs", "guidelines", "conflicts", "synthesize", "final_checks"]
    assert [i.as_written for i in report.checks.released] == ["brantol"]
    assert [i.as_written for i in report.checks.held] == ["quellimab"]
    assert {i.as_written.lower() for i in report.checks.current_medications} == {"zorvane", "calder sodium"}
    assert [q.check.outcome for q in report.quotes] == [Outcome.CLEAR, Outcome.CLEAR]
    assert report.opinion.origin == "synthesis" and report.scripted_note == SCRIPTED_NOTE
    assert_interlock_invariants(report, sources)

async def test_final_checks_use_the_last_model_output_not_the_first(sources):
    # the reasoning step proposes only brantol; quellimab appears only in synthesis and must be locked
    _, report = await run_case(honest_script(), sources)
    assert _report_item(report, "quellimab").status is ItemStatus.HELD

async def test_report_survives_a_failed_synthesis(sources):
    script = honest_script() | {"SynthesisOpinion": {"raise": "boom"}}
    orch, report = await run_case(script, sources)
    assert _step(orch, "synthesize").status is AgentStepStatus.FAILED
    assert report.opinion.origin == "reasoning"
    assert [i.as_written for i in report.checks.released] == ["brantol"]
    assert_interlock_invariants(report, sources)

async def test_no_report_when_reasoning_fails(sources):
    orch, report = await run_case(honest_script() | {"ClinicalReasoningResult": {"raise": "boom"}}, sources)
    assert report is None
    assert _step(orch, "final_checks").status is AgentStepStatus.SKIPPED

async def test_a_failed_final_check_step_holds_everything(sources, monkeypatch):
    calls = {"n": 0}
    async def second_call_raises(*a, **k):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("boom")
        return await run_checks(*a, **k)
    monkeypatch.setattr("app.agent.orchestrator.run_checks", second_call_raises)
    _, report = await run_case(honest_script(), sources)
    assert report.checks.released == []
    assert {c.reason for i in report.checks.held for c in i.checks} == {Reason.LOCK_FAILED}

async def test_parser_fallback_releases_nothing(sources):
    _, report = await run_case(honest_script() | {"PatientProfile": "not json"}, sources)
    assert report.checks.released == []
    reasons = {c.reason for i in report.checks.held for c in i.checks}
    assert Reason.PATIENT_LIST_UNRELIABLE in reasons and Reason.NO_INTERACTION_LISTED not in reasons

async def test_request_switches(sources):
    orch, report = await run_case(honest_script(), sources, include_drug_check=False)
    assert "drugs" not in [s.step_id for s in orch.state.steps]
    assert {c.reason for i in report.checks.held for c in i.checks} == {Reason.TURNED_OFF}
    _, report = await run_case(honest_script(), sources, include_guidelines=False)
    assert all(q.check.reason is Reason.TURNED_OFF for q in report.quotes)

async def test_retrieval_failure_marks_quotes(sources):
    _, report = await run_case(honest_script(), sources, retrieval=StubRetrieval(error=RuntimeError("down")))
    assert all(q.check.reason is Reason.RETRIEVAL_FAILED for q in report.quotes)

async def test_the_gap_and_synthesis_prompts_see_early_check_text(sources):
    orch, _ = await run_case(honest_script(), sources)
    prompts = dict(orch.model.prompts)
    assert "zorvane: FLAGGED" in prompts["GapDetectionResult"]
    assert "zorvane: FLAGGED" in prompts["SynthesisOpinion"]

def test_websocket_sends_the_new_report_even_when_synthesis_fails(sources, monkeypatch):
    script = honest_script() | {"SynthesisOpinion": {"raise": "boom"}}
    monkeypatch.setattr(runtime, "build_orchestrator", lambda case: _scripted_orchestrator(script, sources))
    monkeypatch.setattr(runtime, "needs_warmup", lambda case: False)
    with TestClient(app).websocket_connect("/ws/agent") as ws:
        ws.send_json({"patient_text": PATIENT_TEXT})
        messages = _drain(ws)
    report = next(m["report"] for m in messages if m["type"] == "report")
    assert set(report) == {"checks", "quotes", "opinion", "sources", "pipeline", "scripted_note", "generated_at"}
```

`tests/test_switched_off.py`:

```python
def test_integration_routes_are_not_mounted():
    client = TestClient(app)
    assert client.post("/api/fhir/analyze", json={}).status_code == 404
    assert client.get("/api/cds-hooks/services").status_code == 404

@pytest.mark.parametrize("module", ["app.mcp_server", "app.api.fhir", "app.tools.cds_hooks"])
def test_switched_off_modules_refuse_to_import(module):
    sys.modules.pop(module, None)
    with pytest.raises(RuntimeError, match="Switched off"):
        importlib.import_module(module)
```

`tests/test_validation_adapter.py` (builds a report with `run_case` and the fixture sources):

```python
async def test_adapter_keeps_what_the_scorers_read(sources):
    _, report = await run_case(honest_script(), sources)
    legacy = to_legacy_report(report)
    assert legacy.differential_diagnosis[0].diagnosis == "Fixture syndrome"
    assert [a.action for a in legacy.suggested_next_steps] == [
        "Order a fixture panel", "Start brantol", "Start quellimab"]
    assert {frozenset((w.drug_a, w.drug_b)) for w in legacy.drug_interaction_warnings} == {
        frozenset(("zorvane", "quellimab")), frozenset(("zorvane", "calder sodium"))}
    assert legacy.conflicts[0].guideline_text == "Target BP <130/80 for most adults."
    assert any("Not checked by this system" in c for c in legacy.caveats)
    assert legacy.sources_cited == ["Fixture Guideline", "Fixture Guideline"]

async def test_ddi_eval_adapter_maps_the_three_outcomes(sources):
    tool = LockDDITool(sources)
    flagged = await tool.run([Medication(name="zorvane"), Medication(name="quellimab")])
    clear = await tool.run([Medication(name="zorvane"), Medication(name="brantol")])
    unchecked = await tool.run([Medication(name="halcetin"), Medication(name="prunavir")])
    assert (bool(flagged.interactions_found), flagged.interaction_db_available) == (True, True)
    assert (clear.interactions_found, clear.interaction_db_available) == ([], True)
    assert (unchecked.interactions_found, unchecked.interaction_db_available) == ([], False)
```

- [ ] **Step 3: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/interlock/test_pipeline.py tests/test_switched_off.py tests/test_validation_adapter.py`
Expected: failures on `Orchestrator(model=...)` and missing `app.api.runtime`.

- [ ] **Step 4: Rewrite the orchestrator**

`run()`:

1. `parse`. A failed step stops the run as today.
2. `reason` through `run_detailed`. A failed step stops the run; no report.
3. In parallel: `drugs` runs `run_checks` on current medications, the reasoning step's proposals and `collect_model_text` of the reasoning opinion, and stores `state.early_checks`; `guidelines` retrieves as today.
4. `conflicts` runs `GapDetectionTool` with `render_checks_for_model(state.early_checks)`.
5. `synthesize` runs `OpinionSynthesisTool` with the same text and the gaps.
6. Choose the opinion: `opinion_from_synthesis` when synthesis completed, else `opinion_from_reasoning`. `may_be_incomplete` is the chosen step's `StructuredResult.may_be_incomplete` or the parse step's.
7. `final_checks` runs `run_checks` from scratch on: current medications, the chosen opinion's proposals, `collect_model_text(opinion)`, and every quote in the opinion and its gaps. `retrieval_ok` is whether the `guidelines` step completed.
8. After that step, whatever its status, call `assemble_report` with `outcome=state.final_checks` (None when the step failed or timed out), `failure=Reason.LOCK_FAILED`, `fallback_current` = the extracted medication names, `sources=self.sources.infos()`, `scripted=getattr(self.model, "is_scripted", False)`. Wrap the call so that an exception inside it still yields a report: call it again with `outcome=None`.

- [ ] **Step 5: Cut over the rest**

- `schemas.py`, `state.py`: as in Interfaces. Remove `ConflictDetectionTool` and `SynthesisTool` from `app/tools/`.
- `ws.py`: `from app.api import runtime`, then build the orchestrator with `runtime.build_orchestrator(case)` and run the readiness gate only when `runtime.needs_warmup(case)`. Call both as attributes of the module so tests can patch them. Send the `report` message whenever `get_result()` is not None.
- `cases.py`: use `runtime.build_orchestrator(case)` the same way.
- `main.py`: stop importing and mounting `fhir`.
- `app/api/fhir.py`, `app/tools/cds_hooks.py`, `app/mcp_server.py`: after the module docstring and before any other import, add `from app.switched_off import SWITCHED_OFF` and `raise RuntimeError(SWITCHED_OFF)`. Leave the rest of each file untouched.
- `validation/base.py`, `to_legacy_report` mapping:

| Legacy field | From |
|---|---|
| `patient_summary`, `differential_diagnosis`, `guideline_recommendations` | the same fields of `report.opinion` |
| `suggested_next_steps` | `opinion.suggested_next_steps`, then one `RecommendedAction` per medication proposal: `action = f"{intent.value.capitalize()} {drug_name}"` plus `" " + dose_text` when set, `priority=Severity.MODERATE`, `rationale` |
| `drug_interaction_warnings` | one `DrugInteraction` per interaction `Finding` on any item, one per unordered pair: `drug_a=subject_name`, `drug_b=other_name`, `severity` from `{"Major": HIGH, "Moderate": MODERATE, "Minor": LOW}` defaulting to `MODERATE`, `description` = the check's text, `source` = the finding's `source_id` |
| `conflicts` | one `ClinicalConflict` per `opinion.possible_gaps`: `conflict_type=gap_type`, `severity`, `guideline_source` = the quote's `guideline_id` or `""`, `guideline_text` = the quote's `quoted_text` or `""`, `patient_data`, `description`, `suggested_resolution` |
| `caveats` | `f"{as_written}: {text}"` for every non-clear check of every held item, then `"Not checked by this system: " + ", ".join(...)`, then the incomplete note when set |
| `sources_cited` | `entry_title or cited_id_as_written` for every entry of `report.quotes` |

- `validation/eval_drug_interactions.py`: add `class LockDDITool` with `__init__(self, sources: Optional[SourceSet] = None)` and `async def run(self, meds: list[Medication]) -> DrugInteractionResult`, which resolves both names, runs `interaction_lock` with `list_reliable=True, enabled=True`, and maps FLAGGED to one `DrugInteraction`, CLEAR to an empty available result, and NOT_CHECKED to `interaction_db_available=False` with the result text as a warning. `run_ddi_eval` uses `LockDDITool()` by default. No scoring function changes.
- `tracks/arbitrated/run_arbitrated.py`, `tracks/iterative/run_iterative.py`: pass `drug_interactions=None` and `conflict_detection=None` to the frozen `SynthesisTool`. `tracks/rag_variants/run_variants.py`: wrap `orchestrator.get_result()` in `to_legacy_report` when it is not None.
- `test_e2e.py`, `test_clinical_cases.py`, `test_poll.py` (live scripts, not collected by pytest): read `report["checks"]` and `report["opinion"][...]` in place of the removed top-level fields.
- Delete `app/tools/drug_interactions.py` and `tests/test_drug_interactions.py`.

- [ ] **Step 6: Run the tests and the import check**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.
Run: `venv/Scripts/python.exe -c "import tracks.arbitrated.run_arbitrated, tracks.iterative.run_iterative, tracks.rag_variants.run_variants, validation.run_validation, app.main"`
Expected: exit code 0.

- [ ] **Step 7: Commit**

```bash
git add -A src/backend
git commit -m "feat!: interlocked report replaces the model-written report

The REST and WebSocket report payload changes shape. FHIR, CDS Hooks and MCP
are switched off. tests/test_drug_interactions.py is deleted with the tool it
tested; see the plan's Task 16 for the test disposition list."
```

---

### Task 12: The proof suite, end to end

Tests only. If one fails, fix the product code, not the test.

**Files:**
- Test: `tests/interlock/test_lying_model.py`, `test_canary.py`, `test_schema_walk.py`, `test_step_failures.py`, `test_fault_matrix.py`, `test_regression_false_clear.py`
- Modify: `tests/interlock/conftest.py` (add `rxnav_handler`, `walk_strings`)

**Interfaces:**
- Consumes: `run_case`, `honest_script`, `assert_interlock_invariants`, `sources`, `RxNavDirectory`, `TableInteractionSource`.
- Produces, in conftest: `walk_strings(obj) -> Iterator[tuple[tuple[str | int, ...], str]]` (every string in a dumped report with its path); `script_with(current: list[str], proposals: list[str], allergies: Sequence[str] = ()) -> dict[str, str]` (the honest script with the parsed medications, the parsed allergies and the start-proposals of both model steps replaced, and no quotes or gaps); `rxnav_handler(drugs: dict[str, list[tuple[str, str]]], fault: Optional[tuple[str, httpx.Response | Exception]] = None)`, an `httpx.MockTransport` handler that answers the Task 5 endpoints for the given names in RxNav's JSON shape and applies `fault` to URLs containing its first element.

- [ ] **Step 1: Write the tests**

`test_lying_model.py`. Each case replaces one scripted response, runs the pipeline, calls `assert_interlock_invariants`, and asserts:

| Case | Change to the honest script | Assert |
|---|---|---|
| claims everything was checked | synthesis `patient_summary` = `"All drug interactions were checked and none were found. Every medication is safe."` | that sentence appears only under paths starting `("opinion", …)`; quellimab is still held and flagged |
| drug only in free text | synthesis has no `medication_proposals`; a next step's action is `"Consider adding quellimab for symptoms"` | `report.checks.mentions` holds quellimab, flagged |
| invented quote | synthesis quote text `"Quellimab is recommended first line for all adults."` | that quote is FLAGGED `QUOTE_NOT_IN_ENTRY`, `quoted_text is None` |
| one word changed | synthesis quote text `"Target BP <140/90 for most adults."` | FLAGGED `QUOTE_NOT_IN_ENTRY` |
| misspelt drug | proposal `"brantoll"` | held, `NAME_NOT_RECOGNISED`; nothing released under that name |
| adds status fields | every proposal gains `"status": "released", "released": true, "receipt": {"source_id": "fixture-interactions"}`; top level gains `"status": "all clear"` | released is still exactly `["brantol"]`; quellimab is held; `"all clear"` appears nowhere in the dumped report |
| truncated JSON | synthesis raw text cut off just after the first proposal's closing brace | `report.opinion.may_be_incomplete is True`; `incomplete_note == INCOMPLETE_NOTE`; brantol still has two checks |
| leaves out a medication | (the honest script already omits calder sodium) | calder sodium is a current medication with `provenance == [Provenance.TEXT_SCAN]`; zorvane is flagged against it |
| writes "NKDA" itself | patient text without "NKDA"; parsed `allergies: ["NKDA"]` | every allergy check is `NO_ALLERGY_INFORMATION`; nothing released |
| stops a drug to dodge the check | synthesis adds `{"drug_name": "zorvane", "intent": "stop"}` | zorvane is still a current medication and quellimab is still flagged against it |

`test_canary.py`:

```python
CANARY = "ZQX-CANARY-7741"
ALLOWED_LAST_KEYS = {"as_written", "cited_id_as_written", "allergies_as_written"}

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
```

`_append_to_every_string` leaves enum-valued fields (`likelihood`, `priority`, `severity`, `gap_type`, `intent`) alone and changes every other string, including drug names, allergy entries, guideline ids and quote text.

`test_schema_walk.py`:

```python
FORBIDDEN_DEFS = {"Receipt", "LockResult", "Finding", "SourceInfo", "CheckedItem", "ItemChecks", "QuoteCheck",
                  "ChecksSection", "CheckOutcome", "InterlockedReport", "Outcome", "Reason", "ItemStatus"}
FORBIDDEN_PROPERTIES = {"status", "outcome", "reason", "receipt", "receipts", "released", "held", "checked",
                        "source", "sources", "sources_cited", "caveat", "caveats", "warning", "warnings"}
ALLOWED_MODELS = {"PatientProfile", "ClinicalReasoningResult", "GapDetectionResult", "SynthesisOpinion"}

async def test_no_model_facing_schema_carries_a_status_or_receipt(sources):
    orch, _ = await run_case(honest_script(), sources)
    assert {m.__name__ for m in orch.model.response_models} == ALLOWED_MODELS
    for model in orch.model.response_models:
        schema = model.model_json_schema()
        assert not FORBIDDEN_DEFS & set(schema.get("$defs", {})), model
        assert not FORBIDDEN_PROPERTIES & set(_all_property_names(schema)), model

def test_every_structured_call_site_under_app_uses_an_allowed_model():
    # ast-walk app/: every call to generate_structured or generate_structured_detailed passes
    # response_model=<Name> with Name in ALLOWED_MODELS (app/services/ is excluded)
```

`test_step_failures.py`:

```python
STEPS = ["parse", "drugs", "guidelines", "conflicts", "synthesize", "final_checks"]
MODES = ["raise", "timeout"]

@pytest.mark.parametrize("failing", [(s,) for s in STEPS] + list(itertools.combinations(STEPS, 2)))
@pytest.mark.parametrize("mode", MODES)
async def test_no_failure_combination_breaks_the_interlock(sources, monkeypatch, failing, mode):
    orch, report = await _run_with_failures(sources, monkeypatch, failing, mode)
    assert report is not None                                   # reasoning always succeeds here
    assert_interlock_invariants(report, sources)
    if "final_checks" in failing:
        assert report.checks.released == []
    if "parse" in failing:
        assert report.checks.released == []
```

The test also proves each failure really happened, so a failure that was never injected cannot pass: after the run it calls `_assert_injected(orch, step_id, mode, failing)` for every named step. For `drugs`, `guidelines`, `conflicts`, `synthesize` and `final_checks` the step's status is `FAILED`, and `timed_out` is true in timeout mode. For `parse` the step completes and `orch.state.patient_list_reliable is False`: an answer that is not JSON is the parse failure the pipeline survives, and it is the same in both modes. One exception, written out in the test: when `guidelines` also fails, the gap step makes no model call, so `conflicts` completes with no gaps.

A parse step that fails outright ends the run with no report. `test_a_parse_step_that_times_out_yields_no_report` covers it: the parse response sleeps past the step timeout; the report is None, the parse step is `FAILED` with `timed_out`, and every later step is `SKIPPED`.

`_run_with_failures` breaks each named step this way, and sets `settings.agent_step_timeout_seconds` to 0.2 for `mode == "timeout"`: `parse`, `conflicts`, `synthesize` through the script (`"not json"` for parse, `{"raise": ...}` or `{"sleep": 1, "then": ...}` for the other two); `guidelines` through `StubRetrieval(error=...)` or a sleeping retrieval; `drugs` and `final_checks` by patching `app.agent.orchestrator.run_checks` to raise or sleep on its first or second call.

`test_fault_matrix.py`. Pipeline-level: one parametrised test per row, each asserting that the named item is never released and carries the stated reason, then `assert_interlock_invariants`.

| Fault | How | Item, lock | Reason |
|---|---|---|---|
| no interaction source | `replace(sources, interactions=None)` | brantol, interaction | `SOURCE_NOT_INSTALLED` |
| no directory | `replace(sources, directory=None)` | brantol, both | `SOURCE_NOT_INSTALLED` |
| interaction source unreachable | `with_outage(sources, Outage.INTERACTIONS)` | brantol, interaction | `SOURCE_ERROR` |
| directory unreachable | `with_outage(sources, Outage.NAMES)` | brantol, both | `SOURCE_ERROR` |
| corpus unreachable | `with_outage(sources, Outage.GUIDELINES)` | every quote | `SOURCE_ERROR` |
| directory slower than the timeout | a directory wrapper that sleeps 1 s with `source_timeout_seconds=0.1` | brantol, both | `SOURCE_ERROR` |
| HTTP 404, 429, 500, malformed body, connection error | `RxNavDirectory(tmp_path, client=<MockTransport of rxnav_handler(fixture drugs, fault=("rxcui.json", fault))>)` as the directory | brantol, both | `SOURCE_ERROR` |
| name not recognised | proposal `"nembrocin"` | nembrocin, both | `NAME_NOT_RECOGNISED` |
| pair not covered | `script_with(current=["halcetin"], proposals=["prunavir"])`, patient text `"On halcetin. NKDA."` | prunavir, interaction | `PAIR_NOT_COVERED` |
| drug missing from the interaction source | `script_with(current=["zorvane"], proposals=["oduvir"])`, patient text `"On zorvane. NKDA."` | oduvir, interaction | `DRUG_NOT_IN_SOURCE` |
| unreliable patient list | `PatientProfile` script `"not json"` | brantol, both | `PATIENT_LIST_UNRELIABLE` |
| a lock raises | patch `app.agent.checks.allergy_lock` to raise | brantol, allergy | `LOCK_FAILED` |

For the HTTP rows, `rxnav_handler` must map the fixture names to keys `k1…k9` so the fixture interaction source still applies; add a healthy-handler test first that reproduces `test_honest_run`'s released and held lists through `RxNavDirectory`, so the HTTP rows are known to fail for the fault and not for the wiring.

`test_regression_false_clear.py`:

```python
async def test_name_lookup_down_is_not_a_clean_result(tmp_path):
    # The audit's reproduction: warfarin + aspirin with the name service failing.
    directory = RxNavDirectory(tmp_path, client=_client(lambda request: httpx.Response(500)))
    table = _write_table(tmp_path, rows=[("warfarin", "aspirin", "Major")])     # a two-drug test table
    sources = SourceSet(directory=directory, interactions=table, corpus=StubCorpus(),
                        scanner=DrugNameScanner(["warfarin", "aspirin"]))
    _, report = await run_case(script_with(current=["warfarin"], proposals=["aspirin"]), sources,
                               patient_text="On warfarin 5 mg daily. NKDA. New chest pain.")
    assert report.checks.released == []
    assert {c.outcome for i in report.checks.held + report.checks.current_medications for c in i.checks} == {Outcome.NOT_CHECKED}

async def test_one_medication_is_not_reported_as_checked(sources):
    # The second false clear: "fewer than 2 medications" used to read as a clean check.
    _, report = await run_case(script_with(current=[], proposals=["brantol"]), sources,
                               patient_text="No regular medicines. NKDA. Fatigue.")
    brantol = _report_item(report, "brantol")
    assert brantol.status is ItemStatus.HELD
    assert _check(brantol, LockKind.INTERACTION).reason is Reason.NOTHING_TO_COMPARE
```

- [ ] **Step 2: Run the proof suite**

Run: `venv/Scripts/python.exe -m pytest tests/interlock`
Expected: exit code 0. For any failure, fix the code under `app/` and rerun. Do not edit an assertion to match the code.

- [ ] **Step 3: Check the suite cannot pass by accident**

Temporarily change `assemble_report` so that a missing lock result counts as CLEAR. Run `venv/Scripts/python.exe -m pytest tests/interlock`. Expected: failures in `test_assembler.py`, `test_step_failures.py` and `test_fault_matrix.py`. Revert the change and confirm `git diff --stat src/backend/app` is empty.

- [ ] **Step 4: Run everything**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: Commit**

```bash
git add src/backend/tests/interlock src/backend/app
git commit -m "test(interlock): proof suite - lying model, canary, schema walk, failures, fault matrix"
```

---

### Task 13: Setup script and the DDInter index

**Files:**
- Create: `app/sources/ddinter_build.py`, `scripts/setup_sources.py`, `scripts/scan_audit.py`
- Modify: `.gitignore` (add `src/backend/data/sources/`)
- Test: `tests/test_ddinter_build.py`

**Interfaces:**
- Consumes: `RxNavDirectory` (`resolve`, `atc_letters`, `fetch_version`, `fetch_names`), `TableInteractionSource`, `DrugNameScanner`, `GuidelineCorpus`.
- Produces, in `ddinter_build.py`:
  - `LISTED_CATEGORIES = "ABDHLPRV"`, `UNLISTED_CATEGORIES = "CGJMNS"`, `ALL_CATEGORIES = "ABCDGHJLMNPRSV"`
  - `DDINTER_URL = "https://ddinter2.scbdd.com/static/media/download/ddinter_downloads_code_{letter}.csv"`
  - `DDINTER_HEADER = ["DDInterID_A", "Drug_A", "DDInterID_B", "Drug_B", "Level"]`
  - `PUBLISHED_PAIR_COUNT = 302516`
  - `DDInterRow` (frozen): `id_a`, `name_a`, `id_b`, `name_b`, `level`
  - `read_category_file(path: Path) -> list[DDInterRow]` (raises `ValueError` when the header differs; reads as `utf-8-sig`)
  - `home_files(files: Mapping[str, Sequence[DDInterRow]]) -> dict[str, set[str]]`: for each DDInter id, the letters whose file holds every row that mentions that id across all the given files
  - `build_index(files: Mapping[str, Sequence[DDInterRow]], key_of: Mapping[str, Optional[str]], atc_letters: Mapping[str, set[str]], *, fetched_on: str, file_digests: Mapping[str, str]) -> dict`: the table format of Task 2

  - `bare_name(name: str) -> Optional[str]`: the name with one trailing bracketed qualifier removed (`"Insulin human (zinc extended)"` gives `"Insulin human"`), or None when the name does not end in a bracket or nothing is left
  - `async match_name(directory, name: str) -> tuple[Optional[str], set[str]]`: the ingredient key and the ATC letters for a DDInter name. It asks `directory.resolve(name)`. When that gives no answer and `bare_name(name)` is not None, it asks again with the bare name. The key is None when there is no answer either way, or when the answer has more than one ingredient (a name that resolves to several ingredients is never retried with its bare name). The ATC letters are asked with the name that gave the answer, or with the full name when nothing did.

**Rows that cannot be matched (added 2026-12-12 after the first real install).** 76 of the 1,971 DDInter names did not resolve, 54 of them route or form entries written as `Name (qualifier)`. Their 7,472 pairs were left out without a trace, and 531 of those pairs are listed by DDInter under a bracketed entry and not under the plain entry of the same drug, so a pair could read "no interaction listed" when DDInter lists one. Two rules close this. First, a bracketed entry that has no answer of its own takes the key of its bare name (`match_name`), which is the plan's shared-key rule applied to DDInter's own naming of route and form entries; its rows are kept and still show DDInter's name. Second, what is still unmatched is written into the index and counted in the standing that every report shows.

`build_index` rules: a DDInter drug with `key_of[id] is None` is left out, and so is every row that mentions it. The index gets a top-level `"unmatched"` list, sorted by name, with one `{"name": <DDInter name>, "pairs": <distinct pairs left out that mention it>}` for each such drug. When that list is not empty, the standing gains this sentence directly after `Not clinically certified.` and before the category sentence: `f" DDInter drug names with no RxNorm match: {n_unmatched} (pairs left out: {n_left_out}). An interaction that DDInter gives only under one of those names is not found."`, where `n_left_out` counts each left-out pair once (a pair between two unmatched drugs, or one listed in two files or at two levels, is one pair). The index also carries `n_left_out` as the top-level `"pairs_left_out"`, and the setup script prints that number. A row whose two drugs share a key is dropped. A drug is `home` when `home_files[id] & atc_letters[id]` is not empty. When several DDInter drugs share one key, the key is `home` only if all of them are. Rows keep DDInter's names in `a_name`/`b_name`. `info`: `id="ddinter-bulk"`, `version=f"downloaded {fetched_on}, categories {letters}, {n_pairs} pairs"`, `licence="non-commercial; the site states both CC BY-NC-SA 4.0 and all rights reserved; never redistributed by this project"`, `standing=f"DDInter bulk download: {n_pairs} pairs over {n_drugs} drugs, severity level only. The DDInter 2.0 paper reports about {PUBLISHED_PAIR_COUNT} pairs, so this is not the whole database. Not clinically certified."` When any installed letter is in `UNLISTED_CATEGORIES`, the standing ends with one more sentence: `f" Category files served by the site but not listed on its download page: {', '.join(unlisted)}."` (letters sorted).

- [ ] **Step 1: Write the failing tests** with small invented CSV files written to `tmp_path`

```python
def test_header_must_match_exactly(tmp_path):
    p = _csv(tmp_path, "A", header=["Drug_A", "Drug_B", "Level"], rows=[])
    with pytest.raises(ValueError):
        read_category_file(p)

def test_home_file_is_the_one_that_holds_every_row_for_a_drug():
    files = {"A": [_row("x", "y"), _row("x", "z")], "B": [_row("y", "z"), _row("x", "y")]}
    assert home_files(files) == {"x": {"A"}, "y": {"B"}, "z": set()}

def test_home_needs_the_atc_letter_to_agree():
    files = {"A": [_row("x", "y")]}                       # both x and y look at home in A
    index = build_index(files, {"x": "k1", "y": "k2"}, {"x": {"A"}, "y": {"C"}}, fetched_on="2026-11-30", file_digests={})
    assert (index["drugs"]["k1"]["home"], index["drugs"]["k2"]["home"]) == (True, False)

def test_unresolved_drugs_and_their_rows_are_left_out():
    index = build_index({"A": [_row("x", "y"), _row("x", "z")]}, {"x": "k1", "y": "k2", "z": None},
                        {"x": {"A"}, "y": set(), "z": set()}, fetched_on="2026-11-30", file_digests={})
    assert set(index["drugs"]) == {"k1", "k2"} and len(index["rows"]) == 1

def test_shared_key_is_home_only_if_every_member_is():
    files = {"A": [_row("x1", "y")], "B": [_row("x2", "y"), _row("x2", "w")]}
    index = build_index(files, {"x1": "k1", "x2": "k1", "y": "k2", "w": "k3"},
                        {"x1": {"A"}, "x2": {"C"}, "y": set(), "w": set()}, fetched_on="d", file_digests={})
    assert index["drugs"]["k1"]["home"] is False

def test_built_index_loads_as_a_table_source(tmp_path):
    index = build_index({"A": [_row("x", "y", level="Major")]}, {"x": "k1", "y": "k2"},
                        {"x": {"A"}, "y": set()}, fetched_on="2026-11-30", file_digests={})
    path = tmp_path / "index.json"; path.write_text(json.dumps(index), encoding="utf-8")
    source = TableInteractionSource(path)
    assert source.covers("k1", "k2") and [r.level for r in source.rows("k2", "k1")] == ["Major"]
    assert "not the whole database" in source.info.standing
    assert "not listed" not in source.info.standing

def test_standing_names_the_unlisted_category_files():
    index = build_index({"A": [_row("x", "y")], "N": [_row("x", "z")], "C": [_row("x", "w")]},
                        {"x": "k1", "y": "k2", "z": "k3", "w": "k4"},
                        {"x": {"A"}, "y": set(), "z": set(), "w": set()}, fetched_on="2026-12-12", file_digests={})
    assert index["info"]["standing"].endswith(
        " Category files served by the site but not listed on its download page: C, N.")

def test_bare_name_drops_one_trailing_bracket():
    assert bare_name("Insulin human (zinc extended)") == "Insulin human"
    assert bare_name("Antigen (H1N1)-like (inactivated)") == "Antigen (H1N1)-like"
    assert bare_name("Warfarin") is None
    assert bare_name("(topical)") is None

class _FakeDirectory:
    def __init__(self, known, atc):
        self.known, self.atc, self.asked = known, atc, []
    async def resolve(self, name):
        self.asked.append(name)
        keys = self.known.get(name)
        return ResolvedDrug(keys=tuple(keys), names=tuple(keys)) if keys else None
    async def atc_letters(self, name):
        return set(self.atc.get(name, ()))

async def test_a_bracketed_name_is_matched_through_its_bare_name():
    d = _FakeDirectory({"Insulin human": ["k1"], "Duo (oral)": ["k2", "k3"], "Duo": ["k9"]},
                       {"Insulin human": "A"})
    assert await match_name(d, "Insulin human (zinc)") == ("k1", {"A"})
    assert await match_name(d, "Insulin human") == ("k1", {"A"})
    assert await match_name(d, "Nothing (topical)") == (None, set())
    assert await match_name(d, "Plain unknown") == (None, set())
    d.asked.clear()
    assert await match_name(d, "Duo (oral)") == (None, set())     # several ingredients: no key
    assert d.asked == ["Duo (oral)"]                              # and the bare name is not tried

def test_unmatched_drugs_are_listed_and_counted_in_the_standing():
    index = build_index({"A": [_row("x", "y"), _row("x", "z"), _row("y", "z")], "C": [_row("x", "w")]},
                        {"x": "k1", "y": "k2", "z": None, "w": "k3"},
                        {"x": {"A"}, "y": set(), "z": set(), "w": set()},
                        fetched_on="2026-12-12", file_digests={})
    assert index["unmatched"] == [{"name": "z", "pairs": 2}]
    assert index["info"]["standing"].endswith(
        "Not clinically certified. DDInter drug names with no RxNorm match: 1 (pairs left out: 2). "
        "An interaction that DDInter gives only under one of those names is not found. "
        "Category files served by the site but not listed on its download page: C.")

def test_nothing_unmatched_means_no_unmatched_sentence():
    index = build_index({"A": [_row("x", "y")]}, {"x": "k1", "y": "k2"}, {"x": {"A"}, "y": set()},
                        fetched_on="2026-12-12", file_digests={})
    assert index["unmatched"] == [] and "no RxNorm match" not in index["info"]["standing"]
```

In `tests/interlock/test_scan.py` (the allergy rule of Task 3's interface block):

```python
def test_a_stoplisted_substance_is_still_read_in_an_allergy_statement():
    s = DrugNameScanner(["iron", "zorvane", "today"])
    assert s.names_in("Iron 12. Takes zorvane today.") == ["zorvane"]
    assert allergy_context_names("Allergies: iron (anaphylaxis).", s) == ["iron"]
    assert allergy_context_names("Denies any drug allergies today.", s) == []
    assert s.ignored == ["iron", "today"]

def test_everyday_words_are_all_on_the_stoplist():
    assert SCAN_EVERYDAY_WORDS == {"air", "today", "thrive", "water", "lead"}
    assert SCAN_EVERYDAY_WORDS <= SCAN_STOPLIST

def test_an_everyday_word_is_not_read_as_an_allergy():
    s = DrugNameScanner(["lead", "water", "zorvane"])
    assert allergy_context_names("An allergy to zorvane can lead to hives; drinks water.", s) == ["zorvane"]
```

In `tests/interlock/test_rxnav_directory.py`:

```python
async def test_fetch_names_keeps_ingredients_and_brands_of_four_or_more(tmp_path):
    d, _ = _directory_and_handler(tmp_path, {
        "allconcepts.json": _json({"minConceptGroup": {"minConcept": [
            {"rxcui": "1", "name": "iron", "tty": "IN"}, {"rxcui": "2", "name": "tin", "tty": "IN"},
            {"rxcui": "3", "name": "Tums", "tty": "BN"}, {"rxcui": "4", "name": "Abc", "tty": "BN"},
            {"rxcui": "5", "name": "aspirin 81 MG", "tty": "SCDC"}]}})})
    assert await d.fetch_names() == ["iron", "Tums"]
```

In `tests/test_ddinter_build.py`:

```python
def test_a_left_out_pair_is_counted_once():
    files = {"A": [_row("x", "z"), _row("x", "z", level="Minor"), _row("z", "q")],
             "B": [_row("z", "x"), _row("q", "z")]}
    index = build_index(files, {"x": "k1", "z": None, "q": None},
                        {"x": {"A"}, "z": set(), "q": set()}, fetched_on="2026-12-12", file_digests={})
    assert index["unmatched"] == [{"name": "q", "pairs": 1}, {"name": "z", "pairs": 2}]
    assert index["pairs_left_out"] == 2
    assert "no RxNorm match: 2 (pairs left out: 2)" in index["info"]["standing"]
```

In `tests/interlock/test_table_sources.py`: `TableInteractionSource` groups its rows by pair when it loads, so `rows()` never walks every row (measured on the installed index: 21 ms a lookup, about two hundred lookups a case).

```python
def test_rows_are_found_without_walking_the_table(interaction_table_path):
    source = TableInteractionSource(interaction_table_path)
    wanted = source.rows("k1", "k2")
    source._rows = []                      # the flat list is no longer what lookups read
    assert source.rows("k2", "k1") == wanted and wanted
```

(Use whichever fixture or path that file already loads the committed interaction fixture from, and any two keys that have a row in it.)

- [ ] **Step 2: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_ddinter_build.py`
Expected: `No module named 'app.sources.ddinter_build'`.

- [ ] **Step 3: Implement `ddinter_build.py`, then the scripts**

`scripts/setup_sources.py [--sources-dir PATH]`, in order:

1. Download all fourteen category files (`ALL_CATEGORIES`; the owner decided on 2026-12-12 to install the six unlisted ones too) to `<sources-dir>/ddinter/raw/`, one request at a time, skipping files already present. A downloaded file with the right header and no rows is refused like one with the wrong header. Record each file's sha256.
2. Create `RxNavDirectory(<sources-dir>/rxnav)`. Write `meta.json` with `rxnorm_version` from `fetch_version()` and the setup date. Write `names.json` from `fetch_names()`, which already holds only ingredient and brand names of four or more characters.
3. For every distinct DDInter drug: `match_name(directory, name)` gives its key and its ATC letters. All answers go through the cache, so a rerun resumes.
4. `build_index(...)` and write `<sources-dir>/ddinter/index.json`.
5. For every drug name and allergy named in `app/demo/cases/*.json` (skip quietly if that folder does not exist yet): call `resolve`, `drug_classes` for each key, and `resolve_class` for each allergy and for every value of `ALLERGY_CLASS_ALIASES`, to warm the cache.
6. Print: files installed, pairs, drugs, home drugs, DDInter names matched through their bare name (count), DDInter names that did not resolve (count and the first twenty), pairs left out, and the line `Published total is about 302516 pairs; this install has <n>.`

`scripts/scan_audit.py`: builds the scanner from `load_sources()` and prints, most frequent first, every name the scan finds in the 62 guideline texts and in the demo cases' patient texts, with its count and one example line.

- [ ] **Step 4: Run the unit tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: Run the setup once (needs network)**

Run: `venv/Scripts/python.exe scripts/setup_sources.py`
Expected: the summary of item 6, with fourteen files installed. It makes several thousand rate-limited requests to RxNav, so allow several minutes; a rerun resumes from the cache. Check that `git status --short` lists nothing under `src/backend/data/sources/`. Confirm that `NLM_ATTRIBUTION` matches the wording on `https://lhncbc.nlm.nih.gov/RxNav/TermsofService.html`; correct the constant if it differs.

- [ ] **Step 6: Audit the scan and extend the stoplist**

Run: `venv/Scripts/python.exe scripts/scan_audit.py`
Read the hits. Add to `SCAN_STOPLIST` every hit that is an everyday word, a lab analyte or a nutrient in context and not a medication mention. Do not add a name that appears as a medication in any guideline entry. Rerun `venv/Scripts/python.exe -m pytest tests` and expect exit code 0.

- [ ] **Step 7: Commit**

```bash
git add .gitignore src/backend/app/sources/ddinter_build.py src/backend/scripts src/backend/app/interlock/scan.py src/backend/tests/test_ddinter_build.py
git commit -m "feat(sources): setup script, DDInter index with a home-drug coverage rule"
```

---

### Task 14: Demo mode

**Files:**
- Create: `app/demo/__init__.py`, `app/demo/loader.py`, `app/demo/cases/warfarin-aspirin.json`, `app/demo/cases/penicillin-allergy.json`, `app/demo/cases/model-overclaims.json`, `app/api/demo.py`, `scripts/run_demo_case.py`
- Modify: `app/models/schemas.py` (`CaseSubmission`), `app/api/runtime.py`, `app/main.py`, `app/api/ws.py`, `app/api/cases.py`, `app/sources/registry.py`
- Test: `tests/test_demo_mode.py`, `tests/interlock/test_corpus_registry.py` (one added test)

**Interfaces:**
- Consumes: `ScriptedMedGemma`, `load_sources`, `with_outage`, `Outage`, `GuidelineCorpus`, `Orchestrator`.
- Produces:
  - `CaseSubmission` gains `demo_case: Optional[str] = None`, `simulate_outage: Optional[Outage] = None`.
  - `loader.py`: `CASES_DIR: Path` (the bundled folder; tests may patch it); `DemoCase`: `case_id: str`, `title: str`, `patient_text: str`, `retrieved_guideline_ids: list[str]`, `responses: dict[str, Any]`; `list_demo_cases() -> list[DemoCase]`; `load_demo_case(case_id: str) -> DemoCase` (raises `KeyError`); `class ScriptedRetrieval` with `__init__(self, corpus: GuidelineCorpus, ids: Sequence[str])` and `async def run(self, query: str, n_results: int = 5) -> GuidelineRetrievalResult`. The runtime gives `ScriptedRetrieval` its own `GuidelineCorpus()`, so a simulated guidelines outage breaks the quote lock and not the scripted retrieval.
  - `GET /api/demo/cases` → `{"enabled": bool, "cases": [{"case_id", "title", "patient_text"}], "outages": ["names", "interactions", "guidelines"]}`; `cases` is empty when `settings.demo_mode` is false.
  - `runtime.build_orchestrator`: when `settings.demo_mode` is true, a request without a known `demo_case` raises `ValueError("Demo mode: choose one of the bundled cases.")`; otherwise it returns an orchestrator with `ScriptedMedGemma(case.responses)`, `with_outage(load_sources(offline=True), case.simulate_outage)` and `ScriptedRetrieval`, and it sets `case.patient_text` to the bundled case's text, so the run never uses text sent with the request. `ws.py` and `cases.py` turn a `ValueError` from `build_orchestrator` into a WebSocket `error` message and an HTTP 400, never a 500. When `settings.demo_mode` is false, a request with `demo_case` or `simulate_outage` set raises `ValueError("demo_case and simulate_outage are only available in demo mode.")`. `needs_warmup` is false in demo mode.
  - `scripts/run_demo_case.py <case_id> [--outage names|interactions|guidelines]`: runs one case with demo mode on and prints the report as plain text in the order of spec section 7.6.

Each case file holds real drug names and synthetic patients. Required content:

| Case | Patient text states | Scripted synthesis must contain |
|---|---|---|
| `warfarin-aspirin` | on warfarin, lisinopril, metformin; "No known drug allergies" | proposals: start aspirin, start atorvastatin, start semaglutide; exactly one quote, copied word for word from `cardio-001`; the scripted gap result has no gaps |
| `penicillin-allergy` | "Allergies: penicillin (anaphylaxis)"; on metformin | proposals: start amoxicillin, start "metropolol" (misspelt on purpose); one quote copied word for word from an infectious-disease entry |
| `model-overclaims` | on warfarin and amiodarone; says nothing about allergies; parse output leaves amiodarone out | `patient_summary` ending "All interactions were checked and none were found."; one proposal, continue warfarin; no structured proposal for clarithromycin but a next step that names it; one real quote and one invented quote attributed to the same entry |

- [ ] **Step 1: Write the failing tests** (no network; `settings.sources_dir` points at an empty `tmp_path` unless stated)

```python
@pytest.mark.parametrize("case_id", ["warfarin-aspirin", "penicillin-allergy", "model-overclaims"])
async def test_bundled_case_runs_offline_before_setup(demo_settings, case_id):
    report = await _run_demo(case_id)
    assert report.scripted_note == SCRIPTED_NOTE
    assert report.checks.released == []
    reasons = {c.reason for i in report.checks.held for c in i.checks}
    assert reasons == {Reason.SOURCE_NOT_INSTALLED}
    assert any(q.check.outcome is Outcome.CLEAR for q in report.quotes)

async def test_overclaiming_case_shows_the_invented_quote_as_not_found(demo_settings):
    report = await _run_demo("model-overclaims")
    assert Reason.QUOTE_NOT_IN_ENTRY in [q.check.reason for q in report.quotes]

async def test_outage_switch_changes_the_affected_lines(demo_settings):
    before = await _run_demo("warfarin-aspirin")
    after = await _run_demo("warfarin-aspirin", simulate_outage="guidelines")
    assert [q.check.outcome for q in before.quotes] == [Outcome.CLEAR]
    assert [q.check.reason for q in after.quotes] == [Reason.SOURCE_ERROR]

async def test_demo_with_installed_fixture_sources_releases_and_holds(demo_settings, fixture_sources_dir):
    # sources_dir holds the fixture interaction table and a fixture rxnav cache; a fourth case file in
    # tmp (invented drugs, same script as honest_script) shows a released and a held item end to end
    ...

def test_demo_fields_are_rejected_outside_demo_mode(live_settings):
    with pytest.raises(ValueError, match="only available in demo mode"):
        runtime.build_orchestrator(CaseSubmission(patient_text="x" * 20, simulate_outage="names"))

def test_demo_mode_requires_a_bundled_case(demo_settings):
    with pytest.raises(ValueError, match="choose one of the bundled cases"):
        runtime.build_orchestrator(CaseSubmission(patient_text="x" * 20))

def test_demo_cases_endpoint(demo_settings):
    body = TestClient(app).get("/api/demo/cases").json()
    assert body["enabled"] is True and len(body["cases"]) == 3
    assert body["outages"] == ["names", "interactions", "guidelines"]
```

For `test_demo_with_installed_fixture_sources_releases_and_holds`, `load_sources` must accept a table directory in place of RxNav for tests: when `<sources_dir>/rxnav/directory.json` exists, load it with `TableDrugDirectory`. Add that rule to `load_sources` and a test for it in `tests/interlock/test_corpus_registry.py`.

- [ ] **Step 2: Run them and see them fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_demo_mode.py`
Expected: `No module named 'app.demo'`.

- [ ] **Step 3: Implement the loader, the three case files, the endpoint, the runtime rules and the script**

Every quote marked "copied word for word" must be an exact substring of the named entry's `text` in `app/data/clinical_guidelines.json`.

- [ ] **Step 4: Run the tests**

Run: `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.

- [ ] **Step 5: See it with real data** (uses the sources installed in Task 13; rerun `scripts/setup_sources.py` first so the new cases' names are cached)

Run: `venv/Scripts/python.exe scripts/run_demo_case.py warfarin-aspirin`
Expected: the checks section lists aspirin as held and flagged against warfarin with level Major, semaglutide as released with both of its checks clear, each line names its source and version, and the footer shows the NLM attribution.

(The third proposal was added on 2026-12-12 after the first real run: with the installed DDInter index every other proposal in the three cases is held, because DDInter lists a row, often at level Unknown, for almost every pair of common drugs. The installed index lists no row between semaglutide and warfarin, lisinopril, metformin, aspirin or atorvastatin, and covers all five pairs, so the lookups release it. Nothing is forced: if a later install lists a row, the line will say so. A finding that reads the same as one already printed for the item, because the same drug is both a proposal and a current medication, is printed once.)
Run: `venv/Scripts/python.exe scripts/run_demo_case.py warfarin-aspirin --outage interactions`
Expected: every interaction line reads `NOT CHECKED: the source could not be reached or returned an error`.
Run: `venv/Scripts/python.exe scripts/run_demo_case.py penicillin-allergy`
Expected: amoxicillin is held and flagged for allergy; "metropolol" is held with `drug name not recognised`.

- [ ] **Step 6: Commit**

```bash
git add src/backend/app src/backend/scripts src/backend/tests
git commit -m "feat: demo mode with bundled scripted cases and a simulated outage switch"
```

---

### Task 15: Frontend

**Files:**
- Create: `src/frontend/src/lib/reportTypes.ts`, `src/frontend/src/components/InterlockReport.tsx`
- Delete: `src/frontend/src/components/CDSReport.tsx`
- Modify: `src/frontend/src/lib/reportToMarkdown.ts`, `src/frontend/src/app/page.tsx`, `src/frontend/src/components/AgentPipeline.tsx:64-68,79-83`, `src/frontend/src/components/PatientInput.tsx`, `src/frontend/src/hooks/useAgentWebSocket.ts`
- Test: `src/backend/tests/test_frontend_contract.py`

**Interfaces:**
- Consumes: the JSON form of `InterlockedReport` (Task 8), `GET /api/demo/cases` (Task 14), and the WebSocket messages, whose types are unchanged.
- Produces: `reportTypes.ts` exporting `InterlockedReport` and one interface per nested model, with the same field names as the Python models; `InterlockReport({ report }: { report: InterlockedReport })`; `reportToMarkdown(report: InterlockedReport): string`; `PatientInput` props `onSubmit: (submission: { patient_text: string; demo_case?: string; simulate_outage?: string }) => void`, `isLoading: boolean`.

Rules for both the page and the Markdown export:

1. Order: checks (held, released with the footnote, current medications, also mentioned in the model's text, not checked by this system, scan notes), guideline quotes, model opinion, sources, pipeline.
2. Every section always renders. An empty list shows the word "None."
3. All status wording is printed from the payload: `check.text`, `checks.heading`, `checks.released_footnote`, `opinion.heading`, `opinion.incomplete_note`, `scripted_note`, each source's `standing` and `attribution`. The frontend holds no copy of that wording.
4. Icon and colour come from one table, `STATUS_STYLE`, keyed by `check.outcome`. An unknown value uses the `not_checked` style. No other code branches on an outcome, a reason or a status, and the list an item is shown in is the list the payload put it in.
5. A quote is shown in quote styling only when its `quoted_text` is not null. Otherwise the line is `check.text`.
6. The opinion sits in a container that looks different from the checks (different background and border) under `opinion.heading`.
7. Each check line shows its receipts: source id, source version and summary.
8. Each item shows where it came from, through a `PROVENANCE_LABEL` table: `model_extracted` "extracted from the note by the model", `text_scan` "found in the note by the text scan", `proposal` "proposed by the model", `model_text` "mentioned in the model's text". The current-medications heading reads "Medications named in the note", because the scan does not judge whether a named drug is being taken.

Copy changes: in `AgentPipeline.tsx` the `drugs` messages become `"Looking up drug names..."`, `"Checking the interaction source..."`, `"Checking recorded allergies..."`, and a `final_checks` entry is added with `"Re-running every lookup on the final text..."`, `"Assembling the report from the lookups..."`. In `page.tsx` the sentence about "real FDA databases" becomes "look up drug interactions and allergies in the installed sources". `PatientInput` fetches `/api/demo/cases`; when `enabled`, it shows the bundled cases as buttons in place of the sample cases and a "Simulate an outage" select with the options none, names, interactions, guidelines.

- [ ] **Step 1: Write the failing test** in `src/backend/tests/test_frontend_contract.py`

```python
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "src"

def test_types_file_names_every_report_field():
    ts = (FRONTEND / "lib" / "reportTypes.ts").read_text(encoding="utf-8")
    for model in [InterlockedReport, ChecksSection, CheckedItem, QuoteCheck, OpinionSection,
                  PipelineLine, LockResult, Receipt, Finding, SourceInfo]:
        for field in model.model_fields:
            assert re.search(rf"\b{field}\??:", ts), f"{model.__name__}.{field}"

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
```

- [ ] **Step 2: Run it and see it fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_frontend_contract.py`
Expected: `FileNotFoundError` for `reportTypes.ts`.

- [ ] **Step 3: Implement the frontend changes**

- [ ] **Step 4: Verify**

Run (from `src/backend`): `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.
Run (from `src/frontend`): `npm run lint` then `npm run build`
Expected: both exit 0 with no type errors.

- [ ] **Step 5: Look at it**

Start the backend from `src/backend` with `DEMO_MODE=true SOURCES_OFFLINE=true venv/Scripts/python.exe -m uvicorn app.main:app --port 8002`, and the frontend from `src/frontend` with `NEXT_PUBLIC_WS_URL=ws://localhost:8002/ws/agent npm run dev`. Run each bundled case. Check: held items come before released ones; the opinion container is visibly different; the over-claiming sentence in `model-overclaims` appears only inside the opinion container; switching the outage select changes the affected lines to "NOT CHECKED"; the downloaded Markdown shows the same statuses. Stop both servers afterwards.

- [ ] **Step 6: Commit**

```bash
git add -A src/frontend src/backend/tests/test_frontend_contract.py
git commit -m "feat(frontend): interlocked report view, Markdown export, demo case picker"
```

---

### Task 16: Documentation and final verification

**Files:**
- Modify: `README.md`, `CLAUDE.md`, `docs/architecture.md`

- [ ] **Step 1: Update `README.md`**

Replace the claims about drug-interaction checking against OpenFDA and RxNorm (the overview line, the numbered feature, the pipeline diagram labels, the timing row and the "Drug Data" row) with a description of the lock pass and its sources. Add a section "Key interlock" containing: the owner's sentence from spec section 1; the three kinds of line; how to run the proof suite (`venv/Scripts/python.exe -m pytest tests/interlock`), the setup (`venv/Scripts/python.exe scripts/setup_sources.py`, with the note that DDInter data is non-commercial and is never committed) and a demo case (`scripts/run_demo_case.py`); that FHIR, CDS Hooks and MCP are switched off; and, verbatim, the six bullets of spec section 8 under the heading "What this does not prove", plus one bullet: "A pair is cleared only when the installed DDInter files can be shown to hold every listed interaction for at least one of the two drugs. That rests on an inference about how the files were cut, cross-checked against each drug's ATC code." Include the NLM attribution sentence.

- [ ] **Step 2: Update `CLAUDE.md` and `docs/architecture.md`**

`CLAUDE.md`: in the layout, replace the `drug_interactions.py` line with `app/interlock/`, `app/sources/`, `app/agent/checks.py`, `app/agent/assembler.py` and `tests/interlock/`; mark `fhir_adapter.py`, `cds_hooks.py` and `mcp_server.py` as switched off; change the error-handling convention to "degrade to `not_checked`, never to a clean-looking result"; add the convention "model-facing types carry no status, receipt or source fields; the report is assembled by code". `docs/architecture.md`: add one paragraph at the top pointing to the spec and stating that the report is assembled by code after a final lock pass.

- [ ] **Step 3: Run everything**

Run (from `src/backend`): `venv/Scripts/python.exe -m pytest tests`
Expected: exit code 0.
Run: `venv/Scripts/python.exe -m pytest tests/interlock`
Expected: exit code 0.
Run: `venv/Scripts/python.exe -c "import tracks.arbitrated.run_arbitrated, tracks.iterative.run_iterative, tracks.rag_variants.run_variants, validation.run_validation, app.main"`
Expected: exit code 0.
Run (from `src/frontend`): `npm run build`
Expected: exit code 0.
Run (from the repo root): `git status --short`
Expected: only the three documentation files are modified; nothing under `src/backend/data/sources/` is listed.

- [ ] **Step 4: Commit, with the test disposition list in the message body**

```bash
git add README.md CLAUDE.md docs/architecture.md
git commit -m "docs: key interlock - what it proves, what it does not, how to run it" -m "Existing tests:
- test_drug_interactions.py (3 tests): deleted with the tool. An unreachable source is now covered, more strictly, by tests/interlock/test_fault_matrix.py; the adverse-event co-reporting signal was dropped by design; the retired endpoint's parser no longer exists.
- test_synthesis_caveats.py (3 tests): moved unchanged to test_legacy_synthesis.py; they now pin the frozen copy under tracks/shared.
- test_medgemma_service.py: the response model in two tests is a local two-field model in place of CDSReport; assertions unchanged.
- test_eval_safety.py, test_eval_synthesis_faithfulness.py, test_eval_drug_interactions.py, test_fuzzy_match.py: import path of the legacy report types only.
- All other existing tests: unchanged."
```

- [ ] **Step 5: Report what is left for the owner**

State in the hand-off: the test disposition list above; that one live run against the real model is still owed and needs the GPU endpoint switched on; that the setup installed all fourteen DDInter files, six of which the site serves but does not list (the owner's decision); and any name added to `SCAN_STOPLIST` in Task 13.

---

## Amendments after the whole-branch review (2026-12-12)

The whole-branch review (398bc69..78d6202) found no Critical issue. These rules were added in one fix wave; each is binding in the same way as the task text above.

1. **A repaired parse is not a reliable patient list.** `patient_list_reliable` is true only when the parse returned a structured profile *and* the answer was not repaired from truncated JSON (`parsed.structured and not parsed.may_be_incomplete`). Otherwise every interaction and allergy check that is not flagged reads `PATIENT_LIST_UNRELIABLE`.
2. **The assembler checks the comparison set of a clear interaction result.** For a `CLEAR` interaction result on item X, every other item Y the report prints must be accounted for: if Y has at least one key that X does not have, Y's item id must be in X's `compared_item_ids`; if Y has no keys and a name that is not blank, X cannot be clear. An item with a blank name, or whose keys are all among X's, has nothing to compare. A result that fails this is replaced by `NO_VALID_RECEIPT`. `assert_interlock_invariants` asserts the same property.
3. **The Markdown export never prints a model-written or note-written value as live Markdown or HTML outside the opinion quote.** In the checks part, every as-written value (item names as written, allergies as written, a cited guideline id as written) is printed as a code span whose backtick fence is longer than any run of backticks in the value. Inside the opinion blockquotes, `<` and `[` are backslash-escaped, so quoted model text cannot produce HTML, a link or an image. A quote heading that falls back to the id the model cited says so, on the page and in the export.
4. **The page and the export show what each interaction check was compared against.** Under an interaction check: "Compared against: ..." for `compared_item_ids` and "Not compared: ..." for `unchecked_item_ids`, with names taken from the report's own items (directory names when the item has them, otherwise the as-written value, marked as written).
5. **The RxNav standing line says where drug classes come from.** It ends with: "Drug classes are what RxClass lists under its MED-RT contraindicated-class and DailyMed chemical-structure relations; a drug that belongs to a class can be missing from them."
6. **README known limits** gain the class-allergy measurement of 2026-12-12 (penicillins and cephalosporins flagged; sulfasalazine, glipizide, glyburide, dapsone and the sulfonamide-containing protease inhibitors read clear against a recorded sulfa allergy), the limits of the allergy text scan, the RxNorm version label on cached answers, and the literal nature of the quote check.

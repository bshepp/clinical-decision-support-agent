# Development Log — CDS Agent

> Chronological record of the build process, problems encountered, and solutions applied.

---

## Phase 1: Project Scaffolding

### Decision: Track Selection

Chose the **Agentic Workflow Prize** track ($10K) for the MedGemma Impact Challenge. The clinical decision support use case maps perfectly to an agentic architecture — multiple specialized tools orchestrated by a central agent.

### Architecture Design

Designed a 5-step sequential pipeline:

1. Parse patient data (LLM)
2. Clinical reasoning / differential diagnosis (LLM)
3. Drug interaction check (external APIs)
4. Guideline retrieval (RAG)
5. Synthesis into CDS report (LLM)

**Key design choices:**
- **Custom orchestrator** instead of LangChain — simpler, more transparent, no framework overhead
- **WebSocket streaming** — clinician sees each step execute in real time (critical for trust)
- **Pydantic v2 everywhere** — all inter-step data is strongly typed

### Backend Scaffold

Built the FastAPI backend from scratch:

- `app/main.py` — FastAPI app with CORS, router includes, lifespan
- `app/config.py` — Pydantic Settings from `.env`
- `app/models/schemas.py` — All domain models (~238 lines, 10+ Pydantic models)
- `app/agent/orchestrator.py` — 5-step pipeline (267 lines)
- `app/services/medgemma.py` — LLM service wrapping OpenAI SDK
- `app/tools/` — 5 tool modules (one per pipeline step)
- `app/api/` — 3 route modules (health, cases, WebSocket)

### Frontend Scaffold

Built the Next.js 14 frontend:

- `PatientInput.tsx` — Text area + 3 pre-loaded sample cases
- `AgentPipeline.tsx` — Real-time 5-step status visualization
- `CDSReport.tsx` — Final report renderer
- `useAgentWebSocket.ts` — WebSocket hook for real-time updates
- `next.config.js` — API proxy to backend

---

## Phase 2: Integration & Bug Fixes

### Bug: Gemma System Prompt 400 Error

**Problem:** The first LLM call failed with HTTP 400. Gemma models via the Google AI Studio OpenAI-compatible endpoint do not support `role: "system"` messages — a fundamental difference from OpenAI's API.

**Solution:** Modified `medgemma.py` to detect system messages and fold them into the first user message with a `[System Instructions]` prefix. All pipeline steps now work correctly.

**File changed:** `src/backend/app/services/medgemma.py`

### Bug: RxNorm API — `rxnormId` Is a List

**Problem:** The drug interaction checker crashed when querying RxNorm. The NLM API returns `rxnormId` as a **list** (e.g., `["12345"]`), not a scalar string. The code assumed a string.

**Solution:** Added type checking — if `rxnormId` is a list, take the first element; if it's a string, use directly.

**File changed:** `src/backend/app/tools/drug_interactions.py`

### Bug: OpenAI SDK Version Mismatch

**Problem:** `openai==1.0.0` had breaking API changes compared to the code written for the older API pattern.

**Solution:** Pinned to `openai==1.51.0` in `requirements.txt`, which is compatible with both the modern SDK API and the Google AI Studio OpenAI-compatible endpoint.

**File changed:** `src/backend/requirements.txt`

### Bug: Port 8000 Zombie Processes

**Problem:** Previous server instances left zombie processes holding port 8000. New `uvicorn` instances couldn't bind.

**Solution:** Switched to port 8002 for development. Updated `next.config.js` and `useAgentWebSocket.ts` to proxy to 8002.

**Files changed:** `src/frontend/next.config.js`, `src/frontend/src/hooks/useAgentWebSocket.ts`

---

## Phase 3: First Successful E2E Test

### Test Case: Chest Pain / ACS

Submitted a 62-year-old male with crushing substernal chest pain, diaphoresis, HTN, on lisinopril + metformin + atorvastatin.

**Results — all 5 steps passed:**

| Step | Duration | Outcome |
|------|----------|---------|
| Parse | 7.8 s | Correct structured extraction |
| Reason | 21.2 s | ACS as top differential (correct) |
| Drug Check | 11.3 s | Queried all 3 medications |
| Guidelines | 9.6 s | Retrieved ACS/chest pain guidelines |
| Synthesis | 25.3 s | Comprehensive report with recommendations |

This was the first end-to-end success. Total pipeline: ~75 seconds.

---

## Phase 4: Project Direction Shift

### Decision: From Competition to Real Application

After achieving the first successful E2E test, made the decision to shift focus from "winning a competition" to "building a genuinely important medical application." The clinical decision support problem is real and impactful regardless of competition outcomes.

This shift influenced subsequent work — emphasis on:
- Comprehensive clinical coverage (more specialties, more guidelines)
- Thorough testing (not just demos)
- Proper documentation

---

## Phase 5: RAG Expansion

### Guideline Corpus: 2 → 62

The initial RAG system had only 2 minimal fallback guidelines. Expanded to a comprehensive corpus:

- **Created:** `app/data/clinical_guidelines.json` — 62 guidelines across 14 specialties
- **Updated:** `guideline_retrieval.py` — loads from JSON, stores specialty/ID metadata in ChromaDB
- **Sources:** ACC/AHA, ADA, GOLD, GINA, IDSA, ACOG, AAN, APA, AAP, ACR, ASH, KDIGO, WHO, USPSTF

### ChromaDB Rebuild

Had to kill locking processes holding the ChromaDB files before rebuilding. After clearing locks, ChromaDB successfully indexed all 62 guidelines with `all-MiniLM-L6-v2` embeddings (384 dimensions).

---

## Phase 6: Comprehensive Test Suite

### RAG Quality Tests (30 queries)

Created `test_rag_quality.py` with 30 clinical queries, each mapped to an expected guideline ID:

- **Result: 30/30 passed (100%)**
- Average relevance score: 0.639
- Every query returned the correct guideline as the #1 result
- All 14 specialty categories achieved 100% pass rate

### Clinical Test Cases (22 scenarios)

Created `test_clinical_cases.py` with 22 diverse clinical scenarios:

- Covers 14+ specialties (Cardiology, EM, Endocrinology, Neurology, Pulmonology, GI, ID, Psych, Peds, Nephrology, Toxicology, Geriatrics)
- Each case has: clinical vignette, expected specialty, validation keywords
- Supports CLI flags: `--case`, `--specialty`, `--list`, `--report`, `--quiet`

---

## Phase 7: Documentation

Performed comprehensive documentation audit. Found:
- README was outdated (wrong port, missing test info, incomplete structure tree)
- Architecture doc lacked implementation specifics (RAG details, Gemma workaround, timing)
- Writeup draft was 100% TODO placeholders
- No test results documentation existed
- No development log existed

Rewrote/created all documentation:
- **README.md** — Complete rewrite with results, RAG corpus info, updated structure, corrected setup
- **docs/architecture.md** — Updated with actual implementation details, timing, config, limitations
- **docs/test_results.md** — New file documenting all test results and reproduction steps
- **DEVELOPMENT_LOG.md** — This file
- **docs/writeup_draft.md** — Filled in with actual project information *(note: this file is not present in the repo — it was never committed / since removed)*

---

## Phase 8: Conflict Detection Feature

### Design Decision: Drop Confidence Scores, Add Conflict Detection

During review, identified that the system's "confidence" was just the LLM picking a label (LOW/MODERATE/HIGH) — not a calibrated score. Composite numeric confidence scores were considered and **rejected** because:
- Uncalibrated confidence values are dangerous (clinician anchoring bias)
- No training data exists to calibrate outputs
- A single number hides more than it reveals

**Instead, added Conflict Detection** — a new pipeline step that compares guideline recommendations against the patient's actual data to identify specific, actionable gaps. This provides direct patient safety value without requiring calibration.

### Implementation

**New models added to `schemas.py`:**
- `ConflictType` enum — 6 categories: omission, contradiction, dosage, monitoring, allergy_risk, interaction_gap
- `ClinicalConflict` model — Each conflict has: type, severity, guideline_source, guideline_text, patient_data, description, suggested_resolution
- `ConflictDetectionResult` — List of conflicts + summary + guidelines_checked count
- `conflicts` field added to `CDSReport`
- `conflict_detection` field added to `AgentState`

**New tool: `conflict_detection.py`:**
- Takes patient profile, clinical reasoning, drug interactions, and guidelines
- Uses MedGemma at low temperature (0.1) for safety-critical analysis
- Returns structured `ConflictDetectionResult` with specific, actionable conflicts
- Graceful degradation: returns empty if no guidelines available

**Pipeline changes (`orchestrator.py`):**
- Pipeline expanded from 5 to 6 steps
- New Step 5: Conflict Detection (between guideline retrieval and synthesis)
- Synthesis (now Step 6) receives conflict data and prominently includes it in the report

**Synthesis changes (`synthesis.py`):**
- Accepts `conflict_detection` parameter
- New "Conflicts & Gaps" section in synthesis prompt
- Fallback: copies detected conflicts directly into report if LLM doesn't populate the structured field

**Frontend changes (`CDSReport.tsx`):**
- New "Conflicts & Gaps Detected" section with high visual prominence
- Red border container, severity-coded left-accent cards (critical=red, high=orange, moderate=yellow, low=blue)
- Side-by-side "Guideline says" vs "Patient data" comparison
- Green-highlighted suggested resolutions
- Positioned immediately after drug interactions for maximum visibility

**Files created:** `src/backend/app/tools/conflict_detection.py` (1 new file)
**Files modified:** `schemas.py`, `orchestrator.py`, `synthesis.py`, `CDSReport.tsx` (4 files)

---

## Dependency Inventory

The pinned versions live in `src/backend/requirements.txt` and `src/frontend/package.json`. Dependabot proposes updates every month (see the entry for 2026-12-27 to 2027-01-01), so a list of exact versions here would go stale. The tables say what each package is for.

### Python Backend (`requirements.txt`)

| Package | Purpose |
|---------|---------|
| fastapi | Web framework |
| uvicorn | ASGI server |
| websockets | WebSocket support |
| pydantic-settings | Settings management (brings in pydantic, which the data models use) |
| python-dotenv | .env file loading |
| openai | LLM API client (OpenAI-compatible) |
| httpx | Async HTTP client (API calls) |
| chromadb | Vector database for RAG |
| sentence-transformers | Embedding model |
| transformers | HuggingFace transformers |
| torch | PyTorch (sentence-transformers dependency; Docker and CI take the CPU-only build) |
| python-multipart | FastAPI's form parser |

`requirements-dev.txt` adds pytest and pytest-asyncio for the offline test suite.

### Frontend (`package.json`)

| Package | Purpose |
|---------|---------|
| next 16.x | React framework |
| react 19.x | UI library |
| typescript 7.x | Type safety |
| tailwindcss 3.x | Styling |

---

## Environment Configuration

All config via `.env` (template in `.env.template`):

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `MEDGEMMA_API_KEY` | Yes | — | HuggingFace API token or Google AI Studio API key |
| `MEDGEMMA_BASE_URL` | No | `""` (empty) | LLM endpoint (HF Endpoint URL/v1 or Google AI Studio URL) |
| `MEDGEMMA_MODEL_ID` | No | `google/medgemma-27b-text-it` | Model identifier (`tgi` for HF Endpoints, or full model name) |
| `MEDGEMMA_REQUEST_TIMEOUT_SECONDS` | No | `120` | Per-call HTTP timeout on the LLM client |
| `HF_TOKEN` | No | `""` | HuggingFace token for dataset downloads |
| `CHROMA_PERSIST_DIR` | No | `./data/chroma` | ChromaDB storage |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | RAG embeddings |
| `AGENT_TIMEOUT_SECONDS` | No | `180` | Full-pipeline wall-clock timeout (seconds) |
| `AGENT_STEP_TIMEOUT_SECONDS` | No | `150` | Hard per-step wall-clock cap (seconds) |
| `PRIVACY_MODE` | No | `false` | `true` for public/open-web deploys — disables case retention/retrieval, redacts model output from logs |
| `CASE_TTL_SECONDS` | No | `300` | TTL for in-memory cases when `PRIVACY_MODE=true` |
| `ADMIN_API_KEY` | No | `""` (empty) | Gates `GET /api/feedback` + `GET /api/cases/` (disabled when empty; header `X-Admin-Key` when set) |
| `FEEDBACK_FILE` | No | `""` (temp default) | Feedback persistence path (client IP is not stored) |

> **Note:** `MAX_GUIDELINES` was previously listed here but is **not** implemented in code — RAG retrieval uses a hardcoded `n_results=5`. The env var was also renamed from `AGENT_TIMEOUT`/120 to `AGENT_TIMEOUT_SECONDS`/180.

---

## Phase 9: External Dataset Validation Framework

### Motivation

Internal tests (RAG quality, clinical cases) are useful but don't measure diagnostic accuracy against ground truth. Added a validation framework to test the full pipeline against real-world clinical datasets with known correct answers.

### Datasets Evaluated

| Dataset | Source | What It Tests |
|---------|--------|---------------|
| **MedQA (USMLE)** | HuggingFace — `GBaker/MedQA-USMLE-4-options` | Diagnostic accuracy (1,273 USMLE-style questions with verified answers) |
| **MTSamples** | GitHub — `socd06/medical-nlp` | Parse quality & field completeness on real medical transcription notes |
| **PMC Case Reports** | PubMed E-utilities (esearch + efetch) | Diagnostic accuracy on published case reports with known diagnoses |

### Architecture

Created `src/backend/validation/` package:

- **`base.py`** — Core framework: `ValidationCase`, `ValidationResult`, `ValidationSummary` dataclasses. `run_cds_pipeline()` invokes the Orchestrator directly (no HTTP server needed). Includes `fuzzy_match()` token-overlap scorer and `diagnosis_in_differential()` checker.
- **`harness_medqa.py`** — Downloads JSONL from HuggingFace, extracts clinical vignettes (strips question stems), scores top-1/top-3/mentioned diagnostic accuracy.
- **`harness_mtsamples.py`** — Downloads CSV, filters to relevant specialties, stratified sampling. Scores parse success, field completeness, specialty alignment, has_differential, has_recommendations.
- **`harness_pmc.py`** — Uses NCBI E-utilities with 20 curated queries across specialties. Extracts diagnosis from article titles via regex patterns. Scores diagnostic accuracy.
- **`run_validation.py`** — Unified CLI: `python -m validation.run_validation --all --max-cases 10`. Supports `--fetch-only`, `--no-drugs`, `--no-guidelines`, `--seed`, `--delay`.

### Problems Solved

1. **MedQA URL 404:** Original GitHub raw URL was stale. Fixed to HuggingFace direct download.
2. **MTSamples URL 404:** Original mirror was down. Found working mirror at `socd06/medical-nlp`.
3. **PMC fetcher returned 0 cases:** PubMed API worked, but title regex patterns didn't match common formats like "X: A Case Report." Added 3 new title patterns and fixed query-based fallback extraction.
4. **`datetime.utcnow()` deprecation:** Replaced with `datetime.now(timezone.utc)` throughout.
5. **Pipeline time display bug:** `print_summary` showed time metrics as percentages. Fixed by reordering type checks.

### Initial Results (Smoke Test)

Ran 3 MedQA cases through the full pipeline:
- **Parse success:** 100% (3/3)
- **Top-1 diagnostic accuracy:** 66.7% (2/3)
- **Avg pipeline time:** ~94 seconds per case

Full validation runs (50–100+ cases) are planned for the next session.

**Files created:** `validation/__init__.py`, `validation/base.py`, `validation/harness_medqa.py`, `validation/harness_mtsamples.py`, `validation/harness_pmc.py`, `validation/run_validation.py`  
**Files modified:** `.gitignore` (added `validation/data/` and `validation/results/`)

---

## Phase 11: MedGemma HuggingFace Dedicated Endpoint

### Motivation

The competition requires using HAI-DEF models (MedGemma). Google AI Studio served `gemma-3-27b-it` for development, but for the final submission we needed the actual `google/medgemma-27b-text-it` model. HuggingFace Dedicated Endpoints provide an OpenAI-compatible TGI server with scale-to-zero billing.

### Deployment

- **Endpoint name:** `medgemma-27b-cds`
- **Model:** `google/medgemma-27b-text-it`
- **Instance:** 1× NVIDIA A100 80 GB (AWS `us-east-1`)
- **Container:** Text Generation Inference (TGI) with `DTYPE=bfloat16`
- **Scale-to-zero:** Enabled (15 min idle timeout)
- **Cost:** ~$2.50/hr when running

### Key Configuration

After initial deployment, the default TGI token limits (`MAX_INPUT_TOKENS=4096`) caused 422 errors on longer synthesis prompts. Updated endpoint environment:

- `MAX_INPUT_TOKENS=12288`
- `MAX_TOTAL_TOKENS=16384`

Also reduced per-step `max_tokens` to stay within limits:
- `patient_parser.py`: 1500
- `clinical_reasoning.py`: 3072
- `conflict_detection.py`: 2000
- `synthesis.py`: 3000

### Code Changes

- **`medgemma.py`:** Updated to send `role: "system"` natively (TGI supports it), with automatic fallback to folding system prompt into user message for Google AI Studio compatibility.
- **`.env`:** Updated `MEDGEMMA_BASE_URL` to HF endpoint URL, `MEDGEMMA_API_KEY` to HF token, `MEDGEMMA_MODEL_ID=tgi`.
- **`.env.template`:** Updated with MedGemma model name and HF Endpoint instructions.

### Verification

Single-case test: Chikungunya question → correct diagnosis appeared at rank 5 in differential. All 6 pipeline steps completed in 281s.

**Deployment guide:** `docs/deploy_medgemma_hf.md`

---

## Phase 12: 50-Case MedQA Validation

### Setup

Ran 50 MedQA (USMLE) cases through the full pipeline using the MedGemma HF Endpoint:

```bash
cd src/backend
python -m validation.run_validation --medqa --max-cases 50 --seed 42 --delay 2
```

### Results

| Metric | Value |
|--------|-------|
| Cases run | 50 |
| Pipeline success | 94% (47/50) |
| Top-1 diagnostic accuracy | 36% |
| Top-3 diagnostic accuracy | 38% |
| Differential accuracy | 10% |
| Mentioned in report | 38% |
| Avg pipeline time | 204 s/case |
| Total run time | ~60 min |

### Question Type Breakdown

Used `analyze_results.py` to categorize the 50 cases:

| Type | Count | Mentioned | Differential |
|------|-------|-----------|-------------|
| Diagnostic | 36 | 14 (39%) | 5 (14%) |
| Treatment | 6 | — | — |
| Pathophysiology | 6 | — | — |
| Statistics | 1 | — | — |
| Anatomy | 1 | — | — |

### Key Observations

1. **MedQA includes many non-diagnostic questions** (treatment, mechanism, stats) that the CDS pipeline is not designed to answer — it generates differential diagnoses, not multiple-choice answers.
2. **On diagnostic questions specifically**, 39% mentioned accuracy is reasonable for a pipeline that wasn't optimized for exam-style questions.
3. **Pipeline failures (3/50)** were caused by the HF endpoint scaling to zero mid-run. The `--resume` flag successfully continued from the checkpoint.
4. **Improved clinical reasoning prompt** to demand disease-level diagnoses rather than symptom categories (e.g., "Chikungunya" not "viral arthritis").

### Infrastructure Improvements

- **Incremental JSONL checkpoints:** Each case result is appended to `medqa_checkpoint.jsonl` as it completes.
- **`--resume` flag:** Skips already-completed cases, enabling graceful recovery from endpoint failures.
- **`check_progress.py`:** Utility to monitor checkpoint progress during long runs.
- **`analyze_results.py`:** Categorizes MedQA results by question type for more meaningful accuracy analysis.
- **Unicode fixes:** Replaced box-drawing characters (`╔═╗║╚╝`) and symbols (`✓✗─`) with ASCII equivalents for Windows console compatibility.

**Files created:** `validation/analyze_results.py`, `validation/check_progress.py` *(note: neither file is present in the repo — they were never committed / since removed; `analyze_results.py` and `check_progress.py` referenced above and in the question-type breakdown are likewise absent)*  
**Files modified:** `validation/base.py`, `validation/harness_medqa.py`, `validation/run_validation.py`, `app/tools/clinical_reasoning.py`, `app/tools/synthesis.py`, `app/tools/conflict_detection.py`, `app/tools/patient_parser.py`

---

## Phase 10: Final Documentation Audit & Cleanup

Performed a full accuracy audit of all 5 documentation files and `test_e2e.py`.

**Issues found and fixed:**
- README.md: step count said "5" in E2E table (fixed to 6), missing Conflict Detection row, missing `validation/` in project structure, missing validation section and test commands
- architecture.md: Design Decision #1 said "5-step" (fixed to 6), Decision #4 said "Gemma in two roles" (fixed to four), no validation framework section
- test_results.md: no external validation section, stale line count for test_e2e.py
- DEVELOPMENT_LOG.md: Phase 7 said "(Current)", missing Phase 9 for validation framework
- writeup_draft.md: referenced "confidence levels" (removed earlier), placeholder links, no validation methodology
- test_e2e.py: no assertions on step count or conflict_detection step

**Created:** `TODO.md` in project root with next-session action items for easy pickup by future contributors or AI instances. *(note: `TODO.md` is not present in the repo — it was never committed / since removed. `writeup_draft.md`, referenced above, is likewise absent.)*

---

## 2026-05-29 — Safety, privacy & eval-integrity hardening

A focused hardening pass across the agentic safety core, the PHI/feedback surface, and the validation/eval machinery.

**Drug-interaction safety**
- Fixed a **silent false-negative**: the NLM RxNav pairwise interaction API was retired (HTTP 404 since Jan 2024), but the tool had been reporting "0 interactions". It now detects the dead source, flags pairwise screening as **unavailable**, and emits a manual-review caveat.
- Relabeled the OpenFDA path as an adverse-event **co-occurrence signal only**, not a confirmed interaction.

**Privacy & endpoint lockdown**
- Locked down the unauthenticated PHI/feedback read endpoints: `GET /api/feedback` and `GET /api/cases/` are now **admin-gated** (`ADMIN_API_KEY` + `X-Admin-Key` header) and disabled by default.
- Case IDs are now full UUIDs; the client IP is no longer stored with feedback.
- Added `PRIVACY_MODE` (disables case retention/retrieval + redacts model output from logs) and `CASE_TTL_SECONDS` for public/open-web deploys.

**Eval integrity**
- Fixed the accuracy-inflating `fuzzy_match()` (it previously over-counted via substring matching) — prior diagnostic accuracy numbers (incl. the 50-case MedQA figures) are now flagged as inflated and pending regeneration.
- Fixed a `run_validation --regression` crash.
- Corrected the MedQA-5 baseline/labeling (it currently reuses the 4-option data, so it is excluded from `--all`).

**Robustness**
- Added `finish_reason` / `None`-content guards in the MedGemma service plus a truncation caveat in synthesis.
- Added per-call (`MEDGEMMA_REQUEST_TIMEOUT_SECONDS`) and per-step (`AGENT_STEP_TIMEOUT_SECONDS`) timeouts so a hung endpoint can't stall REST/WS/MCP/FHIR requests.

**Benchmarks & evals**
- Rebuilt `validation/upgrade_benchmark.py` as a paired **McNemar A/B** (targetable at MedGemma 1.5 4B) to evidence that "upgrading to the latest" regresses text reasoning.
- Added 6 new tool/safety eval modules under `validation/`: `eval_metrics.py`, `eval_drug_interactions.py`, `eval_synthesis_faithfulness.py`, `eval_calibration.py`, `eval_rag.py`, `eval_safety.py` (surfaced via `--rag-quality`, `--ddi-eval`, `--safety`).
- Expanded the offline test suite under `src/backend/tests/` from ~32 to ~60 tests (pytest).

> New real result (2026-05-29): RAG retrieval quality (local ChromaDB, all-MiniLM-L6-v2, 12 gold query→guideline judgments, k=5): recall@5 = 1.00, nDCG@5 = 0.969, MRR = 0.958, precision@5 = 0.20, no-relevant-returned rate = 0.00. See `docs/test_results.md`.

---

## 2026-12-12: Key interlock

The report the model used to write was replaced by a report that code assembles. The model proposes. A proposed medication is released only when its lookups come back clear. If a lookup flags it or cannot be done, it is held.

- **Design and plan:** `docs/superpowers/plans/2026-11-30-key-interlock.md`.
- **Locks (`app/interlock/`):** lock types with fixed wording, a deterministic text scan for drug names and allergies, and the interaction, allergy and quote locks. A lock never reads "clear" without its lookup.
- **Sources (`app/sources/`):** a DDInter interaction index built by a setup script, an NLM RxNav drug directory with a disk cache, the guideline corpus as a quote source, and a registry.
- **Pipeline:** seven steps. Synthesis writes the model's opinion only. The last step, `final_checks`, runs every lock on the final text, and a default-deny assembler builds the report.
- **Proof suite (`tests/interlock/`):** a lying model, a canary, a schema walk, broken sources and a fault matrix.
- **Demo mode:** bundled scripted cases that need no model endpoint, with a switch that simulates a source outage.
- **Frontend:** the interlocked report view, a Markdown export and a demo case picker.
- **Switched off:** FHIR, CDS Hooks and the MCP server ship switched off.

The README section "Key interlock" says what this proves and what it does not. Sections of this log and of the other docs written before this date describe the earlier six-step pipeline.

---

## 2026-12-27 to 2027-01-01: Dependencies, CI, hosted sources and a new page

**Dependencies (pull request #3)**
- Frontend: Next.js 14 to 16 and React 18 to 19.
- Backend: `requirements.txt` became the one list of versions, and every pin moved to a current release (among them openai 1.51 to 3.76, chromadb 0.5.7 to 1.5.9, transformers 4.45 to 5.27 and torch 2.4 to 2.16). The Dockerfile installs from it.
- The image moved to Python 3.13 and Node.js 24, with the CPU-only build of torch.
- GitHub's dependency alerts went to zero. Eight chromadb alerts were dismissed as not applicable: they concern the chromadb server, and this project uses chromadb only as an embedded client.

**Docker health check (#4)**
- The health check asked for a route that does not exist. It now asks for `/api/health/config`.

**Sources for a hosted demo (#5)**
- DDInter data is non-commercial. It is never committed and never built into an image.
- `app/sources/archive.py` packs the installed sources into one file. A hosted container installs them from a private address when it starts.
- The download is https only, checked against a pinned sha256, limited to an allow-list of file names, and never overwrites a file. On any failure the medication checks read "not checked".
- Settings: `SOURCES_ARCHIVE_URL`, `SOURCES_ARCHIVE_SHA256` and `SOURCES_ARCHIVE_TOKEN`.

**Continuous integration (#6)**
- `.github/workflows/ci.yml` runs on every pull request and every push to `master`: the offline backend tests on Python 3.13, and the frontend type-check and build on Node.js 24.
- Model downloads are blocked during the tests. A skipped test fails the run.
- It needs no secret, no model endpoint and no installed sources.
- The offline suite stood at 542 tests at that point.

**Page redesign (#7)**
- The safety warning is a full-width red bar at the top of the page, headed "NOT FOR CLINICAL USE". From tablet width up it stays in view while the page scrolls.
- No emoji. Icons are inline SVGs. Surfaces are neutral, and colour is kept for status.
- The report is restyled only. Its wording and order are unchanged.

**Dependabot (#8 to #11)**
- Security-fix pull requests are switched on. `.github/dependabot.yml` adds monthly update pull requests for the backend, the frontend and the CI actions, with a 7-day wait on new releases.
- Its first two updates are merged: TypeScript 5.9 to 7.1 and tailwind-merge 2 to 3. TypeScript 7 removed the `es5` target, so `tsconfig.json` now says `ES2017`.
- `clsx` and `tailwind-merge` were then removed. Nothing imported them.

**Audit fixes (#13)**
- In privacy mode, a case that had been dropped for its age could come back when its run finished. It came back with no timestamp, so it stayed in memory until a restart. A case is now stored once, with its timestamp (`app/api/cases.py`).
- The pipeline task is kept referenced until it finishes, so it cannot be garbage-collected part-way.
- `tests/test_case_retention.py` covers both. The offline suite is at 545 tests.
- The docs give the backend port as 8002 everywhere and name the frontend components that exist.
- `tsconfig.tsbuildinfo` is no longer tracked.

**Checked against the real model**
- One run on 2026-12-29 against the MedGemma endpoint. The bundled warfarin case completed all seven steps in 243 seconds, and all three of the model's proposals were held on listed interactions.
- Every other check that week used demo mode or the offline tests.

**Not done yet**
- The Hugging Face Space still runs the February 2026 version. None of the above is deployed there.
- The results sections of the README and `docs/test_results.md`, and `space/README.md`, still describe the six-step pipeline and its accuracy figures. The 2026-05-29 entry already marks those figures as inflated.

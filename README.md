# Clinical Decision Support Agent

> An agentic clinical decision support system powered by MedGemma 27B that parses patient cases, generates differential diagnoses, retrieves clinical guidelines, detects care gaps, and then runs every proposed medication through lookups in reference data, in ordinary code, before the report is assembled — all in real time.

**App demo:** Available upon request  
**Video demo:** [Watch on YouTube](https://youtu.be/7ycHK7sjrRY)  
**Origin:** Built for the [MedGemma Impact Challenge](https://www.kaggle.com/competitions/med-gemma-impact-challenge) (Kaggle / Google Research).

### Model choice

The production model is `google/medgemma-27b-text-it` (MedGemma 1, 27B, text-only) — a deliberate choice. The latest release, MedGemma 1.5 (Jan 13 2026), is **only** a 4B *multimodal* model (`google/medgemma-1.5-4b-it`); there is no 1.5 27B-text variant, and Google recommends keeping the 27B model for complex text. The 27B-text model scores MedQA 87.7 / MMLU-Med 87.0, versus MedGemma 1.5 4B at MedQA 69.1 / MMLU-Med 69.6 — so "upgrading to the latest" would *regress* text reasoning. `upgrade_benchmark.py` exists to evidence this via a paired McNemar A/B (targetable at the 4B model).

---

## What It Does

A clinician pastes a patient case. The system automatically:

1. **Parses** the free-text into structured patient data (demographics, vitals, labs, medications, history)
2. **Reasons** about the case to generate a ranked differential diagnosis with chain-of-thought transparency
3. **Checks drug interactions** with early source checks that feed the model's context only; the checks that decide anything are run again by the lock pass on the final text (see "Key interlock" below). Interactions come from DDInter, drug names from the NLM RxNav directory, allergy classes from RxClass
4. **Retrieves clinical guidelines** from a 62-guideline RAG corpus spanning 14 specialty groupings (16 raw specialty labels)
5. **Detects conflicts** between guideline recommendations and the patient's actual data — surfacing omissions, contradictions, dosage concerns, and monitoring gaps
6. **Synthesizes** the model's opinion (differential, reasoning, other suggestions), which the report always labels as unverified
7. **Runs the final checks** (`final_checks`): every lookup is re-run from scratch on the final text, then code assembles the report. Every line is `clear`, `flagged` or `not_checked`

All seven steps stream to the frontend in real time via WebSocket — the clinician sees each step execute live.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    FRONTEND (Next.js 16 + React)                    │
│  Patient Case Input  │  Agent Activity Feed  │  CDS Report View     │
└──────────────────────────┬──────────────────────────────────────────┘
                           │ REST API + WebSocket
┌──────────────────────────▼────────────────────────────────────────── ┐
│                     BACKEND (FastAPI + Python 3.13)                  │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────────┐ │
│  │                ORCHESTRATOR (7-Step Pipeline)                   │ │
│  └─┬───┬───┬───┬───┬───┬───┬───────────────────────────────────────┘ │
│    │   │   │   │   │   │   │                                         │
│  1 Parse   2 Reason   3 Drugs (early checks, for the model only)     │
│  4 Guidelines (RAG)   5 Gaps (LLM)   6 Synthesize (LLM, opinion only)│
│  7 Final checks: every lookup re-run on the final text (lock pass),  │
│    then the report is assembled by code                              │
│                                                                      │
│  Sources: DDInter files | RxNav (NLM) | RxClass | ChromaDB (local)   │
└──────────────────────────────────────────────────────────────────────┘
```

See [docs/architecture.md](docs/architecture.md) for the full design document.

---

## Key interlock

> The basic idea is a key-interlock system: the AI proposes the action, but the
> key that releases it only comes from a conventional query against a trusted
> data source. The model never holds the key itself.

The model proposes. Ordinary code (the locks, in `app/interlock/`) releases a proposed medication only after a lookup in a trusted source, and code assembles the report. The model has no way to write a status, a receipt, a source name or the wording of a check result. Its text appears in the report only under "Model opinion" and in fields marked as written by the model. Any failure (a source down, a step timing out, a name not recognised, no medication list extracted) ends in `not_checked`, never in a clean-looking result.

Every report line is one of three kinds:

- `clear`: the lookup was done and found nothing. That is all it means.
- `flagged`: the source found a problem.
- `not_checked`: the check could not be done; the line says why.

The report puts checks first (held before released), then guideline quotes, then the model's opinion in a visibly separate box, labelled as not verified by any source. It always lists what the system does not check: dose, kidney or liver adjustment, pregnancy, duplicate therapy, drug-condition contraindications and cross-reactivity between classes.

### The lock pass and its sources

The lock pass re-runs every lookup from scratch on the final text. Interactions come from DDInter, with both sides of a pair compared by RxNorm ingredient. Drug names are resolved by exact or normalized match in NLM RxNav (RxNav's `search=2`), never approximate search. Allergy classes come from RxClass. Guideline quotes are checked against the bundled guideline corpus, which holds short summaries, not the guidelines.

The interaction source, as installed on 2026-12-12: all fourteen DDInter category files, 222,662 pairs over 1,798 drugs. The DDInter 2.0 paper reports about 302,516 pairs, so this is not the whole database. 26 DDInter drug names have no RxNorm match and the 2,883 pairs that mention them are left out. A DDInter entry written as "Name (qualifier)" that has no match of its own takes the key of its bare name. Six of the fourteen files are served by the site but are not listed on its download page. A later install can differ. Every report prints this standing line itself.

A pair is covered when both drugs are in the installed files and at least one of them is a home drug (the installed files hold every row that mentions it). A covered pair with no row reads clear; a pair that is not covered reads `not_checked`; a row always flags.

### Running it

All commands run from `src/backend`.

```bash
# Proof suite: offline, no network, no model endpoint
venv/Scripts/python.exe -m pytest tests/interlock

# The whole offline suite (tests never read the installed sources or use the network)
venv/Scripts/python.exe -m pytest tests

# Setup: downloads DDInter and caches the RxNav lookups for the bundled demo cases.
# First run takes about 45 minutes (RxNav allows at most 20 requests a second);
# a rerun resumes from the cache. Exits non-zero if a download fails or a bundled
# demo case's lookups could not all be cached. This is the only step that needs the network.
venv/Scripts/python.exe -I scripts/setup_sources.py

# One demo case: warfarin-aspirin, penicillin-allergy or model-overclaims
# (optionally with --outage names|interactions|guidelines)
venv/Scripts/python.exe -I scripts/run_demo_case.py warfarin-aspirin
```

The sources are loaded once per server process, so a server started before the setup keeps saying "not installed" until it is restarted.

DDInter data is licensed for non-commercial use only. It is downloaded at setup and never committed; `src/backend/data/sources/` is git-ignored.

The Docker image holds no sources either: the image of a public deployment is treated as public. A hosted copy of the demo fetches them when it starts, as one archive kept somewhere private:

```bash
# On the machine that ran the setup, from src/backend: pack the interaction index and the
# RxNav folder into one file. It prints the sha256. Upload the file to a private place.
venv/Scripts/python.exe -m app.sources.archive pack sources.tar.gz
```

The container then needs three settings. With none of them set it fetches nothing.

| Setting | What it is |
|---------|------------|
| `SOURCES_ARCHIVE_URL` | The https address of the uploaded archive |
| `SOURCES_ARCHIVE_SHA256` | The sha256 that `pack` printed. An archive with any other sha256 is not installed |
| `SOURCES_ARCHIVE_TOKEN` | A read token for that address, kept as a secret. It is sent only to the host in the address |

`space/start.sh` runs `python -m app.sources.archive install` before the backend starts. If the download or the check fails, nothing is installed, the start-up log says why, and every medication check reads "not checked".

The demo in the browser, with no network and no model endpoint (commands for Git Bash; the PowerShell form is given beside each):

```bash
# backend
cd src/backend
DEMO_MODE=true SOURCES_OFFLINE=true venv/Scripts/python.exe -m uvicorn app.main:app --port 8002

# frontend
cd src/frontend
NEXT_PUBLIC_WS_URL=ws://localhost:8002/ws/agent npm run dev
```

PowerShell:

```powershell
# backend (from src/backend)
$env:DEMO_MODE = "true"; $env:SOURCES_OFFLINE = "true"; venv/Scripts/python.exe -m uvicorn app.main:app --port 8002

# frontend (from src/frontend)
$env:NEXT_PUBLIC_WS_URL = "ws://localhost:8002/ws/agent"; npm run dev
```

The frontend has no ESLint set up; its checks are `npx tsc --noEmit` and `npm run build`.

GitHub Actions runs the offline suite and both frontend checks on every pull request and every push to `master` (`.github/workflows/ci.yml`). A skipped test fails the run. It needs no secret, no model endpoint and no installed sources. Dependabot opens update pull requests once a month (`.github/dependabot.yml`). CI does not cover retrieval quality or a run against the real model, so check those by hand before merging an update of chromadb, sentence-transformers, transformers, torch or openai.

### Switched off

FHIR, CDS Hooks and MCP are switched off. A guard at the top of `app/api/fhir.py`, `app/tools/cds_hooks.py` and `app/mcp_server.py` refuses the import; `app/tools/fhir_adapter.py` has no guard but is unused while they are off. They are not reworked for the interlock.

### What this does not prove

- A cleared lock means one lookup, on the listed items, against one version of
  one source, found nothing. It does not mean the drug is right for the patient.
- From free text, the comparison list can be incomplete. In a real deployment it
  would come from the record.
- The drug-name list misses misspellings, abbreviations and unlisted brands.
- Sources have gaps and errors. The demo sources are public reference data.
- The diagnosis and everything in the opinion section are the model's.
- The model still decides what to propose.
- A pair is cleared only when the installed DDInter files can be shown to hold every listed interaction for at least one of the two drugs. That rests on an inference about how the files were cut, cross-checked against each drug's ATC code.

### Known limits found while building it

1. An interaction that DDInter lists only under one of the names with no RxNorm match is not found, so such a pair can read as "no interaction listed". The index file lists the unmatched names and every report counts them.
2. DDInter gives many pairs the severity "Unknown"; such a row still flags. At the install of 2026-12-12, among forty common drugs (780 pairs), 688 pairs (88%) have a row, and 396 of those rows are at level "Unknown". A released item is therefore uncommon.
3. The assembler checks that each receipt names the ingredient keys of the item it is attached to and that the lock kind matches, but it cannot tell whether an item's name and its keys belong together. Only lock code builds receipts and the model never writes them.
4. When a recorded allergy is a single drug and the class source holds no class for that drug, the allergy check compares ingredients only. A different drug of the same family is then not flagged, and its line can read clear. For example, an allergy recorded as amoxicillin does not flag ampicillin when the class source holds no class for amoxicillin, although both are penicillins.
5. An allergy entry with a note in brackets, such as "penicillin (anaphylaxis)", is not matched as written; the allergy check then reads not checked for every item that is not flagged.
6. The text scan ignores a short list of everyday words that are also drug names (each report lists them); inside allergy statements it ignores only air, today, thrive, water and lead. Four-letter brand names that are also ordinary words or names (stye, muse, tact, ella) are read as medication mentions.
7. If the model's answer has a stray unclosed bracket before an otherwise complete JSON object, the step fails instead of recovering the object.
8. One live run against the real model has not been done; it needs the GPU endpoint switched on.
9. Class allergies, measured against RxNav on 2026-12-12. With an allergy recorded as a class: all 9 common penicillins tried and 9 of the 10 ingredients RxClass lists under Penicillins are flagged (the one missed is the skin-test reagent benzylpenicilloyl polylysine); all 17 ingredients RxClass lists under Cephalosporins are flagged, and all 14 common cephalosporins tried. For Sulfonamides the class data is incomplete: sulfamethoxazole, sulfadiazine, sulfacetamide, furosemide, hydrochlorothiazide, acetazolamide and bumetanide are flagged, but sulfasalazine, glipizide, glyburide and dapsone carry class data that does not include Sulfonamides, so against a recorded sulfa allergy their line reads clear. So do the sulfonamide-containing protease inhibitors darunavir, fosamprenavir and tipranavir. Celecoxib and sumatriptan have no class data and read not checked.
10. Where the classes come from: RxClass's MED-RT "contraindicated with chemical class" and DailyMed "chemical structure" relations. The first also records drug-drug contraindications, so an allergy recorded as a single drug can flag another drug only because both list the same "contraindicated with" entry.
11. The allergy text scan reads sentences that contain an "allerg..." word and lists under an allergy heading. It does not read "hypersensitivity", "intolerance" or "adverse reaction". A no-known-allergies statement about someone else (for example in the family history) is read as the patient's.
12. A receipt shows the RxNorm version recorded at setup. An answer fetched and cached later carries the same label, and cached answers do not expire.
13. Quotes are matched literally. A quote is cleared when its words appear in the entry word for word; the entry may go on to qualify or negate them.

Drug-name and class data: This product uses publicly available data from the U.S. National Library of Medicine (NLM), National Institutes of Health, Department of Health and Human Services; NLM is not responsible for the product and does not endorse or recommend this or any other product.

For the full design and the amendments made after checking the sources, see [docs/superpowers/specs/2026-11-25-key-interlock-design.md](docs/superpowers/specs/2026-11-25-key-interlock-design.md).

---

## Verified Test Results

### Full Pipeline E2E Test (Chest Pain / ACS Case)

All 6 pipeline steps of the pre-interlock version completed successfully (the pipeline now has 7 steps; these timings predate the lock pass):

| Step | Duration | Result |
|------|----------|--------|
| Parse Patient Data | 7.8 s | Structured profile extracted |
| Clinical Reasoning | 21.2 s | ACS correctly identified as top differential |
| Drug Interaction Check | 11.3 s | Pre-interlock timing, measured when the step queried OpenFDA / RxNorm; the lock pass has not been timed |
| Guideline Retrieval (RAG) | 9.6 s | Relevant cardiology guidelines retrieved |
| Conflict Detection | ~5 s | Guideline vs patient data comparison for omissions, contradictions, monitoring gaps |
| Synthesis | 25.3 s | Comprehensive CDS report generated |

### RAG Retrieval Quality Test

**30 / 30 queries passed (100%)** across all 14 specialties:

| Metric | Value |
|--------|-------|
| Queries tested | 30 |
| Pass rate | 100% (30/30) |
| Avg relevance score | 0.639 |
| Min relevance score | 0.519 |
| Max relevance score | 0.765 |
| Top-1 accuracy | 100% (correct guideline ranked #1 for every query) |

Full results: [docs/test_results.md](docs/test_results.md)

### Clinical Test Suite

22 comprehensive clinical scenarios covering: ACS, AFib, heart failure, stroke, sepsis, anaphylaxis, polytrauma, DKA, thyroid storm, adrenal crisis, massive PE, status asthmaticus, GI bleeding, pancreatitis, status epilepticus, meningitis, suicidal ideation, neonatal fever, pediatric dehydration, hyperkalemia, acetaminophen overdose, and elderly polypharmacy with falls.

### External Dataset Validation

A validation framework tests the pipeline against real-world clinical datasets. The repo ships **8 dataset harnesses** plus adversarial and regression suites:

| Dataset | Source | What It Tests |
|---------|--------|---------------|
| **MedQA (USMLE 4-option)** | HuggingFace | Diagnostic accuracy — does the top differential match the correct answer? |
| **MedQA-5** | HuggingFace | 5-option variant — *currently uses the same 4-option data (a genuine 5-option set is not wired), so it is **not** auto-run under `--all`* |
| **MedMCQA** | HuggingFace | Indian medical-entrance MCQs |
| **PubMedQA** | HuggingFace | Biomedical yes/no/maybe questions |
| **MMLU-Medical** | HuggingFace | 6 medical MMLU subtasks |
| **HeadQA** | HuggingFace | Spanish healthcare-exam questions |
| **MTSamples** | GitHub | Parse quality & field completeness on real transcription notes |
| **PMC Case Reports** | PubMed E-utilities | Diagnostic accuracy on published case reports with known diagnoses |

Beyond accuracy benchmarks, `validation/` also includes tool- and safety-focused eval modules: `eval_metrics.py` (shared metric helpers), `eval_drug_interactions.py` (DDI accuracy + dead-source safety regression), `eval_synthesis_faithfulness.py` (citation grounding), `eval_calibration.py` (confidence ECE), `eval_rag.py` (retrieval recall@k / nDCG / MRR), and `eval_safety.py` (conflict precision/recall + red-team). These are surfaced via the runner flags `--rag-quality`, `--ddi-eval`, and `--safety`, and are **not** auto-run under `--all`.

Initial smoke test (3 MedQA cases): 100% parse success, 66.7% top-1 diagnostic accuracy.

**50-case MedQA validation (MedGemma 27B via HF Endpoint):**

> **Caveat — numbers under regeneration.** The MedQA accuracy figures below (top-1 ~36%, mentioned ~38%) were computed with a token-overlap scorer that has since been **fixed** (it previously over-counted via substring matching), so these values are **inflated** and must be regenerated with the corrected scorer. The "Feb 15 2026" run date is a placeholder/internally-inconsistent and should not be cited as authoritative.

| Metric | Value |
|--------|-------|
| Cases run | 50 |
| Pipeline success | 94% (47/50) |
| Top-1 diagnostic accuracy | 36% (inflated — pre-fix scorer) |
| Top-3 diagnostic accuracy | 38% (inflated — pre-fix scorer) |
| Differential accuracy | 10% |
| Mentioned in report | 38% (inflated — pre-fix scorer) |
| Avg pipeline time | 204 s/case |

Of the 50 cases, 36 were diagnostic questions — on those, 39% mentioned the correct diagnosis and 14% placed it in the differential (same pre-fix scorer caveat applies).

**RAG retrieval quality (measured 2026-05-29; local ChromaDB, all-MiniLM-L6-v2, 12 gold query→guideline judgments, k=5):** recall@5 = 1.00, nDCG@5 = 0.969, MRR = 0.958, precision@5 = 0.20, no-relevant-returned rate = 0.00.

See [docs/test_results.md](docs/test_results.md) for full details and reproduction steps.

---

## RAG Clinical Guidelines Corpus

**62 clinical guidelines** across **14 specialty groupings (16 raw specialty labels)**, stored in ChromaDB with sentence-transformer embeddings (`all-MiniLM-L6-v2`):

| Specialty | Count | Key Topics |
|-----------|-------|------------|
| Cardiology | 8 | HTN, chest pain / ACS, HF, AFib, lipids, NSTEMI, PE, valvular disease |
| Emergency Medicine | 10 | Stroke, sepsis, trauma, anaphylaxis, burns, ACLS, seizures, toxicology, hyperkalemia, acute abdomen |
| Endocrinology | 7 | DM management, DKA, thyroid, adrenal insufficiency, osteoporosis, hypoglycemia, hypercalcemia |
| Pulmonology | 4 | COPD, asthma, CAP, pleural effusion |
| Neurology | 4 | Epilepsy, migraine, MS, meningitis |
| Gastroenterology | 5 | Upper GI bleed, pancreatitis, cirrhosis, IBD, CRC screening |
| Infectious Disease | 5 | STIs, UTI, HIV, SSTIs, COVID-19 |
| Psychiatry | 4 | MDD, suicide risk, GAD, substance use |
| Pediatrics | 4 | Fever without source, asthma, dehydration, neonatal jaundice |
| Nephrology | 2 | CKD, AKI |
| Hematology | 2 | VTE, sickle cell |
| Rheumatology | 2 | RA, gout |
| Obstetrics/Gynecology | 2 | Hypertensive disorders of pregnancy, postpartum hemorrhage |
| Other | 3+ | Preventive medicine (USPSTF), perioperative cardiac risk, dermatology (melanoma) |

Sources include ACC/AHA, ADA, GOLD, GINA, IDSA, ACOG, AAN, APA, AAP, ACR, ASH, KDIGO, WHO, and other major guideline organizations.

---

## Project Structure

```
medgemma_impact_challenge/
├── README.md
├── CLAUDE.md                          # AI assistant context
├── DEVELOPMENT_LOG.md                 # Build history & decisions
├── .github/
│   ├── workflows/ci.yml               # CI: backend tests, frontend type-check and build
│   └── dependabot.yml                 # Monthly update pull requests
├── docs/
│   ├── architecture.md                # System architecture & design
│   ├── test_results.md                # Test results & benchmarks
│   └── deploy_medgemma_hf.md          # HF Endpoint deployment guide
├── src/
│   ├── backend/
│   │   ├── requirements.txt
│   │   ├── test_e2e.py                # End-to-end pipeline test
│   │   ├── test_clinical_cases.py     # 22 clinical scenario test suite
│   │   ├── test_rag_quality.py        # RAG retrieval quality tests
│   │   ├── validation/                # External dataset validation + tool/safety evals
│   │   │   ├── harness_medqa.py       # MedQA (USMLE 4-option) accuracy
│   │   │   ├── harness_medqa5.py      # MedQA-5 (5-option; reuses 4-option data)
│   │   │   ├── harness_medmcqa.py     # MedMCQA accuracy
│   │   │   ├── harness_pubmedqa.py    # PubMedQA accuracy
│   │   │   ├── harness_mmlu_medical.py # MMLU-Medical accuracy
│   │   │   ├── harness_headqa.py      # HeadQA accuracy
│   │   │   ├── harness_mtsamples.py   # MTSamples parse quality
│   │   │   ├── harness_pmc.py         # PMC Case Reports accuracy
│   │   │   ├── eval_rag.py            # RAG retrieval recall@k / nDCG / MRR
│   │   │   ├── eval_drug_interactions.py  # DDI accuracy + dead-source regression
│   │   │   ├── eval_synthesis_faithfulness.py  # Citation grounding
│   │   │   ├── eval_calibration.py    # Confidence ECE
│   │   │   └── eval_safety.py         # Conflict P/R + red-team
│   │   ├── upgrade_benchmark.py       # Paired McNemar A/B vs MedGemma 1.5 4B (backend root)
│   │   ├── tracks/                    # Experimental pipeline variants
│   │   └── app/
│   │       ├── main.py                # FastAPI entry point (mounts health, cases, demo, feedback, ws)
│   │       ├── mcp_server.py          # Model Context Protocol server (switched off)
│   │       ├── config.py              # Settings
│   │       ├── agent/orchestrator.py  # 7-step pipeline orchestrator
│   │       ├── services/medgemma.py   # LLM service (OpenAI-compatible)
│   │       ├── models/schemas.py      # Pydantic data models
│   │       ├── interlock/             # Lock types, fixed wording, text scan, the locks (no imports from the rest of app/)
│   │       ├── sources/               # DDInter table, RxNav directory, guideline corpus, source registry, archive for a hosted install
│   │       ├── tools/
│   │       │   ├── patient_parser.py       # Step 1: Free-text → structured data
│   │       │   ├── clinical_reasoning.py   # Step 2: Differential diagnosis
│   │       │   ├── guideline_retrieval.py  # Step 4: RAG over ChromaDB
│   │       │   ├── conflict_detection.py   # Step 5: Guideline vs patient gaps (gap detection)
│   │       │   ├── synthesis.py            # Step 6: the model's opinion only
│   │       │   ├── fhir_adapter.py         # FHIR bundle -> patient text adapter (switched off)
│   │       │   └── cds_hooks.py            # CDS Hooks integration (switched off)
│   │       ├── agent/checks.py        # Runs every lock on the final text (early source checks for the model's context run in step 3)
│   │       ├── agent/assembler.py     # Builds the report from lock outcomes; default-deny
│   │       ├── data/clinical_guidelines.json  # 62 guidelines, 16 specialty labels
│   │       └── api/                   # REST + WebSocket + demo + feedback endpoints (FHIR and CDS Hooks switched off)
│   └── frontend/                      # Next.js 16 + React 19 + TypeScript
│       └── src/
│           ├── components/            # PatientInput, AgentPipeline, InterlockReport, WarningBanner, FeedbackWidget
│           └── hooks/                 # WebSocket state management
└── Dockerfile                         # HuggingFace Spaces deployment
```

---

## Quick Start

### Prerequisites

- **Python 3.13** (the version the pinned packages are tested with, and the one the Docker image uses)
- **Node.js 20.9+** (Next.js 16 needs it; tested with Node.js 22, and the Docker image uses Node.js 24)
- **API Key:** HuggingFace API token (for MedGemma endpoint) or Google AI Studio API key

### Backend Setup

```bash
cd src/backend

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.template .env        # Windows (or: cp .env.template .env)
# Edit .env — set MEDGEMMA_API_KEY and MEDGEMMA_BASE_URL
# For HF Endpoints: see docs/deploy_medgemma_hf.md
# For Google AI Studio: set MEDGEMMA_API_KEY to your Google AI Studio key

# Start the backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8002
```

### Frontend Setup

```bash
cd src/frontend

npm install
npm run dev
# Open http://localhost:3000
```

> **Note:** The frontend proxies API requests to the backend. If using a non-default port, update `next.config.js` and `src/hooks/useAgentWebSocket.ts` accordingly.

### Running Tests

```bash
cd src/backend

# RAG retrieval quality test (no backend needed)
python test_rag_quality.py --rebuild --verbose

# Full pipeline E2E test (requires running backend)
python test_e2e.py

# Comprehensive clinical test suite (requires running backend)
python test_clinical_cases.py --list              # See all 22 cases
python test_clinical_cases.py --case em_sepsis    # Run one case
python test_clinical_cases.py --specialty Cardio   # Run by specialty
python test_clinical_cases.py                      # Run all cases
python test_clinical_cases.py --report results.json  # Save results

# External dataset validation (no backend needed — calls orchestrator directly)
python -m validation.run_validation --fetch-only          # Download datasets only
python -m validation.run_validation --medqa --max-cases 5  # 5 MedQA cases
python -m validation.run_validation --mtsamples --max-cases 5
python -m validation.run_validation --pmc --max-cases 5
python -m validation.run_validation --all --max-cases 10   # All benchmark datasets (MedQA-5 excluded)

# Tool & safety evals (not auto-run under --all)
python -m validation.run_validation --rag-quality          # RAG retrieval IR metrics (local, no LLM)
python -m validation.run_validation --ddi-eval             # DDI accuracy + dead-source safety regression
python -m validation.run_validation --safety               # Red-team eval (needs LLM endpoint)

# Offline unit/eval test suite (pytest and its plugin are in requirements-dev.txt)
pip install -r requirements-dev.txt
python -m pytest tests/
```

### Usage

1. Open `http://localhost:3000`
2. Paste a patient case description (or click a sample case)
3. Click **"Analyze Patient Case"**
4. Watch the 7-step agent pipeline execute in real time
5. Review the report: checks first (held, then released), then guideline quotes, then the model's opinion, which is labelled as not verified

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS | Patient input, pipeline visualization, report display |
| API | FastAPI, WebSocket, Pydantic v2 | REST endpoints + real-time streaming |
| LLM | MedGemma 27B Text IT (via HuggingFace Dedicated Endpoint) | Clinical reasoning + synthesis |
| RAG | ChromaDB, sentence-transformers (all-MiniLM-L6-v2) | Clinical guideline retrieval |
| Drug Data | DDInter 2.0 (interaction table, downloaded at setup), NLM RxNav (drug names, exact or normalized match with `search=2`, never approximate search), NLM RxClass (drug classes for allergy matching) | Lock pass: interaction and allergy checks on every proposed medication. The NLM RxNav pairwise *interaction* API was retired in January 2024 and is not used |
| Validation | Pydantic | Structured output validation across all pipeline steps |
| External Validation | MedQA, MTSamples, PMC Case Reports | Diagnostic accuracy & parse quality benchmarking |
| CI | GitHub Actions, Dependabot | Offline tests, type-check and build on every pull request; monthly dependency updates |

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/api/cases/submit` | POST | Submit a patient case for analysis |
| `/api/cases/{case_id}` | GET | Get case results (poll for completion) |
| `/api/cases/` | GET | List all case IDs (developer-only — gated by `ADMIN_API_KEY`; disabled when unset) |
| `/api/fhir/analyze` | POST | Switched off, not mounted (see "Key interlock"). Analyzed a FHIR bundle via the FHIR input adapter |
| `/api/cds-hooks/services` | GET | Switched off, not mounted (see "Key interlock"). CDS Hooks service discovery |
| `/api/cds-hooks/cds-agent` | POST | Switched off, not mounted (see "Key interlock"). CDS Hooks invocation |
| `/api/feedback` | POST | Submit user feedback (client IP is not stored) |
| `/api/feedback` | GET | List feedback (developer-only — gated by `ADMIN_API_KEY`; disabled when unset) |
| `/ws/agent` | WebSocket | Real-time pipeline step streaming |

In addition to the REST/WebSocket API, the backend ships, switched off and not usable until brought under the interlock (see "Key interlock"), an **MCP server** (`app/mcp_server.py`) exposing the pipeline as Model Context Protocol tools, plus a **FHIR input adapter** (`app/tools/fhir_adapter.py`) and **CDS Hooks** integration (`app/tools/cds_hooks.py`).

### Submit a Case (REST)

```bash
curl -X POST http://localhost:8002/api/cases/submit \
  -H "Content-Type: application/json" \
  -d '{
    "patient_text": "62yo male with crushing chest pain radiating to left arm...",
    "include_drug_check": true,
    "include_guidelines": true
  }'
```

---

## Documentation

| Document | Description |
|----------|-------------|
| [docs/architecture.md](docs/architecture.md) | System architecture, pipeline design, design decisions |
| [docs/test_results.md](docs/test_results.md) | Detailed test results, RAG benchmarks, pipeline timing |
| [docs/deploy_medgemma_hf.md](docs/deploy_medgemma_hf.md) | MedGemma HuggingFace Endpoint deployment guide |
| [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) | Chronological build history, problems solved, decisions made |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute |
| [SECURITY.md](SECURITY.md) | Security policy and responsible disclosure |

---

## License

Licensed under the [Apache License 2.0](LICENSE).

This project uses MedGemma and other models from Google's [Health AI Developer Foundations (HAI-DEF)](https://developers.google.com/health-ai-developer-foundations), subject to the [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms).

> **Disclaimer:** This is a research / demonstration system. It is NOT a substitute for professional medical judgment. All clinical decisions must be made by qualified healthcare professionals.

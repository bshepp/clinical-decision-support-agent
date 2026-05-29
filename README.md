---
title: Clinical Decision Support Agent — Powered by MedGemma
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
fullWidth: true
tags:
  - medgemma
  - medical-ai
  - clinical-decision-support
  - healthcare
  - agentic
  - rag
  - google
  - hai-def
---

# Clinical Decision Support Agent

> An agentic clinical decision support system powered by MedGemma 27B that parses patient cases, generates differential diagnoses, checks drug interactions via FDA APIs, retrieves clinical guidelines, and detects care gaps — all in real time.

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
3. **Checks drug interactions** against OpenFDA and RxNorm databases (see caveat below — the NLM RxNav interaction API was retired, so pairwise screening now surfaces a manual-review caveat rather than a false "0 interactions")
4. **Retrieves clinical guidelines** from a 62-guideline RAG corpus spanning 14 specialty groupings (16 raw specialty labels)
5. **Detects conflicts** between guideline recommendations and the patient's actual data — surfacing omissions, contradictions, dosage concerns, and monitoring gaps
6. **Synthesizes** everything into a structured CDS report with recommendations, warnings, conflicts, and citations

All six steps stream to the frontend in real time via WebSocket — the clinician sees each step execute live.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    FRONTEND (Next.js 14 + React)                    │
│  Patient Case Input  │  Agent Activity Feed  │  CDS Report View     │
└──────────────────────────┬──────────────────────────────────────────┘
                           │ REST API + WebSocket
┌──────────────────────────▼────────────────────────────────────────── ┐
│                     BACKEND (FastAPI + Python 3.10)                  │
│                                                                      │
│  ┌───────────────────────────────────────────────────────────────┐   │
│  │                ORCHESTRATOR (6-Step Pipeline)                 │   │
│  └──┬──────────┬──────────┬──────────┬──────────┬──────────┬─────┘   │
│  ┌──▼───┐ ┌───▼────┐ ┌──▼───┐ ┌───▼────┐ ┌───▼─────┐ ┌──▼────┐       │
│  │Parse │ │Reason  │ │ Drug │ │  RAG   │ │Conflict │ │Synth- │       │
│  │Pati- │ │(LLM)   │ │Check │ │Guide-  │ │Detect-  │ │esize  │       │
│  │ent   │ │Differ- │ │OpenFDA││lines   │ │ion      │ │(LLM)  │       │
│  │Data  │ │ential  │ │RxNorm ││ChromaDB│ │(LLM)    │ │Report │       │
│  └──────┘ └────────┘ └──────┘ └────────┘ └─────────┘ └───────┘       │
│                                                                      │
│  External: OpenFDA API │ RxNorm/NLM API │ ChromaDB (local)           │
└──────────────────────────────────────────────────────────────────────┘
```

See [docs/architecture.md](docs/architecture.md) for the full design document.

---

## Verified Test Results

### Full Pipeline E2E Test (Chest Pain / ACS Case)

All 6 pipeline steps completed successfully:

| Step | Duration | Result |
|------|----------|--------|
| Parse Patient Data | 7.8 s | Structured profile extracted |
| Clinical Reasoning | 21.2 s | ACS correctly identified as top differential |
| Drug Interaction Check | 11.3 s | Interactions queried against OpenFDA / RxNorm |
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
│   │       ├── main.py                # FastAPI entry point (mounts cases, fhir, cds-hooks, feedback, ws)
│   │       ├── mcp_server.py          # Model Context Protocol server exposing the pipeline
│   │       ├── config.py              # Settings
│   │       ├── agent/orchestrator.py  # 6-step pipeline orchestrator
│   │       ├── services/medgemma.py   # LLM service (OpenAI-compatible)
│   │       ├── models/schemas.py      # Pydantic data models
│   │       ├── tools/
│   │       │   ├── patient_parser.py       # Step 1: Free-text → structured data
│   │       │   ├── clinical_reasoning.py   # Step 2: Differential diagnosis
│   │       │   ├── drug_interactions.py    # Step 3: OpenFDA + RxNorm
│   │       │   ├── guideline_retrieval.py  # Step 4: RAG over ChromaDB
│   │       │   ├── conflict_detection.py   # Step 5: Guideline vs patient gaps
│   │       │   ├── synthesis.py            # Step 6: CDS report generation
│   │       │   ├── fhir_adapter.py         # FHIR bundle -> patient text adapter
│   │       │   └── cds_hooks.py            # CDS Hooks integration
│   │       ├── data/clinical_guidelines.json  # 62 guidelines, 16 specialty labels
│   │       └── api/                   # REST + WebSocket + FHIR/CDS-Hooks + feedback endpoints
│   └── frontend/                      # Next.js 14 + React 18 + TypeScript
│       └── src/
│           ├── components/            # PatientInput, AgentPipeline, CDSReport
│           └── hooks/                 # WebSocket state management
└── Dockerfile                         # HuggingFace Spaces deployment
```

---

## Quick Start

### Prerequisites

- **Python 3.10+** (tested with Python 3.10)
- **Node.js 18+** (tested with Node.js 18)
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
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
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

# Offline unit/eval test suite (pytest)
python -m pytest tests/
```

### Usage

1. Open `http://localhost:3000`
2. Paste a patient case description (or click a sample case)
3. Click **"Analyze Patient Case"**
4. Watch the 6-step agent pipeline execute in real time
5. Review the CDS report: differential diagnosis, drug warnings, **conflicts & gaps**, guideline recommendations, next steps

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Frontend | Next.js 14, React 18, TypeScript, Tailwind CSS | Patient input, pipeline visualization, report display |
| API | FastAPI, WebSocket, Pydantic v2 | REST endpoints + real-time streaming |
| LLM | MedGemma 27B Text IT (via HuggingFace Dedicated Endpoint) | Clinical reasoning + synthesis |
| RAG | ChromaDB, sentence-transformers (all-MiniLM-L6-v2) | Clinical guideline retrieval |
| Drug Data | OpenFDA API, RxNorm / NLM API | Medication normalization + adverse-event co-occurrence signal. Note: the NLM RxNav pairwise *interaction* API was retired (HTTP 404 since Jan 2024), so interaction screening now emits a manual-review caveat rather than a false "0 interactions"; the OpenFDA path is a co-occurrence signal only, not a confirmed interaction |
| Validation | Pydantic | Structured output validation across all pipeline steps |
| External Validation | MedQA, MTSamples, PMC Case Reports | Diagnostic accuracy & parse quality benchmarking |

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/api/cases/submit` | POST | Submit a patient case for analysis |
| `/api/cases/{case_id}` | GET | Get case results (poll for completion) |
| `/api/cases/` | GET | List all case IDs (developer-only — gated by `ADMIN_API_KEY`; disabled when unset) |
| `/api/fhir/analyze` | POST | Analyze a FHIR bundle via the FHIR input adapter |
| `/api/cds-hooks/services` | GET | CDS Hooks service discovery |
| `/api/cds-hooks/cds-agent` | POST | CDS Hooks invocation |
| `/api/feedback` | POST | Submit user feedback (client IP is not stored) |
| `/api/feedback` | GET | List feedback (developer-only — gated by `ADMIN_API_KEY`; disabled when unset) |
| `/ws/agent` | WebSocket | Real-time pipeline step streaming |

In addition to the REST/WebSocket API, the backend ships an **MCP server** (`app/mcp_server.py`) exposing the pipeline as Model Context Protocol tools, plus a **FHIR input adapter** (`app/tools/fhir_adapter.py`) and **CDS Hooks** integration (`app/tools/cds_hooks.py`).

### Submit a Case (REST)

```bash
curl -X POST http://localhost:8000/api/cases/submit \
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

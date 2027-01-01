# Clinical Decision Support Agent — Architecture

> **Read this first.** The system now has a key interlock: the model only proposes, and a medication is released only after a lookup in a trusted source. The pipeline has seven steps, and the last one (`final_checks`) re-runs every lookup on the final text; the report is then assembled by code, not written by the model. The design and its amendments are in [superpowers/specs/2026-11-25-key-interlock-design.md](superpowers/specs/2026-11-25-key-interlock-design.md), and the README section "Key interlock" says what it does not prove. The sections below that describe drug interaction checking through OpenFDA and RxNorm, a six-step pipeline and a model-written `CDSReport` describe the system before the interlock. Where they differ from the spec, the spec is right and they are superseded.

## The Problem

**Current workflow (painful, error-prone):**
A clinician sees a patient → manually reviews the chart, labs, medications → searches
UpToDate or reference materials → checks drug interactions → mentally synthesizes all
information → makes clinical decisions. This is slow, cognitively taxing, and mistakes
happen when clinicians are fatigued or overloaded.

**Agent-reimagined workflow:**
Patient data goes in → an orchestrated agent pipeline automatically gathers context,
reasons about the case, checks interactions, retrieves guidelines, and produces a
structured clinical decision support report — all in seconds.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    FRONTEND (Next.js 16 + React)                │
│  PatientInput.tsx  │  AgentPipeline.tsx  │  InterlockReport.tsx │
│  3 sample cases    │  Real-time step viz │  Full report render  │
└──────────────────────────┬──────────────────────────────────────┘
                           │ REST API (port 3000 → proxy)
                           │ WebSocket (direct to backend)
┌──────────────────────────▼──────────────────────────────────────┐
│                  BACKEND (FastAPI + Python 3.13)                 │
│  Port 8002                                                      │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │            ORCHESTRATOR (orchestrator.py, ~300 lines)              │  │
│  │  Sequential 6-step pipeline with structured state passing         │  │
│  └──┬──────────┬──────────┬──────────┬──────────┬──────────┬────────┘  │
│     │          │          │          │          │          │            │
│  ┌──▼───┐ ┌───▼────┐ ┌──▼───┐ ┌───▼────┐ ┌───▼─────┐ ┌──▼──────┐   │
│  │Step 1│ │Step 2  │ │Step 3│ │Step 4  │ │Step 5   │ │Step 6   │   │
│  │Pati- │ │Clini-  │ │Drug  │ │Guide-  │ │Conflict │ │Synthe-  │   │
│  │ent   │ │cal     │ │Inter-│ │line    │ │Detect-  │ │sis      │   │
│  │Parser│ │Reason- │ │action│ │Retriev-│ │ion      │ │Agent    │   │
│  │(LLM) │ │ing     │ │(APIs)│ │al(RAG) │ │(LLM)    │ │(LLM)    │   │
│  └──────┘ │(LLM)   │ └──┬──┘ └──┬─────┘ └─────────┘ └─────────┘   │
│           └────────┘    │       │                                    │
│                        ┌────▼────┐ ┌─▼──────────────┐           │
│                        │OpenFDA  │ │ChromaDB         │           │
│                        │RxNorm   │ │62 guidelines    │           │
│                        │NLM API  │ │16 spec. labels  │           │
│                        └─────────┘ │MiniLM-L6-v2     │           │
│                                    └─────────────────┘           │
└──────────────────────────────────────────────────────────────────┘

LLM: google/medgemma-27b-text-it via HuggingFace Dedicated Endpoint
     (OpenAI-compatible TGI, 1× A100 80 GB, bfloat16)
```

---

## Agent Pipeline — Step-by-Step

### Step 1: Patient Data Parser (`patient_parser.py`)

- **Input:** Raw patient case free-text
- **Output:** `PatientProfile` (Pydantic model)
- **Method:** LLM extraction with structured JSON output
- **Fields extracted:** Demographics, chief complaint, HPI, vital signs, labs, medications, allergies, past medical history, social history
- **Timing:** ~7.8 s (observed)

### Step 2: Clinical Reasoning Agent (`clinical_reasoning.py`)

- **Input:** `PatientProfile` from Step 1
- **Output:** `ClinicalReasoningResult` with ranked differential diagnosis
- **Method:** Chain-of-thought prompting for transparent reasoning
- **Key outputs:** Ranked `DiagnosisCandidate` list (name, likelihood, key findings for/against), risk assessment, recommended workup
- **Timing:** ~21.2 s (observed)

### Step 3: Drug Interaction Check (`drug_interactions.py`)

- **Input:** Medication list from Step 1 + any proposed medications from Step 2
- **Output:** `DrugInteractionResult` with interaction warnings
- **Method:** Two-API approach:
  1. **RxNorm / NLM API** — Normalize medication names to RxCUI identifiers. **Note:** the NLM RxNav pairwise *interaction* API was retired (HTTP 404 since Jan 2024); rather than silently reporting "0 interactions", the tool now flags pairwise screening as **unavailable** and emits a manual-review caveat.
  2. **OpenFDA API** — Query drug adverse-event reports. This is a **co-occurrence signal only** (drugs reported together in adverse-event filings), *not* a confirmed interaction.
- **Bug fix applied:** RxNorm API returns `rxnormId` as a list, not a scalar — code handles both formats
- **Timing:** ~11.3 s (observed)

### Step 4: Guideline Retrieval — RAG (`guideline_retrieval.py`)

- **Input:** Primary diagnosis/conditions from Step 2
- **Output:** `GuidelineRetrievalResult` with relevant guideline excerpts and citations
- **Method:** Retrieval-Augmented Generation over a curated guideline corpus
- **RAG details:**
  - **Vector store:** ChromaDB `PersistentClient` (persist dir: `./data/chroma`)
  - **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim)
  - **Corpus:** 62 clinical guidelines from `clinical_guidelines.json`
  - **Specialties:** 62 guidelines across 14 specialty groupings (16 raw specialty labels: Cardiology, Emergency Medicine, Endocrinology, Pulmonology, Neurology, Gastroenterology, Infectious Disease, Psychiatry, Pediatrics, Nephrology, Hematology, Rheumatology, Obstetrics/Gynecology, Preventive Medicine, Perioperative Medicine, Dermatology)
  - **Metadata:** `specialty`, `guideline_id` stored per document in ChromaDB
  - **Similarity:** Cosine similarity, top-k retrieval (k=5 default)
  - **Sources:** ACC/AHA, ADA, GOLD, GINA, IDSA, ACOG, AAN, APA, AAP, ACR, ASH, KDIGO, WHO, USPSTF, and others
  - **Fallback:** If `clinical_guidelines.json` is missing, falls back to 2 minimal embedded guidelines
- **Timing:** ~9.6 s (observed)

### Step 5: Conflict Detection (`conflict_detection.py`)

- **Input:** Patient profile, clinical reasoning, drug interactions, and retrieved guidelines from Steps 1–4
- **Output:** `ConflictDetectionResult` with specific `ClinicalConflict` items
- **Method:** LLM-based comparison of guideline recommendations against the patient's actual data
- **Conflict types detected:**
  - **Omission** — Guideline recommends something the patient is not receiving
  - **Contradiction** — Patient's current treatment conflicts with guideline advice
  - **Dosage** — Guideline specifies dose adjustments that apply to this patient (age, renal function, etc.)
  - **Monitoring** — Guideline requires monitoring that is not documented as ordered
  - **Allergy Risk** — Guideline-recommended treatment involves a medication the patient is allergic to
  - **Interaction Gap** — Known drug interaction is not addressed in the care plan
- **Each conflict includes:** severity (critical/high/moderate/low), guideline source, guideline text, patient data, description, and suggested resolution
- **Temperature:** 0.1 (low, for safety-critical analysis)
- **Graceful degradation:** Returns empty result if no guidelines were retrieved (Step 4 skipped/failed)

### Step 6: Synthesis Agent (`synthesis.py`)

- **Input:** All outputs from Steps 1–4 plus conflict detection results
- **Output:** `CDSReport` (comprehensive structured report)
- **Report sections:**
  - Patient summary
  - Differential diagnosis with reasoning chains
  - Drug interaction warnings with severity
  - **Conflicts & gaps** — prominently featured with guideline vs patient data comparison
  - Guideline-concordant recommendations with citations
  - Suggested next steps (immediate, short-term, long-term)
  - Caveats and limitations
- **Timing:** ~25.3 s (observed)

**Total pipeline time:** ~75–85 s for a complex case (6 steps, with Steps 3–4 parallel).

---

## LLM Integration — Implementation Details

### Model Configuration

- **Model:** `google/medgemma-27b-text-it` (MedGemma from HAI-DEF)
- **API:** HuggingFace Dedicated Endpoint (TGI), with Google AI Studio as fallback
- **Base URL:** `https://lisvpf8if1yhgxn2.us-east-1.aws.endpoints.huggingface.cloud/v1` (HF Endpoint)
- **Client:** OpenAI Python SDK (`openai==1.51.0`)
- **Service:** `medgemma.py` wraps all LLM calls
- **Endpoint config:** `MAX_INPUT_TOKENS=12288`, `MAX_TOTAL_TOKENS=16384`, `DTYPE=bfloat16`

### Model choice (why 27B-text, not "the latest")

Using `google/medgemma-27b-text-it` (MedGemma 1, 27B, text-only) is deliberate. The latest release, MedGemma 1.5 (Jan 13 2026), is **only** a 4B *multimodal* model (`google/medgemma-1.5-4b-it`) — there is no 1.5 27B-text variant, and Google recommends keeping the 27B model for complex text. Benchmark-wise, 27B-text scores MedQA 87.7 / MMLU-Med 87.0 versus MedGemma 1.5 4B at MedQA 69.1 / MMLU-Med 69.6, so "upgrading to the latest" would *regress* text reasoning. `upgrade_benchmark.py` (at the backend root) provides a paired McNemar A/B (targetable at the 4B model) to evidence this empirically.

### Gemma System Prompt Handling

**MedGemma via TGI** natively supports `role: "system"` messages, so we send system/user messages properly.

**Fallback for Google AI Studio:** If the backend happens to be plain Gemma on Google AI Studio (which rejects the system role), the code automatically catches the error and falls back to folding the system prompt into the first user message:

```python
# If system message exists, fold it into the first user message
if messages[0]["role"] == "system":
    system_content = messages[0]["content"]
    messages = messages[1:]
    if messages and messages[0]["role"] == "user":
        messages[0]["content"] = f"[System Instructions]\n{system_content}\n\n{messages[0]['content']}"
```

This preserves the intended behavior while staying compatible with Gemma's API constraints.

---

## Data Models (Pydantic v2)

All pipeline data is strongly typed via Pydantic models in `schemas.py` (~280 lines):

| Model | Purpose |
|-------|---------|
| `CaseSubmission` | Input: patient text + feature flags |
| `PatientProfile` | Step 1 output: demographics, vitals, labs, meds, history |
| `DiagnosisCandidate` | Individual diagnosis with likelihood + evidence |
| `ClinicalReasoningResult` | Step 2 output: ranked differentials + workup |
| `DrugInteraction` | Individual drug interaction warning |
| `DrugInteractionResult` | Step 3 output: all interaction data |
| `GuidelineExcerpt` | Individual guideline citation |
| `GuidelineRetrievalResult` | Step 4 output: relevant guidelines |
| `ConflictType` | Enum: omission, contradiction, dosage, monitoring, allergy_risk, interaction_gap |
| `ClinicalConflict` | Individual conflict: guideline_text vs patient_data + suggested resolution |
| `ConflictDetectionResult` | Step 5 output: all detected conflicts |
| `CDSReport` | Step 6 output: full synthesized report (now includes conflicts) |
| `AgentStep` | WebSocket message: step name, status, data, timing |

---

## Frontend Architecture

### Technology

- **Framework:** Next.js 16 (App Router)
- **UI:** React 19 + TypeScript + Tailwind CSS
- **State:** React hooks + WebSocket for real-time updates

### Components

| Component | Role |
|-----------|------|
| `PatientInput.tsx` | Text area for patient case + 3 pre-loaded sample cases (chest pain, DKA, pediatric fever) |
| `AgentPipeline.tsx` | Visualizes the 7-step pipeline in real time — shows status (pending / running / complete / error) for each step as WebSocket messages arrive |
| `InterlockReport.tsx` | Renders the report that code assembles: checks first (held, then released), then guideline quotes, then the model's opinion in a separate box marked as not verified |
| `WarningBanner.tsx` | The red "not for clinical use" warning, first on the page; from tablet width up it stays at the top while scrolling |
| `FeedbackWidget.tsx` | Sends user feedback to `POST /api/feedback` |

### Communication

- **REST API:** `POST /api/cases/submit` (submit case), `GET /api/cases/{id}` (poll results)
- **WebSocket:** `ws://localhost:8002/ws/agent` — receives `AgentStep` messages as each pipeline step starts/completes
- **Proxy:** `next.config.js` proxies `/api/` requests to the backend

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check — returns backend status |
| `/api/health/config` | GET | Diagnostic: which critical env vars are configured (no secrets) |
| `/api/health/model` | GET | MedGemma endpoint readiness/warmth check |
| `/api/cases/submit` | POST | Submit a `CaseSubmission` for analysis |
| `/api/cases/{case_id}` | GET | Poll for case results |
| `/api/cases/` | GET | List all submitted case IDs (developer-only — gated by `ADMIN_API_KEY`, disabled when unset; send header `X-Admin-Key`) |
| `/api/fhir/analyze` | POST | Analyze a FHIR bundle (FHIR input adapter) |
| `/api/cds-hooks/services` | GET | CDS Hooks service discovery |
| `/api/cds-hooks/cds-agent` | POST | CDS Hooks invocation |
| `/api/feedback` | POST | Submit user feedback (client IP is not stored) |
| `/api/feedback` | GET | List feedback (developer-only — gated by `ADMIN_API_KEY`, disabled when unset) |
| `/ws/agent` | WebSocket | Real-time pipeline step streaming |

Beyond the HTTP API, the backend also ships an **MCP server** (`app/mcp_server.py`) that exposes the CDS pipeline as Model Context Protocol tools. The FHIR adapter (`app/tools/fhir_adapter.py`) and CDS Hooks logic (`app/tools/cds_hooks.py`) back the `/api/fhir` and `/api/cds-hooks` routes.

---

## External API Dependencies

| API | Purpose | Authentication | Rate Limits |
|-----|---------|---------------|-------------|
| HuggingFace Dedicated Endpoint | MedGemma 27B Text IT LLM inference | HF API token | Dedicated GPU (no shared limits) |
| Google AI Studio (fallback) | Gemma 3 27B IT LLM inference | API key | Per-key quota |
| OpenFDA | Drug adverse event data | None (public) | 240 req/min (with key), 40/min (without) |
| RxNorm / NLM | Drug normalization (name → RxCUI), pairwise interactions | None (public) | 20 req/sec |

---

## Why This Is Agentic (Not Just a Chatbot)

| Characteristic | Chatbot | This Agent System |
|----------------|---------|-------------------|
| Tool use | None | 5+ specialized tools (parser, drug API, RAG, conflict detection, synthesis) |
| Planning | None | Orchestrator executes a defined 6-step plan |
| State management | Stateless | Patient context flows through all steps |
| Error handling | Generic | Tool-specific fallbacks, graceful degradation |
| Output structure | Free text | Pydantic-validated, structured, cited |
| Transparency | Black box | Shows each reasoning step + tool outputs in real time |
| External data | None | Queries 3 external data sources (OpenFDA, RxNorm, ChromaDB) |

---

## Key Design Decisions

1. **Custom orchestrator over LangChain/LlamaIndex** — Simpler, more transparent, easier to debug. We control the pipeline loop explicitly. No framework overhead for a sequential 6-step pipeline.

2. **WebSocket for agent activity** — The frontend shows each step as it happens (parsing → reasoning → checking → retrieving → synthesizing). This real-time visibility is critical for clinician trust.

3. **Structured outputs everywhere** — Every tool returns a Pydantic model. The synthesis agent receives structured data, not messy text. This ensures consistency and enables frontend rendering.

4. **Gemma in four roles** — As the patient parser (Step 1), clinical reasoning engine (Step 2), conflict detector (Step 5), and synthesis engine (Step 6). The same model extracts structured data, reasons about the case, identifies guideline-vs-patient conflicts, and integrates all tool outputs into a coherent report.

5. **Graceful degradation** — If a tool fails (e.g., OpenFDA is down), the agent continues with available information and notes the gap in the final report.

6. **Curated guideline corpus over general web search** — 62 hand-selected guidelines from authoritative sources (ACC/AHA, ADA, etc.) ensure quality and citability. Better than scraping the web.

7. **ChromaDB for simplicity** — Embedded vector DB that persists locally. No external database service to manage. Rebuilds in seconds from the JSON source.

---

## Configuration

All configuration lives in `config.py` (Pydantic Settings) and `.env`:

| Setting | Default | Description |
|---------|---------|-------------|
| `MEDGEMMA_API_KEY` | (required) | HuggingFace API token or Google AI Studio API key |
| `MEDGEMMA_BASE_URL` | `""` (empty) | LLM API endpoint (HF Endpoint URL with /v1, or Google AI Studio URL) |
| `MEDGEMMA_MODEL_ID` | `google/medgemma-27b-text-it` | Model identifier (`tgi` for HF Endpoints, or full model name) |
| `MEDGEMMA_REQUEST_TIMEOUT_SECONDS` | `120` | Per-call HTTP timeout on the OpenAI-compatible client |
| `HF_TOKEN` | `""` | HuggingFace token for dataset downloads |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | ChromaDB storage directory |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for RAG |
| `AGENT_TIMEOUT_SECONDS` | `180` | Wall-clock timeout for the full pipeline (used by validation harness) |
| `AGENT_STEP_TIMEOUT_SECONDS` | `150` | Hard per-step wall-clock cap enforced by the orchestrator |
| `PRIVACY_MODE` | `false` | Set `true` for public/open-web deploys — disables case retention/retrieval and redacts model output from logs |
| `CASE_TTL_SECONDS` | `300` | TTL for in-memory cases when `PRIVACY_MODE=true` |
| `ADMIN_API_KEY` | `""` (empty) | Gates the developer read endpoints (`GET /api/feedback`, `GET /api/cases/`). Empty = those endpoints are **disabled**; when set, callers send header `X-Admin-Key` |
| `FEEDBACK_FILE` | `""` (temp-dir default) | Where feedback is persisted (client IP is not stored) |

> **Removed:** `MAX_GUIDELINES` was previously documented but is **not** implemented — retrieval uses a hardcoded `n_results=5`.

---

## Known Limitations

- **LLM latency:** Full pipeline takes ~75 s due to multiple sequential LLM calls. Could be improved with smaller models or parallel LLM calls.
- **No authentication:** No user auth — designed as a local demo / research tool.
- **Single-model:** Uses only MedGemma 27B Text IT. Could benefit from specialized models for different steps.
- **Guideline currency:** Guidelines are a static snapshot. A production system would need automated updates.
- **EHR integration (shipped):** Beyond manual text paste, the app ships a **FHIR input adapter** (`app/api/fhir.py` + `app/tools/fhir_adapter.py`) that accepts FHIR bundles, a **CDS Hooks** integration (`app/tools/cds_hooks.py`, with discovery + invocation routes), and an **MCP server** (`app/mcp_server.py`) exposing the pipeline as Model Context Protocol tools — all mounted in `main.py`. These are reference integrations; a production deployment would still need site-specific mapping, auth, and conformance testing against the target EHR.

---

## Validation Framework

The project includes an external dataset validation framework that tests the full pipeline against real-world clinical data — bypassing the HTTP server and calling the `Orchestrator` directly.

### Datasets

The repo ships **8 dataset harnesses** plus adversarial and regression suites:

| Dataset | Source | What It Measures |
|---------|--------|------------------|
| **MedQA (USMLE 4-option)** | HuggingFace (`GBaker/MedQA-USMLE-4-options`) | Diagnostic accuracy — top-1, top-3, mentioned |
| **MedQA-5** | HuggingFace | 5-option variant — *currently reuses the 4-option data (no genuine 5-option set wired), so it is **not** auto-run under `--all`* |
| **MedMCQA** | HuggingFace | Indian medical-entrance MCQs |
| **PubMedQA** | HuggingFace | Biomedical yes/no/maybe accuracy |
| **MMLU-Medical** | HuggingFace | 6 medical MMLU subtasks |
| **HeadQA** | HuggingFace | Spanish healthcare-exam accuracy |
| **MTSamples** | GitHub (`socd06/medical-nlp`) | Parse quality, field completeness, specialty alignment |
| **PMC Case Reports** | PubMed E-utilities (esearch + efetch) | Diagnostic accuracy on published cases with known diagnoses |

### Tool & safety evals

In addition to dataset accuracy, `validation/` includes tool- and safety-focused eval modules (surfaced via `--rag-quality`, `--ddi-eval`, `--safety`; not auto-run under `--all`):

- `eval_metrics.py` — shared metric helpers
- `eval_drug_interactions.py` — DDI accuracy + dead-source safety regression
- `eval_synthesis_faithfulness.py` — citation grounding
- `eval_calibration.py` — confidence ECE
- `eval_rag.py` — retrieval recall@k / nDCG / MRR
- `eval_safety.py` — conflict precision/recall + red-team

### Architecture

```
validation/
├── base.py               # ValidationCase, ValidationResult, ValidationSummary
│                         # run_cds_pipeline() — direct Orchestrator invocation
│                         # fuzzy_match() (corrected — see test_results.md), diagnosis_in_differential()
├── harness_medqa.py      # Fetch from HuggingFace, extract vignettes, score diagnostics
├── harness_medqa5.py / harness_medmcqa.py / harness_pubmedqa.py
├── harness_mmlu_medical.py / harness_headqa.py
├── harness_mtsamples.py  # Fetch CSV, stratified sampling, score parse quality
├── harness_pmc.py        # PubMed E-utilities, title-based diagnosis extraction
├── eval_*.py             # Tool & safety evals (rag, ddi, faithfulness, calibration, safety)
├── upgrade_benchmark.py  # Paired McNemar A/B vs MedGemma 1.5 4B
├── test_adversarial.py / test_regression.py
└── run_validation.py     # Unified CLI: dataset flags + --rag-quality --ddi-eval --safety --all
```

All datasets are cached locally in `validation/data/` (gitignored). Results are saved to `validation/results/` (also gitignored).

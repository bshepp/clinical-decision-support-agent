# CLAUDE.md — Project Intelligence for AI Assistants

> **Read this file first.** It contains essential project context, conventions, and navigation for any AI instance working on this codebase.

---

## Project Overview

**CDS Agent** is an agentic clinical decision support system that orchestrates MedGemma 27B across a 7-step pipeline (parse, reason, early drug checks alongside guidelines, gap detection, synthesis of the model's opinion, and `final_checks`, where every lookup is re-run on the final text and code assembles the report) to produce clinical decision support reports from free-text patient cases. Originally built for the MedGemma Impact Challenge (Kaggle / Google Research).

**App demo:** Available upon request

---

## Key Files

| File | Purpose |
|------|---------|
| [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) | Chronological build history and decisions |
| [docs/architecture.md](docs/architecture.md) | System architecture and design decisions |
| [docs/test_results.md](docs/test_results.md) | Detailed test results and benchmarks |
| [docs/deploy_medgemma_hf.md](docs/deploy_medgemma_hf.md) | MedGemma HF Endpoint deployment guide |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | CI: offline backend tests, frontend type-check and build |
| [.github/dependabot.yml](.github/dependabot.yml) | Monthly update pull requests for the backend, the frontend and the CI actions |

---

## Codebase Layout

```
medgemma_impact_challenge/
├── CLAUDE.md                  <- You are here
├── DEVELOPMENT_LOG.md         <- Build history
├── src/backend/
│   ├── app/                   <- Production pipeline
│   │   ├── agent/orchestrator.py   <- 7-step pipeline orchestrator (last step: final_checks)
│   │   ├── agent/checks.py         <- Runs every lock on the final text
│   │   ├── agent/assembler.py      <- Builds the report from lock outcomes (default-deny)
│   │   ├── interlock/              <- Lock types, fixed wording, text scan, the locks
│   │   ├── sources/                <- DDInter table, RxNav directory, guideline corpus, registry, archive (hosted install)
│   │   ├── services/medgemma.py    <- LLM service (OpenAI-compatible)
│   │   ├── tools/                  <- pipeline tools
│   │   │   ├── patient_parser.py        Step 1: Free-text -> structured data
│   │   │   ├── clinical_reasoning.py    Step 2: Differential diagnosis
│   │   │   ├── guideline_retrieval.py   Step 4: RAG over ChromaDB
│   │   │   ├── conflict_detection.py    Step 5: Guideline vs patient gaps
│   │   │   ├── synthesis.py             Step 6: the model's opinion only
│   │   │   ├── fhir_adapter.py          FHIR bundle -> patient text adapter (switched off)
│   │   │   └── cds_hooks.py             CDS Hooks integration (switched off)
│   │   ├── models/schemas.py       <- Pydantic data models
│   │   ├── mcp_server.py           <- Model Context Protocol server (switched off)
│   │   ├── data/clinical_guidelines.json  <- 62 guidelines, 14 specialty groupings (16 raw labels)
│   │   └── api/                    <- REST + WebSocket + demo + feedback endpoints (FHIR and CDS Hooks switched off)
│   ├── tracks/                <- Experimental pipeline variants
│   │   ├── shared/            <- Cross-track utilities
│   │   ├── rag_variants/      <- Chunking & embedding experiments
│   │   ├── iterative/         <- Serial iterative refinement
│   │   └── arbitrated/        <- Parallel specialists + arbiter
│   ├── validation/            <- External dataset validation + tool/safety evals
│   │   ├── harness_*.py       <- 8 dataset harnesses (medqa, medqa5, medmcqa,
│   │   │                         pubmedqa, mmlu_medical, headqa, mtsamples, pmc)
│   │   ├── eval_*.py          <- Tool/safety evals (rag, drug_interactions,
│   │   │                         synthesis_faithfulness, calibration, safety, metrics)
│   │   └── run_validation.py  <- Unified CLI (dataset flags + --rag-quality/--ddi-eval/--safety)
│   ├── upgrade_benchmark.py   <- Paired McNemar A/B (baseline vs MedGemma 1.5 4B, backend root)
│   └── tests/                 <- pytest offline unit tests
│       └── interlock/         <- proof suite: lying model, broken sources, fault matrix
└── src/frontend/              <- Next.js 16 + React 19 + TypeScript
    └── src/
        ├── components/        <- PatientInput, AgentPipeline, InterlockReport, WarningBanner, FeedbackWidget
        └── hooks/             <- WebSocket state management
```

---

## Conventions

- **Python style:** Pydantic v2 for all data models, async throughout, type hints everywhere
- **LLM calls:** Always go through `app/services/medgemma.py` — never instantiate the OpenAI SDK directly
- **Structured output:** Use `medgemma.generate_structured(prompt, response_model)` with Pydantic models
- **Temperature conventions:** 0.1 for safety-critical/extraction, 0.2-0.3 for reasoning/synthesis
- **Error handling:** Degrade to `not_checked`, never to a clean-looking result. Return partial results rather than crashing
- **Model-facing types:** carry no status, receipt or source fields; the report is assembled by code
- **No framework dependencies:** Custom orchestrator, no LangChain/LlamaIndex
- **Checks before a merge:** CI runs `pytest tests` and the frontend's `npx tsc --noEmit` and `npm run build` on every pull request. Merge only when it passes. A skipped test fails the run
- **Frontend look:** No emoji; icons are inline SVGs. The red safety warning (`WarningBanner`) stays first on the page

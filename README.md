# Clinical Trial Matching Agent

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi)
![LangGraph](https://img.shields.io/badge/LangGraph-ReAct_Agent-orange)
![FAISS](https://img.shields.io/badge/Vector_Search-FAISS-red)
![Ollama](https://img.shields.io/badge/LLM-Ollama_llama3.2-purple)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)
![CI](https://img.shields.io/github/actions/workflow/status/YOUR_USERNAME/clinical-trial-agent/ci.yml?label=CI)

> An agentic AI system that semantically matches oncology patients to active clinical trials — with multi-step reasoning, per-criterion eligibility analysis, and zero patient data leaving the organisation.

---

## The Problem

Clinical trial enrolment is one of the most under-solved problems in oncology. Less than 5% of adult cancer patients participate in clinical trials, and a key reason is the **manual matching bottleneck**: a clinical research coordinator must read through dozens of dense eligibility criteria documents — exclusion lists, lab thresholds, mutation requirements, prior treatment conditions — for every single patient.

This process takes **2–4 hours per patient**. It is error-prone, inconsistent across coordinators, and simply does not scale.

The core challenge is not just retrieval — it is **reasoning**. Finding a relevant trial is step one. The real work is going criterion by criterion and determining: does this patient qualify, and if not, why exactly?

---

## Why This Architecture

This project makes deliberate architectural choices. Here is the reasoning behind each one.

### Why an Agent, not simple RAG?

A naive approach would be to embed trials, retrieve the top-k, and ask an LLM "does this patient qualify?". That works for demos. It fails in practice because:

1. **Eligibility criteria are long and structured.** A single trial may have 30+ criteria across inclusion and exclusion sections. Dumping all of it into one LLM prompt produces hallucinated or skipped assessments.
2. **Matching requires iteration.** The agent may retrieve a trial, find it needs more detail, and call `get_trial_details` before it can reason properly. A static RAG pipeline cannot do this.
3. **Verdict structure matters.** Clinical coordinators need to know *which specific criterion* caused a PASS, FAIL, or GAP — not a paragraph summary. The agent is prompted to produce structured per-criterion verdicts.

A **ReAct agent** (Reason + Act) interleaves reasoning steps with tool calls. It can decide mid-loop that it needs more information and fetch it — making it fundamentally more capable than a single retrieval + generation pass.

### Why LangGraph over LangChain Agents / AutoGen / CrewAI?

| Framework | Why not |
|-----------|---------|
| LangChain AgentExecutor | Black-box execution, poor state visibility, hard to stream |
| AutoGen | Multi-agent overhead for a single-agent task; heavier dependency |
| CrewAI | Designed for multi-role crews; overkill here, adds latency |
| **LangGraph** | ✅ Explicit state graph, built-in cycles, first-class streaming, minimal overhead |

LangGraph's `StateGraph` gives us a **directed graph with cycles** — the agent node calls tools, tools return to the agent, and the loop continues until the LLM stops calling tools. The state (`AgentState`) is explicit and inspectable at every step. This makes streaming natural: each graph transition emits a chunk.

### Why FAISS over ChromaDB / Pinecone / Weaviate?

The vector store choice was evaluated against three hard constraints: **no external data transmission, zero infrastructure overhead, and friction-free deployment across environments** (Windows dev machines, Linux CI runners, Docker containers).

| Store | Why not |
|-------|---------|
| ChromaDB | Requires compiling `hnswlib` from C++ — breaks on Windows without Build Tools, complicates CI |
| Pinecone | Managed and scalable — but patient data leaves the organisation, a non-starter for clinical use |
| Weaviate | Feature-rich — but requires a dedicated Docker service, adding operational complexity |
| **FAISS** | ✅ Pre-built wheel, in-process, battle-tested at Meta scale, zero server, zero compilation |

FAISS ships as a pure Python wheel (`faiss-cpu`) — `pip install` and it works, everywhere. For a corpus of hundreds to low thousands of trials, it is more than sufficient: the index fits in RAM, search latency is sub-millisecond, and LangChain's FAISS wrapper provides `similarity_search_with_relevance_scores` out of the box. The index persists to disk and reloads at startup with no rebuild.

### Why a Local LLM (Ollama) over OpenAI / Anthropic API?

Patient data is sensitive. Sending a patient profile — diagnosis, treatment history, mutation status — to a third-party API is a compliance risk (HIPAA, GDPR).

Ollama runs `llama3.2:3b` locally:
- **No data leaves the machine** — inference is fully on-premise
- **No per-token cost** — unlimited requests
- **No internet dependency** — works in air-gapped environments
- **Tool-calling support** — `llama3.2:3b` supports structured function calling, which LangGraph requires for the ReAct loop

The trade-off is latency (~2–5 min on CPU vs ~10 sec on GPU). On a machine with an NVIDIA GPU, Ollama uses it automatically and the gap closes.

### Why FastAPI with Streaming?

The agent takes multiple LLM calls to complete. Without streaming, the user stares at a blank screen for minutes. With streaming, each agent step (tool call, tool result, final answer) is emitted as a newline-delimited JSON event the moment it happens.

FastAPI's `StreamingResponse` with `async for` over LangGraph's `astream()` makes this clean. The `/match` endpoint streams NDJSON — one JSON object per line — so any HTTP client can consume the reasoning trace in real time.

---

## Architecture

```mermaid
flowchart TD
    subgraph CLIENTS["Client Layer"]
        A1[Swagger UI]
        A2[REST Client]
        A3[EHR / Portal]
    end

    subgraph API["FastAPI + Uvicorn  ·  :8000"]
        B1[POST /setup]
        B2[POST /match\nstreaming NDJSON]
        B3[POST /match/sync]
        B4[GET /trials]
        B5[GET /health]
    end

    subgraph AGENT["LangGraph ReAct Agent"]
        C1[Agent Node\nllama3.2:3b via Ollama]
        C2[search_trials\nFAISS semantic search]
        C3[check_patient_eligibility\nper-criterion analysis]
        C4[get_trial_details\nNCT ID lookup]
        C1 -->|tool call| C2
        C1 -->|tool call| C3
        C1 -->|tool call| C4
        C2 -->|result| C1
        C3 -->|result| C1
        C4 -->|result| C1
    end

    subgraph DATA["Data Layer"]
        D1[FAISS Vector Index\nfaiss_db/index.faiss]
        D2[Trial Metadata\nfaiss_db/trials_meta.json]
    end

    subgraph LLM["LLM Layer"]
        E1[Ollama  ·  :11434\nllama3.2:3b]
    end

    subgraph INGEST["Ingestion Pipeline  POST /setup"]
        F1[ClinicalTrials.gov API]
        F2[MiniLM-L6-v2\nEmbeddings]
        F3[FAISS Index Build]
        F1 --> F2 --> F3
    end

    CLIENTS --> API
    B2 & B3 --> AGENT
    C2 --> D1
    C4 --> D2
    C1 --> E1
    F3 --> D1
```

---

## Agent Reasoning Flow

When a patient profile hits `/match`, the agent runs this loop:

```
1. THINK  → "I need to find trials relevant to this patient's NSCLC Stage IIIB diagnosis"
2. ACT    → search_trials("NSCLC Stage IIIB adenocarcinoma prior platinum chemotherapy")
3. OBSERVE→ Returns Trial A (NCT...) and Trial B (NCT...) with eligibility criteria text
4. THINK  → "I found 2 trials. Let me check Trial A's eligibility criteria against the patient"
5. ACT    → check_patient_eligibility(patient_profile, trial_criteria, "NCT...")
6. OBSERVE→ Structured prompt returned with PASS/FAIL/GAP breakdown
7. THINK  → "Trial A looks eligible. Let me check Trial B"
8. ACT    → check_patient_eligibility(...)
9. OBSERVE→ HARD FAIL on checkpoint inhibitor requirement
10. THINK → "I have enough to give a final recommendation"
11. OUTPUT→ Structured verdict for both trials with per-criterion reasoning
```

Each step is streamed to the client as it happens via the `/match` endpoint.

---

## Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| API | FastAPI + Uvicorn | Async-native, auto Swagger UI, NDJSON streaming |
| Agent | LangGraph ReAct | Explicit state graph, cyclic tool calls, streamable |
| LLM | llama3.2:3b via Ollama | Tool-calling support, fully local, HIPAA-safe |
| Vector Search | FAISS (faiss-cpu) | Pre-built wheel, in-process, no server needed |
| Embeddings | MiniLM-L6-v2 | 384-dim, 80 MB, strong medical text performance |
| Data Source | ClinicalTrials.gov API v2 | Real-time recruiting trials, free, no auth |
| Validation | Pydantic v2 | Strict schema for patient profiles and responses |
| Container | Docker + Compose | Reproducible multi-service deploy |
| CI/CD | GitHub Actions | Lint → smoke test → Docker build → push |

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Ollama status, FAISS status, trial count |
| `POST` | `/setup` | Fetch trials from ClinicalTrials.gov, embed, build FAISS index |
| `GET` | `/trials` | List all indexed trials |
| `POST` | `/match` | Match patient — streaming NDJSON (one event per agent step) |
| `POST` | `/match/sync` | Match patient — wait for full response |
| `GET` | `/docs` | Swagger UI |

### Streaming Response Format (`/match`)

Each line is a JSON object:

```jsonl
{"type": "trace", "step": 1, "event": "tool_call",   "tool": "search_trials",            "input": "..."}
{"type": "trace", "step": 2, "event": "tool_result",  "tool": "search_trials",            "output": "..."}
{"type": "trace", "step": 3, "event": "tool_call",    "tool": "check_patient_eligibility","input": "..."}
{"type": "trace", "step": 4, "event": "tool_result",  "tool": "check_patient_eligibility","output": "..."}
{"type": "result", "patient_id": "PATIENT_001", "recommendation": "...", "agent_steps": 4, "runtime_seconds": 142.3}
```

---

## Sample Output

```json
{
  "patient_id": "PATIENT_001",
  "recommendation": "TRIAL 1: NCT0XXXXXXX — Adaptive Radiation Planning for NSCLC\n\nELIGIBILITY ANALYSIS:\n* Age 54: PASS\n* NSCLC histologically confirmed: PASS\n* ECOG 1: PASS\n* Prior platinum chemotherapy: PASS\n* Active CNS metastases: PASS (none reported)\n* Organ function (creatinine, bilirubin, ALT): PASS\n\nOVERALL: LIKELY ELIGIBLE\nNote: Recommend confirming absence of new CNS metastases via recent imaging.\n\nTRIAL 2: NCT0YYYYYYY — PET-Guided SBRT for Oligoprogressive NSCLC\n\nELIGIBILITY ANALYSIS:\n* Progression on checkpoint inhibitor: HARD FAIL\n  (Patient received cisplatin/pemetrexed — not immunotherapy)\n\nOVERALL: NOT ELIGIBLE",
  "agent_steps": 4,
  "runtime_seconds": 142.3
}
```

---

## Getting Started

### Option A — Docker (recommended)

```bash
# 1. Clone and start
git clone https://github.com/YOUR_USERNAME/clinical-trial-agent.git
cd clinical-trial-agent
docker compose up --build

# 2. Wait for llama3.2:3b to download (~2 GB, one-time)
# Watch for: [STARTUP] Agent graph compiled. Ready.

# 3. Open Swagger
# http://localhost:8000/docs
```

Then in Swagger:
1. **POST /setup** — index trials (choose a condition, e.g. `"breast cancer"`)
2. **POST /match/sync** — paste a patient profile, get eligibility analysis

### Option B — Local (without Docker)

**Prerequisites:** Python 3.12, [Ollama](https://ollama.com) installed

```bash
# Pull the model
ollama pull llama3.2:3b

# Set up environment
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# Start the API
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Patient Profile Schema

```json
{
  "patient_id": "PATIENT_001",
  "age": 54,
  "gender": "female",
  "diagnosis": "Non-Small Cell Lung Cancer (NSCLC)",
  "stage": "Stage IIIB",
  "histology": "adenocarcinoma",
  "prior_treatments": ["cisplatin", "pemetrexed"],
  "treatment_outcome": "progressive disease after first-line platinum-based chemotherapy",
  "mutations": { "EGFR": "negative", "ALK": "negative", "PD_L1": "unknown" },
  "performance_status": "ECOG 1",
  "organ_function": { "creatinine": "normal", "bilirubin": "normal", "ALT": "normal" },
  "comorbidities": ["hypertension"],
  "active_CNS_metastases": false,
  "recent_imaging": "CT scan 3 weeks ago"
}
```

---

## Project Structure

```
clinical-trial-agent/
├── main.py                  # FastAPI app — all routes + agent
├── agent.py                 # Standalone CLI agent
├── setup.py                 # Standalone CLI setup (fetch + embed)
├── patient.py               # Test patient profile helper
├── requirements.txt
├── .env                     # Config — model, API URLs, paths
├── Dockerfile
├── docker-compose.yml
├── .github/
│   └── workflows/
│       └── ci.yml           # Lint → install → Docker build → push
└── faiss_db/                # Created on first POST /setup
    ├── index.faiss
    ├── index.pkl
    └── trials_meta.json
```

---

## CI/CD Pipeline

```
Push to main/develop
        │
        ├── Lint (flake8)
        ├── Install & Smoke Test (import checks)
        └── Docker Build
                │
                └── [main only] Push to Docker Hub
                    tags: :latest  :${{ github.sha }}
```

**Required GitHub Secrets:**
- `DOCKER_USERNAME` — Docker Hub username
- `DOCKER_TOKEN` — Docker Hub access token

---

## Resource Requirements

| Component | RAM | Disk |
|-----------|-----|------|
| llama3.2:3b (Ollama) | ~2.0 GB | ~2.0 GB |
| MiniLM-L6-v2 | ~0.1 GB | ~80 MB |
| FAISS + LangGraph | ~0.3 GB | ~10 MB |
| FastAPI + Uvicorn | ~0.2 GB | — |
| **Total** | **~2.6 GB** | **~2.1 GB** |

> GPU optional but recommended. Ollama auto-detects NVIDIA GPUs — inference drops from ~5 min to ~30 sec.

---

## Roadmap

- [ ] FHIR API integration for live patient data ingestion
- [ ] OpenFDA drug label tool for adverse event cross-checking
- [ ] Multi-condition indexing (index trials across multiple diseases)
- [ ] Confidence scoring per eligibility verdict
- [ ] Frontend dashboard for coordinator review
- [ ] Support for larger models (llama3.1:8b, mistral:7b) via config

---

## License

MIT

"""
main.py — FastAPI server for the Clinical Trial Matching Agent.

Endpoints:
  POST /match         — match a patient to trials (streaming)
  POST /match/sync    — match a patient to trials (full response, no streaming)
  POST /setup         — fetch + embed trials from ClinicalTrials.gov
  GET  /trials        — list all indexed trials
  GET  /health        — check Ollama + FAISS connectivity

Run with:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import json
import time
import asyncio
import requests
from typing import AsyncGenerator, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing import Annotated
from typing_extensions import TypedDict

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
FAISS_PATH = os.getenv("FAISS_PATH", "./faiss_db")
TRIALS_META_PATH = os.getenv("TRIALS_META_PATH", "./faiss_db/trials_meta.json")
CT_API_URL = os.getenv("CLINICAL_TRIALS_API", "https://clinicaltrials.gov/api/v2/studies")

# ── Globals (loaded once at startup) ─────────────────────────────────────────
embeddings_model: Optional[HuggingFaceEmbeddings] = None
vectorstore: Optional[FAISS] = None
trials_metadata: dict = {}  # nct_id -> trial dict
llm = None
agent_app = None


# ── Lifespan (startup/shutdown) ───────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and vector store once at startup."""
    global embeddings_model, vectorstore, trials_metadata, llm, agent_app

    print("[STARTUP] Loading MiniLM-L6-v2 embedding model...")
    embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("[STARTUP] Loading FAISS index...")
    index_file = os.path.join(FAISS_PATH, "index.faiss")
    if os.path.exists(index_file) and os.path.exists(TRIALS_META_PATH):
        try:
            vectorstore = FAISS.load_local(
                FAISS_PATH, embeddings_model, allow_dangerous_deserialization=True
            )
            with open(TRIALS_META_PATH, "r") as f:
                trials_metadata = json.load(f)
            print(f"[STARTUP] FAISS ready — {len(trials_metadata)} trials indexed.")
        except Exception as e:
            print(f"[STARTUP] Could not load FAISS index: {e}. Call POST /setup first.")
            vectorstore = None
    else:
        print("[STARTUP] No FAISS index found. Call POST /setup first.")
        vectorstore = None

    print(f"[STARTUP] Connecting to Ollama model: {OLLAMA_MODEL}...")
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        num_predict=2048,
    )

    agent_app = build_agent()
    print("[STARTUP] Agent graph compiled. Ready.")

    yield

    print("[SHUTDOWN] Cleaning up...")


# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Clinical Trial Matching Agent",
    description="Agentic AI that matches patients to clinical trials using phi3:mini + MiniLM + LangGraph",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic Models ───────────────────────────────────────────────────────────
class PatientProfile(BaseModel):
    patient_id: str = Field(..., example="PATIENT_001")
    age: int = Field(..., example=54)
    gender: str = Field(..., example="female")
    diagnosis: str = Field(..., example="Non-Small Cell Lung Cancer (NSCLC)")
    stage: str = Field(..., example="Stage IIIB")
    histology: Optional[str] = Field(None, example="adenocarcinoma")
    prior_treatments: list[str] = Field(..., example=["cisplatin", "pemetrexed"])
    treatment_outcome: Optional[str] = Field(
        None, example="progressive disease after first-line platinum-based chemotherapy"
    )
    mutations: Optional[dict] = Field(None, example={"EGFR": "negative", "ALK": "negative", "PD_L1": "unknown"})
    performance_status: Optional[str] = Field(None, example="ECOG 1")
    organ_function: Optional[dict] = Field(None, example={"creatinine": "normal", "bilirubin": "normal"})
    comorbidities: Optional[list[str]] = Field(default=[], example=["hypertension"])
    active_CNS_metastases: Optional[bool] = Field(False)
    recent_imaging: Optional[str] = Field(None, example="CT scan 3 weeks ago")


class MatchResponse(BaseModel):
    patient_id: str
    recommendation: str
    agent_steps: int
    runtime_seconds: float


class SetupRequest(BaseModel):
    condition: str = Field("non-small cell lung cancer", example="non-small cell lung cancer")
    page_size: int = Field(2, ge=1, le=50, example=2)


class SetupResponse(BaseModel):
    trials_fetched: int
    trials_indexed: int
    message: str


class TrialSummary(BaseModel):
    nct_id: str
    title: str
    phase: str
    status: str
    conditions: str
    interventions: str


class TrialsListResponse(BaseModel):
    total: int
    trials: list[TrialSummary]


class HealthResponse(BaseModel):
    status: str
    ollama: str
    faiss: str
    trials_indexed: int
    model: str


# ── Helpers ───────────────────────────────────────────────────────────────────
def format_patient(p: PatientProfile) -> str:
    """Convert PatientProfile to plain-English string for the agent."""
    mutations_str = ", ".join([f"{k} {v}" for k, v in (p.mutations or {}).items()])
    organ_str = ", ".join([f"{k} {v}" for k, v in (p.organ_function or {}).items()])
    return f"""
Patient ID: {p.patient_id}
Age: {p.age} years old
Gender: {p.gender}
Primary Diagnosis: {p.diagnosis}, {p.stage}
Histology: {p.histology or 'not specified'}
Prior Treatments: {', '.join(p.prior_treatments)}
Treatment History: {p.treatment_outcome or 'not specified'}
Molecular Profile: {mutations_str or 'not specified'}
Performance Status: {p.performance_status or 'not specified'}
Organ Function: {organ_str or 'not specified'}
Comorbidities: {', '.join(p.comorbidities or [])}
Active CNS Metastases: {p.active_CNS_metastases}
Recent Imaging: {p.recent_imaging or 'not specified'}
""".strip()


def require_collection():
    """Raise 503 if no trials have been indexed yet."""
    if vectorstore is None or not trials_metadata:
        raise HTTPException(
            status_code=503,
            detail="No trials indexed. Call POST /setup first."
        )


# ── Tools (defined here so they close over globals) ──────────────────────────
def build_tools():

    @tool
    def search_trials(query: str) -> str:
        """
        Search the clinical trials vector store using semantic similarity.
        Use this to find trials relevant to a patient's diagnosis, treatment
        history, or specific clinical characteristics.
        Input: natural language query.
        Returns: matching trial titles, NCT IDs, and eligibility criteria.
        """
        k = min(2, len(trials_metadata))
        results = vectorstore.similarity_search_with_relevance_scores(query, k=k)
        parts = []
        for i, (doc, score) in enumerate(results):
            meta = doc.metadata
            similarity = round(score * 100, 1)
            parts.append(
                f"TRIAL {i+1}\n"
                f"NCT ID: {meta['nct_id']}\n"
                f"Title: {meta['title']}\n"
                f"Phase: {meta['phase']} | Status: {meta['status']}\n"
                f"Conditions: {meta['conditions']}\n"
                f"Interventions: {meta['interventions']}\n"
                f"Age Range: {meta['min_age']} to {meta['max_age']}\n"
                f"Sex: {meta['sex']}\n"
                f"Semantic Similarity: {similarity}%\n"
                f"Eligibility Criteria:\n{meta['eligibility_criteria']}\n"
            )
        return "\n---\n".join(parts)

    @tool
    def check_patient_eligibility(patient_profile: str, trial_criteria: str, nct_id: str) -> str:
        """
        Analyse whether a patient meets a trial's eligibility criteria.
        Goes through each inclusion and exclusion criterion one by one.
        Use this after search_trials for deep eligibility reasoning on a specific trial.
        Input: patient_profile (plain text), trial_criteria (eligibility text), nct_id (trial ID).
        Returns: per-criterion verdict — PASS, HARD FAIL, SOFT GAP, or UNKNOWN.
        """
        return f"""
ELIGIBILITY ANALYSIS REQUEST
Trial: {nct_id}

PATIENT:
{patient_profile}

TRIAL CRITERIA:
{trial_criteria}

Instructions:
- Go through each criterion
- For each: PASS / HARD FAIL / SOFT GAP / UNKNOWN
- HARD FAIL = definitively does not qualify, cannot be resolved
- SOFT GAP = might qualify but something is missing or needs confirmation
- UNKNOWN = insufficient patient data to determine
- End with OVERALL RECOMMENDATION: ELIGIBLE / LIKELY ELIGIBLE / NEEDS MORE INFO / NOT ELIGIBLE
""".strip()

    @tool
    def get_trial_details(nct_id: str) -> str:
        """
        Get full stored details for a specific trial by NCT ID.
        Use when you need the complete eligibility criteria for a trial already identified.
        Input: NCT ID string e.g. NCT04123456
        Returns: full trial metadata and eligibility criteria.
        """
        trial = trials_metadata.get(nct_id)
        if not trial:
            return f"Trial {nct_id} not found in local index."
        return (
            f"NCT ID: {trial['nct_id']}\nTitle: {trial['title']}\n"
            f"Phase: {trial['phase']}\nStatus: {trial['status']}\nFull Text:\n{trial['text']}"
        )

    return [search_trials, check_patient_eligibility, get_trial_details]


# ── Agent Graph ───────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a clinical trial matching agent. Your goal is to determine
whether a patient is eligible for available clinical trials.

You have access to these tools:
- search_trials: semantically search for relevant trials
- get_trial_details: retrieve full details of a specific trial by NCT ID
- check_patient_eligibility: deep eligibility analysis for a patient against a trial

Your reasoning process:
1. Use search_trials to find the most relevant trials for the patient
2. For each trial, use check_patient_eligibility to analyse criteria in detail
3. Classify each criterion: PASS, HARD FAIL, SOFT GAP, or UNKNOWN
4. Give a final recommendation per trial with clear explanation of any gaps

Be specific. Never skip eligibility criteria. Your output guides a clinical research coordinator."""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def build_agent():
    tools = build_tools()
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState) -> AgentState:
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


def build_query(patient_text: str) -> str:
    return f"""
Find clinical trials that this patient may be eligible for and analyse their eligibility in detail.

{patient_text}

Search for relevant trials, then for each trial found, go through every eligibility criterion
and tell me if the patient PASSES, HARD FAILS, has a SOFT GAP, or if information is UNKNOWN.
Give a final recommendation for each trial.
""".strip()


# ── Streaming Generator ───────────────────────────────────────────────────────
async def stream_agent_response(patient: PatientProfile) -> AsyncGenerator[str, None]:
    """
    Runs the agent and streams back:
    - [TRACE] events for each agent step
    - [RESULT] the final recommendation
    All as newline-delimited JSON (NDJSON) for easy parsing by any client.
    """
    patient_text = format_patient(patient)
    query = build_query(patient_text)
    t0 = time.time()
    step = 0

    try:
        state = {"messages": [HumanMessage(content=query)]}

        async for chunk in agent_app.astream(state, stream_mode="values"):
            messages = chunk.get("messages", [])
            if not messages:
                continue

            last_msg = messages[-1]
            step += 1

            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                for tc in last_msg.tool_calls:
                    event = {
                        "type": "trace",
                        "step": step,
                        "event": "tool_call",
                        "tool": tc["name"],
                        "input": str(tc.get("args", {}))[:200]
                    }
                    yield json.dumps(event) + "\n"
                    await asyncio.sleep(0)

            elif hasattr(last_msg, "type") and last_msg.type == "tool":
                event = {
                    "type": "trace",
                    "step": step,
                    "event": "tool_result",
                    "tool": last_msg.name,
                    "output": str(last_msg.content)[:300]
                }
                yield json.dumps(event) + "\n"
                await asyncio.sleep(0)

            elif hasattr(last_msg, "content") and last_msg.content:
                if not (hasattr(last_msg, "tool_calls") and last_msg.tool_calls):
                    runtime = round(time.time() - t0, 2)
                    event = {
                        "type": "result",
                        "patient_id": patient.patient_id,
                        "recommendation": last_msg.content,
                        "agent_steps": step,
                        "runtime_seconds": runtime
                    }
                    yield json.dumps(event) + "\n"
                    await asyncio.sleep(0)

    except Exception as e:
        error_event = {"type": "error", "message": str(e)}
        yield json.dumps(error_event) + "\n"


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check Ollama, FAISS, and trial index status."""

    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        ollama_status = "ok" if r.status_code == 200 else "unreachable"
    except Exception:
        ollama_status = "unreachable — is Ollama running?"

    try:
        count = len(trials_metadata) if trials_metadata else 0
        faiss_status = "ok" if vectorstore is not None else "not loaded"
    except Exception:
        count = 0
        faiss_status = "error"

    overall = "healthy" if ollama_status == "ok" and faiss_status == "ok" else "degraded"

    return HealthResponse(
        status=overall,
        ollama=ollama_status,
        faiss=faiss_status,
        trials_indexed=count,
        model=OLLAMA_MODEL
    )


@app.post("/setup", response_model=SetupResponse, tags=["Setup"])
async def setup_trials(req: SetupRequest):
    """
    Fetch trials from ClinicalTrials.gov, embed with MiniLM, store in FAISS.
    Call this once before using /match. Safe to re-run — rebuilds the index.
    """
    global vectorstore, trials_metadata, agent_app

    # 1. Fetch from API
    try:
        params = {
            "query.cond": req.condition,
            "query.term": "phase 2 OR phase 3",
            "filter.overallStatus": "RECRUITING",
            "pageSize": req.page_size,
            "format": "json",
            "fields": "NCTId,BriefTitle,EligibilityCriteria,OverallStatus,Phase,Condition,InterventionName"
        }
        response = requests.get(CT_API_URL, params=params, timeout=30)
        response.raise_for_status()
        studies = response.json().get("studies", [])
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"ClinicalTrials.gov API error: {str(e)}")

    if not studies:
        raise HTTPException(status_code=404, detail="No trials found for this condition.")

    # 2. Extract metadata
    def extract(study):
        p = study.get("protocolSection", {})
        id_m = p.get("identificationModule", {})
        status_m = p.get("statusModule", {})
        elig_m = p.get("eligibilityModule", {})
        design_m = p.get("designModule", {})
        cond_m = p.get("conditionsModule", {})
        int_m = p.get("armsInterventionsModule", {})
        interventions = [i.get("name", "") for i in int_m.get("interventions", [])]
        return {
            "nct_id": id_m.get("nctId", "UNKNOWN"),
            "title": id_m.get("briefTitle", "No title"),
            "status": status_m.get("overallStatus", "UNKNOWN"),
            "phase": ", ".join(design_m.get("phases", [])),
            "conditions": ", ".join(cond_m.get("conditions", [])),
            "interventions": ", ".join(interventions),
            "eligibility_criteria": elig_m.get("eligibilityCriteria", ""),
            "min_age": elig_m.get("minimumAge", "N/A"),
            "max_age": elig_m.get("maximumAge", "N/A"),
            "sex": elig_m.get("sex", "ALL"),
        }

    trials = [extract(s) for s in studies]

    # 3. Build FAISS index from documents
    docs = []
    new_metadata = {}
    for trial in trials:
        text = (
            f"Trial: {trial['title']}\n"
            f"Conditions: {trial['conditions']}\n"
            f"Eligibility Criteria:\n{trial['eligibility_criteria']}"
        )
        meta = {
            "nct_id": trial["nct_id"],
            "title": trial["title"],
            "status": trial["status"],
            "phase": trial["phase"],
            "conditions": trial["conditions"],
            "interventions": trial["interventions"],
            "min_age": trial["min_age"],
            "max_age": trial["max_age"],
            "sex": trial["sex"],
            "eligibility_criteria": trial["eligibility_criteria"][:2000],
        }
        docs.append(Document(page_content=text, metadata=meta))
        new_metadata[trial["nct_id"]] = {**meta, "text": text}

    vectorstore = FAISS.from_documents(docs, embeddings_model)

    # 4. Persist index and metadata
    os.makedirs(FAISS_PATH, exist_ok=True)
    vectorstore.save_local(FAISS_PATH)
    trials_metadata = new_metadata
    with open(TRIALS_META_PATH, "w") as f:
        json.dump(trials_metadata, f, indent=2)

    agent_app = build_agent()

    return SetupResponse(
        trials_fetched=len(trials),
        trials_indexed=len(trials_metadata),
        message=f"Successfully indexed {len(trials)} trials for '{req.condition}'."
    )


@app.get("/trials", response_model=TrialsListResponse, tags=["Trials"])
async def list_trials():
    """List all trials currently indexed in FAISS."""
    require_collection()
    trials = [
        TrialSummary(
            nct_id=m["nct_id"],
            title=m["title"],
            phase=m["phase"],
            status=m["status"],
            conditions=m["conditions"],
            interventions=m["interventions"],
        )
        for m in trials_metadata.values()
    ]
    return TrialsListResponse(total=len(trials), trials=trials)


@app.post("/match", tags=["Matching"])
async def match_patient_streaming(patient: PatientProfile):
    """
    Match a patient to trials — **streaming response**.

    Returns newline-delimited JSON (NDJSON). Each line is one of:
    - `{"type": "trace", "step": N, "event": "tool_call", "tool": "...", "input": "..."}`
    - `{"type": "trace", "step": N, "event": "tool_result", "tool": "...", "output": "..."}`
    - `{"type": "result", "patient_id": "...", "recommendation": "...", "agent_steps": N, "runtime_seconds": N}`
    - `{"type": "error", "message": "..."}`

    Stream with: `curl -N -X POST http://localhost:8000/match -H 'Content-Type: application/json' -d '{...}'`
    """
    require_collection()
    return StreamingResponse(
        stream_agent_response(patient),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no"}
    )


@app.post("/match/sync", response_model=MatchResponse, tags=["Matching"])
async def match_patient_sync(patient: PatientProfile):
    """
    Match a patient to trials — **full response** (no streaming).
    Waits for the agent to complete then returns the full recommendation.
    Use /match (streaming) for better UX in production.
    """
    require_collection()
    patient_text = format_patient(patient)
    query = build_query(patient_text)
    t0 = time.time()

    try:
        final_state = await agent_app.ainvoke({"messages": [HumanMessage(content=query)]})
        recommendation = final_state["messages"][-1].content
        runtime = round(time.time() - t0, 2)
        steps = len(final_state["messages"])
        return MatchResponse(
            patient_id=patient.patient_id,
            recommendation=recommendation,
            agent_steps=steps,
            runtime_seconds=runtime
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

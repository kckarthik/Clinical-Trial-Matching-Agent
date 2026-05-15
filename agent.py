"""
agent.py — LangGraph ReAct agent for patient-to-trial matching.

The agent dynamically decides which tools to call based on the query.
It reasons over retrieved trial criteria and produces a match verdict
with gap explanation for each trial.

Run after setup.py:
    python agent.py
"""

import os
import json
import time
from typing import Annotated
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_MODEL     = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL  = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
FAISS_PATH       = os.getenv("FAISS_PATH", "./faiss_db")
TRIALS_META_PATH = os.getenv("TRIALS_META_PATH", "./faiss_db/trials_meta.json")

# ── Simple Console Tracer ─────────────────────────────────────────────────────
class ConsoleTracer:
    """Prints every agent step to stdout in a structured way."""

    def __init__(self):
        self.trace_id = f"trace_{int(time.time())}"
        self.step = 0
        print(f"\n{'='*60}")
        print(f"  LANGFUSE TRACE: {self.trace_id}")
        print(f"{'='*60}")

    def log(self, event: str, data: dict):
        self.step += 1
        print(f"\n[TRACE {self.trace_id}] Step {self.step}: {event}")
        for k, v in data.items():
            val = str(v)[:300] + "..." if len(str(v)) > 300 else str(v)
            print(f"  {k}: {val}")

    def log_tool_call(self, tool_name: str, inputs: dict, output: str, latency_ms: float):
        self.step += 1
        print(f"\n[TOOL CALL] Step {self.step}: {tool_name}")
        print(f"  inputs:  {json.dumps(inputs)[:200]}")
        print(f"  output:  {output[:300]}...")
        print(f"  latency: {latency_ms:.0f}ms")

    def log_llm(self, prompt_tokens: int, reasoning: str, latency_ms: float):
        self.step += 1
        print(f"\n[LLM REASONING] Step {self.step}")
        print(f"  reasoning: {reasoning[:400]}...")
        print(f"  latency:   {latency_ms:.0f}ms")


tracer = ConsoleTracer()

# ── Load embedding model + FAISS ──────────────────────────────────────────────
print("\n[INIT] Loading MiniLM-L6-v2 for query embedding...")
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = None
trials_metadata = {}


def load_index():
    """Load (or reload) FAISS index and trial metadata from disk."""
    global vectorstore, trials_metadata

    index_file = os.path.join(FAISS_PATH, "index.faiss")
    if not os.path.exists(index_file):
        raise FileNotFoundError(
            f"FAISS index not found at '{FAISS_PATH}'. Run setup.py first."
        )
    if not os.path.exists(TRIALS_META_PATH):
        raise FileNotFoundError(
            f"Trial metadata not found at '{TRIALS_META_PATH}'. Run setup.py first."
        )

    print(f"[INIT] Loading FAISS index from {FAISS_PATH}...")
    vectorstore = FAISS.load_local(
        FAISS_PATH, embeddings_model, allow_dangerous_deserialization=True
    )

    print(f"[INIT] Loading trial metadata from {TRIALS_META_PATH}...")
    with open(TRIALS_META_PATH, "r") as f:
        trials_metadata = json.load(f)

    print(f"[INIT] Index loaded — {len(trials_metadata)} trials indexed.")


load_index()

# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def search_trials(query: str) -> str:
    """
    Search the clinical trials vector store using semantic similarity.
    Use this to find trials relevant to a patient's diagnosis, treatment history,
    or specific clinical characteristics.
    Input: a natural language query describing what you are looking for.
    Returns: matching trial titles, NCT IDs, and eligibility criteria.
    """
    t0 = time.time()
    k = min(2, len(trials_metadata))
    results = vectorstore.similarity_search_with_relevance_scores(query, k=k)
    latency = (time.time() - t0) * 1000

    output_parts = []
    for i, (doc, score) in enumerate(results):
        meta = doc.metadata
        similarity = round(score * 100, 1)
        output_parts.append(
            f"TRIAL {i+1}\n"
            f"NCT ID: {meta['nct_id']}\n"
            f"Title: {meta['title']}\n"
            f"Phase: {meta['phase']}\n"
            f"Status: {meta['status']}\n"
            f"Conditions: {meta['conditions']}\n"
            f"Interventions: {meta['interventions']}\n"
            f"Age Range: {meta['min_age']} to {meta['max_age']}\n"
            f"Sex: {meta['sex']}\n"
            f"Semantic Similarity: {similarity}%\n"
            f"Eligibility Criteria:\n{meta['eligibility_criteria']}\n"
        )

    output = "\n---\n".join(output_parts)
    tracer.log_tool_call("search_trials", {"query": query}, output, latency)
    return output


@tool
def check_patient_eligibility(patient_profile: str, trial_criteria: str, nct_id: str) -> str:
    """
    Analyse whether a specific patient meets a trial's eligibility criteria.
    Goes through each inclusion and exclusion criterion one by one.
    Use this after search_trials to do deep eligibility reasoning for a specific trial.
    Input: patient_profile (plain text), trial_criteria (the eligibility text), nct_id (trial ID).
    Returns: per-criterion verdict — PASS, HARD FAIL, SOFT GAP, or UNKNOWN.
    """
    t0 = time.time()
    output = f"""
ELIGIBILITY ANALYSIS REQUEST
Trial: {nct_id}

PATIENT:
{patient_profile}

TRIAL CRITERIA:
{trial_criteria}

Instructions for analysis:
- Go through each criterion in the trial
- For each criterion, assess: PASS / HARD FAIL / SOFT GAP / UNKNOWN
- HARD FAIL = patient definitively does not meet this criterion, cannot be resolved
- SOFT GAP = patient might qualify but something is missing or needs to be confirmed
- UNKNOWN = insufficient patient data to determine
- End with OVERALL RECOMMENDATION: ELIGIBLE / LIKELY ELIGIBLE / NEEDS MORE INFO / NOT ELIGIBLE
""".strip()

    latency = (time.time() - t0) * 1000
    tracer.log_tool_call("check_patient_eligibility", {"nct_id": nct_id}, output[:200], latency)
    return output


@tool
def get_trial_details(nct_id: str) -> str:
    """
    Get full stored details for a specific trial by its NCT ID.
    Use this when you need to retrieve the complete eligibility criteria
    for a trial you have already identified.
    Input: NCT ID string e.g. NCT04123456
    Returns: full trial metadata and eligibility criteria.
    """
    t0 = time.time()
    trial = trials_metadata.get(nct_id)
    if not trial:
        return f"Trial {nct_id} not found in local index."
    output = (
        f"NCT ID: {trial['nct_id']}\nTitle: {trial['title']}\n"
        f"Phase: {trial['phase']}\nStatus: {trial['status']}\nFull Text:\n{trial['text']}"
    )
    latency = (time.time() - t0) * 1000
    tracer.log_tool_call("get_trial_details", {"nct_id": nct_id}, output[:200], latency)
    return output


# ── Agent State ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ── LLM + Tools ───────────────────────────────────────────────────────────────

tools = [search_trials, check_patient_eligibility, get_trial_details]

print(f"\n[INIT] Connecting to Ollama model: {OLLAMA_MODEL}...")
llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
    num_predict=2048,
)
llm_with_tools = llm.bind_tools(tools)

# ── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a clinical trial matching agent. Your goal is to determine
whether a patient is eligible for available clinical trials.

You have access to these tools:
- search_trials: semantically search for relevant trials based on diagnosis or characteristics
- get_trial_details: retrieve full details of a specific trial by NCT ID
- check_patient_eligibility: perform deep eligibility analysis for a patient against a trial

Your reasoning process:
1. First use search_trials to find the most relevant trials for the patient
2. For each trial found, use check_patient_eligibility to analyse the criteria in detail
3. Reason carefully over each inclusion and exclusion criterion
4. Classify each criterion as: PASS, HARD FAIL, SOFT GAP, or UNKNOWN
5. Give a final recommendation with clear explanation of any gaps

Always be specific about what the patient satisfies, what they fail, and what information
is missing. Your output will be used by a clinical research coordinator to make enrollment decisions.

Be concise but thorough. Never skip eligibility criteria."""


# ── Graph Nodes ───────────────────────────────────────────────────────────────

def agent_node(state: AgentState) -> AgentState:
    """The reasoning node — LLM decides which tool to call next."""
    t0 = time.time()
    tracer.log("agent_node", {"messages_in_context": len(state["messages"])})

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)

    latency = (time.time() - t0) * 1000
    tracer.log_llm(
        prompt_tokens=0,
        reasoning=response.content if response.content else str(response.tool_calls),
        latency_ms=latency
    )
    return {"messages": [response]}


# ── Build Graph ───────────────────────────────────────────────────────────────

tool_node = ToolNode(tools)

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")

app = graph.compile()

# ── Run ───────────────────────────────────────────────────────────────────────

def run_matching(patient_profile: str):
    """Run the full agentic matching loop for a patient."""
    from patient import format_patient_for_agent, TEST_PATIENT

    # Reload index each run so CLI picks up any changes made via /setup
    load_index()

    query = f"""
Find clinical trials that this patient may be eligible for and analyse their eligibility in detail.

{patient_profile}

Search for relevant trials, then for each trial found, go through every eligibility criterion
and tell me if the patient passes, fails hard, has a soft gap, or if information is unknown.
Give a final recommendation for each trial.
""".strip()

    tracer.log("run_matching", {"patient": TEST_PATIENT["id"], "query_length": len(query)})

    print(f"\n{'='*60}")
    print(f"  PATIENT: {TEST_PATIENT['id']}")
    print(f"  QUERY: Finding and analysing trial eligibility...")
    print(f"{'='*60}")

    t0 = time.time()
    final_state = app.invoke({"messages": [HumanMessage(content=query)]})
    total_time = time.time() - t0

    final_message = final_state["messages"][-1]
    result = final_message.content

    print(f"\n{'='*60}")
    print(f"  FINAL AGENT RECOMMENDATION")
    print(f"{'='*60}")
    print(result)
    print(f"\n[TIMING] Total agent runtime: {total_time:.1f}s")
    print(f"[TIMING] Agent steps taken: {tracer.step}")

    return result


if __name__ == "__main__":
    from patient import format_patient_for_agent, TEST_PATIENT

    patient_text = format_patient_for_agent(TEST_PATIENT)
    run_matching(patient_text)

"""
setup.py — fetches 2 real NSCLC trials from ClinicalTrials.gov,
embeds eligibility criteria with MiniLM-L6-v2, stores in FAISS.

Run once before agent.py:
    python setup.py
"""

import os
import json
import requests
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

FAISS_PATH       = "./faiss_db"
TRIALS_META_PATH = "./faiss_db/trials_meta.json"
API_URL          = os.getenv("CLINICAL_TRIALS_API", "https://clinicaltrials.gov/api/v2/studies")


def fetch_trials(condition: str = "non-small cell lung cancer", page_size: int = 2) -> list[dict]:
    """Fetch trials from ClinicalTrials.gov v2 API."""
    print(f"\n[FETCH] Fetching {page_size} trials for condition: '{condition}'...")

    params = {
        "query.cond": condition,
        "query.term": "phase 2 OR phase 3",
        "filter.overallStatus": "RECRUITING",
        "pageSize": page_size,
        "format": "json",
        "fields": "NCTId,BriefTitle,OfficialTitle,EligibilityCriteria,OverallStatus,Phase,Condition,InterventionName"
    }

    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    studies = data.get("studies", [])
    print(f"[FETCH] Retrieved {len(studies)} trials from API.")
    return studies


def extract_trial_metadata(study: dict) -> dict:
    """Pull the fields we care about from raw API response."""
    protocol = study.get("protocolSection", {})

    id_module           = protocol.get("identificationModule", {})
    status_module       = protocol.get("statusModule", {})
    eligibility_module  = protocol.get("eligibilityModule", {})
    design_module       = protocol.get("designModule", {})
    conditions_module   = protocol.get("conditionsModule", {})
    interventions_module = protocol.get("armsInterventionsModule", {})

    interventions = [
        arm.get("name", "")
        for arm in interventions_module.get("interventions", [])
        if arm.get("name")
    ]

    return {
        "nct_id":               id_module.get("nctId", "UNKNOWN"),
        "title":                id_module.get("briefTitle", "No title"),
        "official_title":       id_module.get("officialTitle", ""),
        "status":               status_module.get("overallStatus", "UNKNOWN"),
        "phase":                ", ".join(design_module.get("phases", [])),
        "conditions":           ", ".join(conditions_module.get("conditions", [])),
        "interventions":        ", ".join(interventions),
        "eligibility_criteria": eligibility_module.get("eligibilityCriteria", "No eligibility criteria found."),
        "min_age":              eligibility_module.get("minimumAge", "N/A"),
        "max_age":              eligibility_module.get("maximumAge", "N/A"),
        "sex":                  eligibility_module.get("sex", "ALL"),
    }


def embed_and_store(trials: list[dict]):
    """Embed eligibility criteria and store in FAISS."""
    print(f"\n[EMBED] Loading MiniLM-L6-v2 model...")
    embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    docs = []
    trials_meta = {}

    for trial in trials:
        nct_id = trial["nct_id"]
        text = (
            f"Trial: {trial['title']}\n\n"
            f"Conditions: {trial['conditions']}\n\n"
            f"Eligibility Criteria:\n{trial['eligibility_criteria']}"
        )

        print(f"\n[EMBED] Embedding trial {nct_id}: {trial['title'][:60]}...")

        meta = {
            "nct_id":               nct_id,
            "title":                trial["title"],
            "status":               trial["status"],
            "phase":                trial["phase"],
            "conditions":           trial["conditions"],
            "interventions":        trial["interventions"],
            "min_age":              trial["min_age"],
            "max_age":              trial["max_age"],
            "sex":                  trial["sex"],
            "eligibility_criteria": trial["eligibility_criteria"][:2000],
        }
        docs.append(Document(page_content=text, metadata=meta))
        trials_meta[nct_id] = {**meta, "text": text}

    print(f"\n[FAISS] Building FAISS index...")
    vectorstore = FAISS.from_documents(docs, embeddings_model)

    os.makedirs(FAISS_PATH, exist_ok=True)
    vectorstore.save_local(FAISS_PATH)
    print(f"[FAISS] Index saved to {FAISS_PATH}")

    with open(TRIALS_META_PATH, "w") as f:
        json.dump(trials_meta, f, indent=2)
    print(f"[FAISS] Metadata saved to {TRIALS_META_PATH}")

    print(f"\n[DONE] {len(trials)} trials embedded and stored in FAISS.")
    return vectorstore


def save_raw_trials(trials: list[dict]):
    """Save raw trial data to JSON for inspection."""
    with open("trials_raw.json", "w") as f:
        json.dump(trials, f, indent=2)
    print(f"[SAVE] Raw trial data saved to trials_raw.json")


def main():
    print("=" * 60)
    print("  Clinical Trial Embedding Setup")
    print("=" * 60)

    # 1. Fetch
    raw_studies = fetch_trials(condition="non-small cell lung cancer", page_size=2)

    if not raw_studies:
        print("[ERROR] No trials fetched. Check your internet connection.")
        return

    # 2. Extract clean metadata
    trials = [extract_trial_metadata(s) for s in raw_studies]

    # 3. Print summary
    print("\n[TRIALS FETCHED]")
    for t in trials:
        print(f"  - {t['nct_id']}: {t['title'][:70]}")
        print(f"    Phase: {t['phase']} | Status: {t['status']}")
        print(f"    Conditions: {t['conditions'][:80]}")
        print(f"    Interventions: {t['interventions'][:80]}")
        print()

    # 4. Save raw
    save_raw_trials(trials)

    # 5. Embed and store
    embed_and_store(trials)

    print("\n[READY] Run agent.py to start matching patients to trials.")
    print("=" * 60)


if __name__ == "__main__":
    main()

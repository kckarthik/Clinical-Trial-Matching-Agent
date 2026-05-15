"""
patient.py — test patient profile for trial matching
"""

TEST_PATIENT = {
    "id": "PATIENT_001",
    "age": 54,
    "gender": "female",
    "diagnosis": "Non-Small Cell Lung Cancer (NSCLC)",
    "stage": "Stage IIIB",
    "histology": "adenocarcinoma",
    "prior_treatments": [
        "cisplatin",
        "pemetrexed"
    ],
    "treatment_outcome": "progressive disease after first-line platinum-based chemotherapy",
    "mutations": {
        "EGFR": "negative",
        "ALK": "negative",
        "PD_L1": "unknown"
    },
    "performance_status": "ECOG 1",
    "organ_function": {
        "creatinine": "normal",
        "bilirubin": "normal",
        "ALT": "normal"
    },
    "comorbidities": ["hypertension"],
    "active_CNS_metastases": False,
    "recent_imaging": "CT scan 3 weeks ago"
}

def format_patient_for_agent(patient: dict) -> str:
    """Convert patient dict to a plain-English profile string for the agent."""
    return f"""
Patient ID: {patient['id']}
Age: {patient['age']} years old
Gender: {patient['gender']}
Primary Diagnosis: {patient['diagnosis']}, {patient['stage']}
Histology: {patient['histology']}
Prior Treatments: {', '.join(patient['prior_treatments'])}
Treatment History: {patient['treatment_outcome']}
Molecular Profile: EGFR {patient['mutations']['EGFR']}, ALK {patient['mutations']['ALK']}, PD-L1 {patient['mutations']['PD_L1']}
Performance Status: {patient['performance_status']}
Organ Function: Creatinine {patient['organ_function']['creatinine']}, Bilirubin {patient['organ_function']['bilirubin']}, ALT {patient['organ_function']['ALT']}
Comorbidities: {', '.join(patient['comorbidities'])}
Active CNS Metastases: {patient['active_CNS_metastases']}
Recent Imaging: {patient['recent_imaging']}
""".strip()

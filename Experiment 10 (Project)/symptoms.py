import re
import json
import os
from functools import lru_cache

# Path to the large dataset
DATASET_PATH = os.path.join(os.path.dirname(__file__), "symptom_dataset_large.json")

@lru_cache(maxsize=1)
def load_dataset():
    """Load and cache the symptom dataset."""
    try:
        with open(DATASET_PATH, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        # Fallback to a minimal set if file not found
        return {
            "viral_fever": {
                "symptoms": ["fever", "fatigue", "body ache"],
                "keywords": ["weakness"],
                "severity": "low",
                "priority": 2
            }
        }

def analyze_symptoms(english_text):
    """
    Analyzes symptoms using a weighted scoring system and a large-scale dataset.
    Returns top matched diseases with confidence scores.
    """
    if not english_text or english_text.strip() == "":
        return {"predicted_diseases": [], "recommendation": "Please provide symptoms."}
    
    text = english_text.lower()
    dataset = load_dataset()
    matched_results = []

    # Define Generic vs Specific symptoms
    GENERIC_SYMPTOMS = ["fever", "redness", "itching", "nausea", "vomiting", "fatigue", "headache", "weakness", "body ache", "pain", "swelling"]

    for disease_id, data in dataset.items():
        score = 0
        max_possible_score = 0
        matched_symptoms = []

        # 1. Check Symptoms
        for symp in data["symptoms"]:
            is_generic = any(g in symp.lower() for g in GENERIC_SYMPTOMS)
            weight = 1 if is_generic else 3 # Specific symptoms are 3x more valuable
            
            max_possible_score += weight * 3
            symp_low = symp.lower()
            
            # Exact match
            if re.search(r'\b' + re.escape(symp_low) + r's?\b', text):
                score += weight * 3
                matched_symptoms.append(symp)
            # Partial match
            elif symp_low in text:
                score += weight * 1
                matched_symptoms.append(symp)

        # 2. Check Keywords
        for kw in data["keywords"]:
            is_generic = any(g in kw.lower() for g in GENERIC_SYMPTOMS)
            weight = 1 if is_generic else 2
            
            max_possible_score += weight * 2
            kw_low = kw.lower()
            if re.search(r'\b' + re.escape(kw_low) + r's?\b', text):
                score += weight * 2
                if kw not in matched_symptoms:
                    matched_symptoms.append(kw)
        if max_possible_score > 0:
            confidence = score / max_possible_score
            
            # Apply Priority Boost (Optional scaling)
            priority = data.get("priority", 1)
            confidence = confidence * (1 + (priority * 0.02)) # Subtle boost for higher priority
            confidence = min(confidence, 0.98) # Cap at 98%

            if confidence >= 0.05: # Lowered threshold to support short queries (e.g. "red bumps")
                matched_results.append({
                    "disease": disease_id,
                    "display_name": disease_id.replace("_", " ").title(),
                    "confidence": round(confidence, 2),
                    "matched_symptoms": matched_symptoms,
                    "severity": data.get("severity", "medium"),
                    "priority": priority
                })

    # Filter out placeholder/variant diseases
    matched_results = [
        r for r in matched_results 
        if not (r['disease'].lower().startswith("variant") 
        or r['disease'].lower().startswith("unknown")
        or any(char.isdigit() for char in r['disease']))
    ]

    # Sort by confidence
    matched_results = sorted(matched_results, key=lambda x: x["confidence"], reverse=True)

    # Filter top 5
    top_matches = matched_results[:5]

    if not top_matches:
        return {
            "predicted_diseases": [], 
            "recommendation": "Consult a doctor for an accurate diagnosis. Symptoms provided don't strongly match known patterns."
        }

    top_disease_info = top_matches[0]
    
    # Generate recommendation based on severity
    recommendation = ""
    if top_disease_info["severity"] == "critical":
        recommendation = "🚨 EMERGENCY: Seek immediate medical attention. This condition requires urgent care."
    elif top_disease_info["severity"] == "high":
        recommendation = "⚠️ HIGH PRIORITY: Consult a specialist as soon as possible for detailed evaluation."
    elif top_disease_info["severity"] == "medium":
        recommendation = "Consult a general practitioner for further diagnosis and treatment."
    else:
        recommendation = "Monitor your symptoms. If they persist or worsen, consult a healthcare professional."

    return {
        "predicted_diseases": top_matches,
        "top_disease": top_disease_info["disease"],
        "recommendation": recommendation
    }

import json
import random

# Load the base dataset
try:
    with open("symptom_dataset.json", "r") as f:
        base = json.load(f)
except FileNotFoundError:
    print("Error: symptom_dataset.json not found. Please create it first.")
    exit(1)

expanded = {}

# List of some generic symptoms/keywords to add variation
extra_symptoms = ["fatigue", "nausea", "headache", "dizziness", "mild fever", "body ache", "weakness"]
extra_keywords = ["uncomfortable", "lethargy", "malaise", "general weakness"]

# Generate 500+ diseases by creating variants
for i in range(1, 501):
    disease_key = f"variant_disease_{i}"
    # Pick a random base disease to derive from
    base_key = random.choice(list(base.keys()))
    base_disease = base[base_key]
    
    # Create a variant
    # We'll take symptoms from the base and add 1-2 random ones
    new_symptoms = list(set(base_disease["symptoms"] + random.sample(extra_symptoms, 2)))
    new_keywords = list(set(base_disease["keywords"] + random.sample(extra_keywords, 1)))
    
    expanded[disease_key] = {
        "symptoms": new_symptoms,
        "keywords": new_keywords,
        "severity": base_disease["severity"],
        "priority": base_disease.get("priority", 3),
        "base_type": base_key # Keep track of what it was derived from
    }

# Merge base and expanded
final_dataset = {**base, **expanded}

# Save the large dataset
with open("symptom_dataset_large.json", "w") as f:
    json.dump(final_dataset, f, indent=2)

print(f"Dataset with {len(final_dataset)} diseases created successfully!")

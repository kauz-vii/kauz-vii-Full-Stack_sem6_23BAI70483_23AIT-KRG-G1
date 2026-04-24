#!/usr/bin/env python3
"""Test lightweight retrieval system."""

from embeddings import EmbeddingsManager

# Initialize manager
mgr = EmbeddingsManager()
print("✓ EmbeddingsManager loaded (lightweight mode)")

# Test retrieval
results = mgr.retrieve("skin inflammation red bumps", k=3)
print(f"✓ Retrieved {len(results)} results")

for r in results:
    disease_name = r["disease"]
    fields = len(r["info"])
    print(f"  - {disease_name}: {fields} fields")

# Test disease lookup
disease = mgr.search_by_disease("eczema")
if disease:
    print(f"\n✓ Found eczema:")
    print(f"  Description: {disease['description'][:50]}...")
    print(f"  Symptoms: {', '.join(disease['symptoms'][:3])}")

# Test get all diseases
all_diseases = mgr.get_all_diseases()
print(f"\n✓ Knowledge base has {len(all_diseases)} diseases")
print(f"  First 5: {', '.join(all_diseases[:5])}")

print("\n✓ Lightweight retrieval system working correctly!")

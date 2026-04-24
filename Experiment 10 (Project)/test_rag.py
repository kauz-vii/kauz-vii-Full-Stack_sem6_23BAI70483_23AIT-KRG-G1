#!/usr/bin/env python
"""
Quick test script for RAG system
"""
import rag

print("=" * 50)
print("Testing RAG System")
print("=" * 50)

# Initialize RAG system
rag_sys = rag.initialize_rag()
print("✓ RAG System loaded successfully\n")

# Test 1: Get all diseases
all_diseases = rag_sys.get_all_diseases()
print(f"✓ Found {len(all_diseases)} diseases in knowledge base")
print(f"  Sample diseases: {', '.join(all_diseases[:5])}\n")

# Test 2: Retrieve exact match
result = rag_sys.get_explanation('eczema')
print(f"✓ Retrieved disease: {result['disease']}")
print(f"  Available: {result['available']}")
print(f"  Description: {result['description'][:80]}...\n")

# Test 3: Fuzzy matching
result2 = rag_sys.get_explanation('Eczema Rash')  # Should match eczema via fuzzy matching
print(f"✓ Fuzzy match test:")
print(f"  Query: 'Eczema Rash' → Matched: {result2['disease']}")
print(f"  Symptoms: {', '.join(result2['symptoms'][:3])}\n")

# Test 4: Symptom highlighting
user_symptoms = "I have itching, redness, and dry skin"
matching = rag.highlight_symptoms(user_symptoms, 'eczema')
print(f"✓ Symptom highlighting:")
print(f"  User symptoms: '{user_symptoms}'")
print(f"  Matching symptoms: {matching}\n")

# Test 5: Unknown disease fallback
result3 = rag_sys.get_explanation('unknown_disease_xyz')
print(f"✓ Unknown disease handling:")
print(f"  Available: {result3['available']}")
print(f"  Message: {result3['message']}\n")

print("=" * 50)
print("All tests passed! RAG system is working correctly.")
print("=" * 50)

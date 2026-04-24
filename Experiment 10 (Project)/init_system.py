#!/usr/bin/env python
"""
System Initialization Script
Sets up embeddings, FAISS index, and verifies hybrid pipeline
Run this once before using the app: python init_system.py
"""

import sys
from pathlib import Path

print("=" * 70)
print("🏥 AI Health Assistant - Hybrid Pipeline Initialization")
print("=" * 70)

# Step 1: Initialize embeddings
print("\n[1/4] Initializing embeddings and FAISS index...")
try:
    from embeddings import initialize_embeddings
    embeddings_mgr = initialize_embeddings()
    print("✓ Embeddings initialized")
except Exception as e:
    print(f"⚠️ Embeddings initialization: {e}")
    print("    (Will use fallback keyword matching)")

# Step 2: Initialize LLM
print("\n[2/4] Initializing offline LLM...")
try:
    from offline_llm import initialize_responder
    responder = initialize_responder(use_llama=True)
    if responder.available:
        print("✓ LLaMA available - using local LLM")
    else:
        print("⚠️ LLaMA not available - using template-based responses")
except Exception as e:
    print(f"⚠️ LLM initialization: {e}")

# Step 3: Initialize pipeline
print("\n[3/4] Initializing hybrid CNN+RAG pipeline...")
try:
    from hybrid_pipeline import initialize_pipeline
    pipeline = initialize_pipeline()
    print("✓ Hybrid pipeline initialized")
except Exception as e:
    print(f"❌ Pipeline initialization failed: {e}")
    sys.exit(1)

# Step 4: Test pipeline
print("\n[4/4] Testing hybrid pipeline...")
try:
    # Test with a known disease
    test_result = pipeline.process(
        predicted_disease="eczema",
        confidence=0.85,
        user_symptoms="itching and redness"
    )
    
    print(f"✓ Pipeline test successful")
    print(f"  Disease: {test_result.disease}")
    print(f"  Confidence: {test_result.confidence}")
    print(f"  Urgency: {test_result.urgency}")
    print(f"  Model: {test_result.model_type}")
    
except Exception as e:
    print(f"❌ Pipeline test failed: {e}")
    sys.exit(1)

print("\n" + "=" * 70)
print("✅ System initialization complete!")
print("=" * 70)
print("\nYou can now run: streamlit run app.py")
print("\nFeatures:")
print("  • Offline image classification (CNN)")
print("  • Semantic search with FAISS")
print("  • Local LLM explanations (if Ollama available)")
print("  • Template-based fallback (always available)")
print("  • Rural-friendly medical guidance")
print("\nNo internet required! 🌐")
print("=" * 70)

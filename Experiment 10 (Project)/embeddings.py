"""
Lightweight Keyword-Based Retrieval (No heavy dependencies)
Works offline with simple semantic matching
"""

import json
import os
from pathlib import Path

# Lightweight mode - no external ML deps needed
LIGHTWEIGHT_MODE = True


class EmbeddingsManager:
    """Lightweight retrieval using keyword matching (no heavy ML libraries)."""
    
    def __init__(self, model_name="lightweight", kb_path="knowledge_base.json"):
        """
        Initialize lightweight retrieval.
        
        Args:
            model_name: Model name (ignored, for compatibility)
            kb_path: Path to knowledge base JSON
        """
        self.kb_path = kb_path
        self.knowledge_base = None
        self._load_knowledge_base()
    
    def _load_knowledge_base(self):
        """Load knowledge base from JSON."""
        try:
            with open(self.kb_path, 'r', encoding='utf-8') as f:
                self.knowledge_base = json.load(f)
            print(f"✓ Loaded knowledge base with {len(self.knowledge_base)} entries (lightweight mode)")
        except Exception as e:
            print(f"Error loading knowledge base: {e}")
            self.knowledge_base = {}
    
    def retrieve(self, query, k=3):
        """
        Retrieve top-k relevant medical entries using keyword matching.
        
        Args:
            query: Query string (disease name + symptoms)
            k: Number of results to retrieve
            
        Returns:
            List of relevant disease entries
        """
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        scored_entries = []
        
        for disease_name, disease_info in self.knowledge_base.items():
            score = 0
            
            # Exact disease name match
            if disease_name.lower() in query_lower:
                score += 20
            
            # Disease name word match
            disease_words = set(disease_name.lower().split('_'))
            disease_overlap = len(query_words & disease_words)
            score += disease_overlap * 5
            
            # Symptom matches
            symptoms = disease_info.get('symptoms', [])
            for symptom in symptoms:
                symptom_words = set(symptom.lower().split())
                symptom_overlap = len(query_words & symptom_words)
                score += symptom_overlap * 3
            
            # Description word matches
            desc_text = disease_info.get('description', '').lower()
            desc_words = set(desc_text.split())
            desc_overlap = len(query_words & desc_words)
            score += desc_overlap * 1
            
            if score > 0:
                scored_entries.append({
                    'disease': disease_name,
                    'info': disease_info,
                    'score': score
                })
        
        # Sort by score and return top-k
        scored_entries.sort(key=lambda x: x['score'], reverse=True)
        return [
            {'disease': e['disease'], 'info': e['info']}
            for e in scored_entries[:k]
        ]
    
    def search_by_disease(self, disease_name):
        """
        Get medical info for a specific disease.
        
        Args:
            disease_name: Name of disease
            
        Returns:
            Disease information dict or None
        """
        # Try exact match
        disease_lower = disease_name.lower().replace(' ', '_')
        if disease_lower in self.knowledge_base:
            return self.knowledge_base[disease_lower]
        
        # Try case-insensitive match
        for key, value in self.knowledge_base.items():
            if key.lower() == disease_lower:
                return value
        
        return None
    
    def get_all_diseases(self):
        """Get list of all diseases."""
        return list(self.knowledge_base.keys())


# Global embeddings manager instance
embeddings_manager = None


def initialize_embeddings(model_name="all-MiniLM-L6-v2", kb_path="knowledge_base.json"):
    """Initialize global embeddings manager."""
    global embeddings_manager
    embeddings_manager = EmbeddingsManager(model_name, kb_path)
    return embeddings_manager


def get_embeddings_manager():
    """Get global embeddings manager instance."""
    global embeddings_manager
    if embeddings_manager is None:
        initialize_embeddings()
    return embeddings_manager


def retrieve_relevant_docs(query, k=3):
    """Retrieve relevant medical documents."""
    manager = get_embeddings_manager()
    return manager.retrieve(query, k)


def get_disease_info(disease_name):
    """Get info for specific disease."""
    manager = get_embeddings_manager()
    return manager.search_by_disease(disease_name)

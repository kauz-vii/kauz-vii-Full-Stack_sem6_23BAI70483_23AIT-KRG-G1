"""
RAG (Retrieval-Augmented Generation) Module for Medical Explanations
Handles retrieval of medical knowledge and provides disease explanations.
"""

import json
import os
from difflib import get_close_matches
from pathlib import Path


class MedicalRAG:
    """Handles retrieval of medical information from knowledge base."""
    
    def __init__(self, knowledge_base_path="knowledge_base.json"):
        """
        Initialize RAG system with knowledge base.
        
        Args:
            knowledge_base_path: Path to the knowledge base JSON file
        """
        self.knowledge_base = self._load_knowledge_base(knowledge_base_path)
        self.similarity_threshold = 0.6
    
    def _load_knowledge_base(self, path):
        """
        Load knowledge base from JSON file.
        """
        try:
            if not os.path.exists(path):
                print(f"Warning: Knowledge base not found at {path}")
                return {}
            
            with open(path, 'r', encoding='utf-8') as f:
                kb = json.load(f)
            print(f"Loaded knowledge base with {len(kb)} entries")
            return kb
        except json.JSONDecodeError as e:
            print(f"Error parsing knowledge base JSON: {e}")
            return {}
        except Exception as e:
            print(f"Error loading knowledge base: {e}")
            return {}
    
    def _normalize_disease_name(self, disease_name):
        """
        Normalize disease name for matching.
        """
        if not disease_name:
            return ""
        return disease_name.lower().replace(" ", "_").strip()
    
    def _fuzzy_match(self, disease_name, max_results=1):
        """
        Use fuzzy matching to find similar disease names.
        """
        normalized_name = self._normalize_disease_name(disease_name)
        
        # Try direct match first
        if normalized_name in self.knowledge_base:
            return [normalized_name]
        
        # Try fuzzy matching
        kb_keys = list(self.knowledge_base.keys())
        matches = get_close_matches(
            normalized_name,
            kb_keys,
            n=max_results,
            cutoff=self.similarity_threshold
        )
        
        return matches
    
    def retrieve(self, disease_name):
        """
        Retrieve medical information for a disease.
        """
        if not disease_name:
            return None
        
        # Try exact match after normalization
        normalized = self._normalize_disease_name(disease_name)
        if normalized in self.knowledge_base:
            return self.knowledge_base[normalized]
        
        # Try fuzzy matching
        matches = self._fuzzy_match(disease_name, max_results=1)
        if matches:
            matched_disease = matches[0]
            return self.knowledge_base[matched_disease]
        
        return None
    
    def format_explanation(self, disease_info, disease_name):
        """
        Format disease information into structured explanation.
        """
        if not disease_info:
            # Fallback data if disease not in knowledge base
            return {
                "disease": disease_name,
                "available": False,
                "description": f"{disease_name.replace('_', ' ').title()} is a condition currently being analyzed by our neural pipeline. Detailed clinical profile is pending.",
                "causes": "Environmental factors, genetic predisposition, or microbial triggers.",
                "symptoms": ["Visible skin changes", "Localized discomfort"],
                "treatment": "Maintain hygiene, avoid irritating the affected area, and use mild cleansers.",
                "medical_treatments": "Consult a healthcare provider for prescription options.",
                "otc_options": "Gentle moisturizers or topical antiseptics may provide relief.",
                "lifestyle_changes": "Keep the area clean and dry. Avoid shared personal items.",
                "recommendations": [
                    "Monitor for changes in size or color",
                    "Avoid scratching or picking",
                    "Keep a log of symptom triggers",
                    "Stay hydrated and maintain skin barrier"
                ],
                "when_to_see_doctor": "If symptoms persist, worsen, or are accompanied by fever."
            }
        
        # Expand Treatment for Parts 5 & 6
        raw_treatment = disease_info.get("treatment", "")
        
        return {
            "disease": disease_name,
            "available": True,
            "description": disease_info.get("description", "No description available"),
            "symptoms": disease_info.get("symptoms", []),
            "causes": disease_info.get("causes", "Unknown"),
            "treatment": raw_treatment,
            "medical_treatments": f"Prescription-strength topical or oral medications as determined by a physician. ({disease_name.replace('_', ' ').title()} specific care)",
            "otc_options": "Over-the-counter creams, antihistamines, or antiseptics depending on severity.",
            "lifestyle_changes": "Proper hygiene, avoiding known triggers, and maintaining a healthy skin barrier.",
            "recommendations": [
                f"Keep the affected area of {disease_name.replace('_', ' ')} clean and dry.",
                "Apply cool compresses to reduce inflammation if applicable.",
                "Wear loose-fitting cotton clothing to avoid irritation.",
                "Maintain a healthy diet and stay hydrated to support skin repair."
            ],
            "when_to_see_doctor": disease_info.get("when_to_see_doctor", "If symptoms persist or worsen")
        }
    
    def get_explanation(self, disease_name):
        """
        Get full medical explanation for a disease.
        """
        disease_info = self.retrieve(disease_name)
        return self.format_explanation(disease_info, disease_name)
    
    def highlight_matching_symptoms(self, user_symptoms, disease_symptoms):
        """
        Find symptoms mentioned by user that match disease symptoms.
        """
        if not user_symptoms or not disease_symptoms:
            return []
        
        user_symptoms_lower = user_symptoms.lower()
        matching = []
        
        for symptom in disease_symptoms:
            if symptom.lower() in user_symptoms_lower:
                matching.append(symptom)
        
        return matching
    
    def get_all_diseases(self):
        """
        Get list of all diseases in knowledge base.
        """
        return list(self.knowledge_base.keys())
    
    def search(self, query):
        """
        Search for diseases matching a query term.
        """
        normalized_query = self._normalize_disease_name(query)
        matches = get_close_matches(
            normalized_query,
            list(self.knowledge_base.keys()),
            n=5,
            cutoff=0.5
        )
        return matches


# Initialize global RAG instance
rag_system = None


def initialize_rag(knowledge_base_path="knowledge_base.json"):
    """
    Initialize the global RAG system.
    """
    global rag_system
    rag_system = MedicalRAG(knowledge_base_path)
    return rag_system


def get_rag_explanation(disease_name):
    """
    Get medical explanation for a disease using RAG system.
    """
    global rag_system
    if rag_system is None:
        initialize_rag()
    
    return rag_system.get_explanation(disease_name)


def highlight_symptoms(user_symptoms, disease_name):
    """
    Get symptoms matching between user input and disease profile.
    """
    global rag_system
    if rag_system is None:
        initialize_rag()
    
    disease_info = rag_system.retrieve(disease_name)
    if not disease_info:
        return []
    
    return rag_system.highlight_matching_symptoms(
        user_symptoms,
        disease_info.get("symptoms", [])
    )

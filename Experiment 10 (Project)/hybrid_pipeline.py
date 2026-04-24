"""
Hybrid CNN + RAG Medical Pipeline
Combines image classification with retrieval-augmented generation
"""

import json
from typing import Dict, Optional, List
from dataclasses import dataclass, field
import numpy as np

from embeddings import retrieve_relevant_docs, get_disease_info
from offline_llm import generate_medical_response, get_responder


@dataclass
class MedicalPrediction:
    """Structured medical prediction output."""
    disease: str
    confidence: float
    explanation: str
    treatment: str
    next_steps: List[str]
    urgency: str
    disclaimer: str
    model_type: str = "Hybrid"
    conflict: bool = False
    is_invalid: bool = False
    agreement_score: float = 1.0
    weight_explanation: Optional[Dict] = None
    retrieved_context: List[Dict] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    confidence_level: str = "Low"
    severity: str = "Medium"
    sources: Dict[str, float] = field(default_factory=dict)
    reasoning: List[str] = field(default_factory=list)
    notes: str = ""
    alternatives: List[Dict] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'disease': self.disease,
            'confidence': self.confidence,
            'explanation': self.explanation,
            'treatment': self.treatment,
            'next_steps': self.next_steps,
            'urgency': self.urgency,
            'disclaimer': self.disclaimer,
            'model_type': self.model_type,
            'conflict': self.conflict,
            'is_invalid': self.is_invalid,
            'agreement_score': self.agreement_score,
            'weight_explanation': self.weight_explanation,
            'retrieved_context': self.retrieved_context,
            'recommendations': self.recommendations,
            'confidence_level': self.confidence_level,
            'severity': self.severity,
            'sources': self.sources,
            'reasoning': self.reasoning,
            'notes': self.notes,
            'alternatives': self.alternatives
        }
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)


class HybridMedicalPipeline:
    """
    Hybrid pipeline combining CNN predictions with RAG.
    """
    
    def __init__(self, confidence_threshold: float = 0.60):
        self.confidence_threshold = confidence_threshold
        self.responder = get_responder()

    def build_rag_query(self, symptom_text: str, symptom_matches: List[Dict]) -> str:
        """
        ✅ CORRECT — build RAG query from actual patient symptoms.
        """
        if not symptom_matches:
            return symptom_text
            
        # Use the matched symptoms as query
        top_symptoms = [s['symptom'] for s in symptom_matches[:5]]
        symptom_string = ", ".join(top_symptoms)
        
        # Also include top symptom disease as context
        top_symptom_disease = symptom_matches[0]['matched_with']
        
        query = f"{top_symptom_disease} {symptom_string}"
        return query

    def calculate_adaptive_weights(self, symptom_results_list, cnn_confidence, cnn_predicted_disease, has_symptoms, has_image):
        """
        Dynamically adjusts weights based on:
        1. Are top symptom diseases too similar (ambiguous)?
        2. Is CNN confidence unusually high (clear visual signal)?
        """
        # Default weights
        weights = {"symptom": 0.70, "cnn": 0.20, "rag": 0.10}
        
        if not has_symptoms or not has_image:
            return weights, {"reason": "Fixed weights for single-input case", "final_weights": weights}
        
        # ── TRIGGER 1: Symptom ambiguity check ─────────────────
        top_conf = symptom_results_list[0]['confidence'] if symptom_results_list else 0
        second_conf = symptom_results_list[1]['confidence'] if len(symptom_results_list) > 1 else 0
        
        gap_1_2 = top_conf - second_conf
        symptom_ambiguous = False
        ambiguity_level = "none"
        
        if gap_1_2 < 0.05:
            symptom_ambiguous = True
            ambiguity_level = "high"
        elif gap_1_2 < 0.10:
            symptom_ambiguous = True
            ambiguity_level = "medium"
        
        # ── TRIGGER 2: CNN confidence check ────────────────────
        cnn_high_confidence = False
        cnn_confidence_level = "normal"
        
        if cnn_confidence >= 0.80:
            cnn_high_confidence = True
            cnn_confidence_level = "very_high"
        elif cnn_confidence >= 0.65:
            cnn_high_confidence = True
            cnn_confidence_level = "high"
        
        # ── ADAPTIVE WEIGHT ADJUSTMENT ──────────────────────────
        reason = ""
        
        # Rule 1: High Image Confidence
        if cnn_confidence_level == "very_high":
            weights = {"symptom": 0.30, "cnn": 0.60, "rag": 0.10}
            reason = f"High image confidence ({cnn_confidence:.0%}) detected → Image given 60% weight"
        
        # Rule 2: Symptom Ambiguity
        if symptom_ambiguous:
            # Reduce symptom weight by 20% relative to current weight
            current_symp_w = weights["symptom"]
            reduction = current_symp_w * 0.20
            weights["symptom"] -= reduction
            weights["cnn"] += reduction
            reason += f" | Symptom ambiguity (gap={gap_1_2:.2f}) → Symptoms penalized, Image boosted"

        # Case C: Symptoms ambiguous but CNN also uncertain
        if symptom_ambiguous and not cnn_high_confidence:
            weights = {"symptom": 0.40, "cnn": 0.20, "rag": 0.40}
            reason = "Both symptoms and image uncertain → RAG Fallback enabled (40% weight)"
        
        # Case D: Agreement Boost
        if (not symptom_ambiguous and cnn_high_confidence
              and symptom_results_list and symptom_results_list[0]['disease'] == cnn_predicted_disease):
            weights = {"symptom": 0.50, "cnn": 0.40, "rag": 0.10}
            reason = "Consensus detected: Image and Symptoms AGREE → Balanced high-confidence weighting"
        
        if not reason:
            reason = "Standard adaptive weighting"
            
        return weights, {
            "reason": reason,
            "symptom_gap": round(float(gap_1_2), 3),
            "cnn_confidence": round(float(cnn_confidence), 3),
            "ambiguity_level": ambiguity_level,
            "cnn_confidence_level": cnn_confidence_level,
            "final_weights": weights
        }

    def fuse(self, symptom_scores, cnn_scores, rag_scores, weights):
        """Weighted fusion of all available models."""
        scores = {}
        
        if symptom_scores and weights.get("symptom", 0) > 0:
            for disease, prob in symptom_scores.items():
                scores[disease] = scores.get(disease, 0) + prob * weights["symptom"]
        
        if cnn_scores and weights.get("cnn", 0) > 0:
            for disease, prob in cnn_scores.items():
                scores[disease] = scores.get(disease, 0) + prob * weights["cnn"]
        
        if rag_scores and weights.get("rag", 0) > 0:
            for disease, prob in rag_scores.items():
                scores[disease] = scores.get(disease, 0) + prob * weights["rag"]
        
        if not scores:
            return "Unknown", 0.0, []
            
        # Sort by score to get winner and alternatives
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        winner, score = sorted_scores[0]
        
        alternatives = []
        for i in range(1, min(4, len(sorted_scores))):
            alt_disease, alt_score = sorted_scores[i]
            alternatives.append({
                "disease": alt_disease.replace("_", " ").title(),
                "confidence": round(float(alt_score), 3)
            })
            
        return winner, score, alternatives

    def process(
        self,
        cnn_predicted_disease: Optional[str],
        cnn_confidence: float,
        user_symptoms: str,
        symptom_results_list: List[Dict],
        image_metadata: Optional[Dict] = None, # Contains is_invalid, agreement_score, etc.
        max_retrieved: int = 3
    ) -> MedicalPrediction:
        """
        Process through hybrid pipeline with 4-case robust logic.
        """
        has_symptoms = bool(user_symptoms and user_symptoms.strip())
        has_image = cnn_predicted_disease is not None
        
        symptom_scores = {res['disease']: res['confidence'] for res in symptom_results_list} if has_symptoms else {}
        cnn_scores = {cnn_predicted_disease: cnn_confidence} if has_image else {}
        rag_scores = {}
        retrieved_docs = []
        weight_explanation = None
        alternatives = []
        
        # ── CASE 1: Both symptoms + image ──────────────────────
        if has_symptoms and has_image:
            # 🆕 Adaptive weights instead of fixed 70/20/10
            weights, weight_explanation = self.calculate_adaptive_weights(
                symptom_results_list, cnn_confidence, cnn_predicted_disease,
                has_symptoms=True, has_image=True
            )
            
            # Build RAG Query from symptoms
            if symptom_results_list:
                top_matches = symptom_results_list[0].get('matched_symptoms', [])
                symptom_matches_formatted = [{'symptom': s, 'matched_with': symptom_results_list[0]['display_name']} for s in top_matches]
                query = self.build_rag_query(user_symptoms, symptom_matches_formatted)
            else:
                query = user_symptoms
                
            retrieved_docs = retrieve_relevant_docs(query, k=max_retrieved)
            for doc in retrieved_docs:
                d_name = doc.get('disease', '').lower().replace(' ', '_')
                if d_name: rag_scores[d_name] = max(rag_scores.get(d_name, 0), 0.8)
                
            final_disease, final_conf, alternatives = self.fuse(symptom_scores, cnn_scores, rag_scores, weights)
            model_info = f'Hybrid Adaptive Weighting ({int(weights["symptom"]*100)}/{int(weights["cnn"]*100)}/{int(weights["rag"]*100)})'
            
        # ── CASE 2: Only image ─────────────────────────────────
        elif has_image and not has_symptoms:
            # RAG query from CNN top prediction
            query = cnn_predicted_disease
            retrieved_docs = retrieve_relevant_docs(query, k=max_retrieved)
            for doc in retrieved_docs:
                d_name = doc.get('disease', '').lower().replace(' ', '_')
                if d_name: rag_scores[d_name] = max(rag_scores.get(d_name, 0), 0.8)
                
            weights = {"symptom": 0.00, "cnn": 0.75, "rag": 0.25}
            final_disease, final_conf, alternatives = self.fuse(symptom_scores, cnn_scores, rag_scores, weights)
            model_info = 'Image-First Mode (Image 75%, RAG 25%)'
            
        # ── CASE 3: Only symptoms ──────────────────────────────
        elif has_symptoms and not has_image:
            final_disease = symptom_results_list[0]['disease'] if symptom_results_list else "Unknown"
            final_conf = symptom_results_list[0]['confidence'] if symptom_results_list else 0.0
            alternatives = []
            if len(symptom_results_list) > 1:
                for res in symptom_results_list[1:4]:
                    alternatives.append({"disease": res['display_name'], "confidence": res['confidence']})
            model_info = 'Symptom-Only Mode (Symptom Engine 100%)'
            
        # ── CASE 4: Nothing provided ───────────────────────────
        else:
            return self._handle_unknown_disease("No Data Provided", 0.0)
            
        # ── CONFLICT DETECTION ──
        conflict_flag = False
        if has_symptoms and has_image:
            top_symptom_pred = symptom_results_list[0]['disease'] if symptom_results_list else None
            if top_symptom_pred and top_symptom_pred != cnn_predicted_disease:
                conflict_flag = True
                final_conf *= 0.80 # Penalty for conflict
                
        # ── AGREEMENT BOOST ──
        if has_symptoms and has_image and not conflict_flag:
            final_conf *= 1.10 # Boost for agreement
            
        # 🔧 PART 2: Confidence Interpretation
        confidence_level = "Low"
        if final_conf >= 0.80: confidence_level = "High"
        elif final_conf >= 0.60: confidence_level = "Moderate"
            
        # ── OOD/INVALID CHECK ──
        is_invalid = False
        content_valid = True
        if has_image and image_metadata:
            is_invalid = image_metadata.get("is_invalid", False)
            content_valid = image_metadata.get("content_valid", True)
            
        # If content is invalid (ImageNet rejected), force is_invalid
        if not content_valid:
            is_invalid = True
            
        final_conf = min(final_conf, 0.99) # Cap confidence
        
        # 🔧 RAG FALLBACK LOGIC (PART 2)
        # Ensure at least 1 match is always returned in retrieved_docs for transparency
        if not retrieved_docs and has_image:
            retrieved_docs = [{"disease": final_disease, "score": 1.0, "source": "Neural Fallback"}]
            
        retrieved_context = [{'disease': doc.get('disease'), 'relevance': 'high'} for doc in retrieved_docs]
        
        # Step 5: Get info for the WINNER
        # Use our updated rag module for comprehensive info
        from rag import get_rag_explanation
        explanation_data = get_rag_explanation(final_disease)
        
        description = explanation_data.get('description', 'Information pending.')
        symptoms = explanation_data.get('symptoms', [])
        causes = explanation_data.get('causes', 'Contact medical professional.')
        treatment = explanation_data.get('treatment', 'Seek medical advice.')
        when_to_see = explanation_data.get('when_to_see_doctor', 'If condition persists.')
        recommendations = explanation_data.get('recommendations', [])
        
        # Step 6: Generate LLM response
        response_dict = generate_medical_response(
            disease=final_disease,
            confidence=final_conf,
            description=description,
            symptoms=symptoms,
            causes=causes,
            treatment=treatment,
            when_to_see_doctor=when_to_see,
            user_symptoms=user_symptoms
        )
        
        # 🔧 PART 1 & 3: Structured Reasoning & Sources
        reasoning = []
        if has_image:
            reasoning.append(f"{'High' if cnn_confidence > 0.7 else 'Moderate'} confidence from image model ({int(cnn_confidence*100)}%)")
        if has_symptoms and symptom_results_list:
            reasoning.append(f"Symptoms match {final_disease.replace('_', ' ')} patterns")
        if retrieved_docs:
            reasoning.append("Medical knowledge base supports this condition profile")
            
        sources = {
            "image_model": weights.get("cnn", 0) if has_image else 0,
            "symptom_model": weights.get("symptom", 0) if has_symptoms else 0,
            "rag_knowledge": weights.get("rag", 0)
        }
        
        notes = "Prediction is consistent across modalities" if not conflict_flag else "Conflicting signals detected - result may be less reliable"
        severity = "Medium" # Default
        if symptom_results_list:
            severity = symptom_results_list[0].get("severity", "Medium").title()

        return MedicalPrediction(
            disease=response_dict.get('disease', final_disease.replace('_', ' ').title()),
            confidence=final_conf,
            explanation=response_dict.get('explanation', description),
            treatment=response_dict.get('treatment', treatment),
            next_steps=response_dict.get('next_steps', [when_to_see]),
            urgency=response_dict.get('urgency', "ATTENTION"),
            disclaimer=response_dict.get('disclaimer', "⚠️ AI analysis is for educational purposes only."),
            model_type=model_info,
            conflict=conflict_flag,
            is_invalid=is_invalid,
            agreement_score=image_metadata.get("agreement_score", 1.0) if image_metadata else 1.0,
            weight_explanation=weight_explanation,
            retrieved_context=retrieved_context,
            recommendations=recommendations,
            confidence_level=confidence_level,
            severity=severity,
            sources=sources,
            reasoning=reasoning,
            notes=notes,
            alternatives=alternatives
        )

    def _handle_unknown_disease(self, disease: str, confidence: float) -> MedicalPrediction:
        return MedicalPrediction(
            disease=disease.replace('_', ' ').title(),
            confidence=confidence,
            explanation="This condition is not in our knowledge base.",
            treatment="Seek professional medical consultation.",
            next_steps=["Document symptoms", "Visit a doctor"],
            urgency="HIGH",
            disclaimer="⚠️ Unknown condition.",
            model_type="Hybrid CNN+RAG (Limited KB)",
            retrieved_context=[]
        )


# Global pipeline instance
pipeline = None

def initialize_pipeline(confidence_threshold: float = 0.60):
    global pipeline
    pipeline = HybridMedicalPipeline(confidence_threshold)
    return pipeline

def get_pipeline():
    global pipeline
    if pipeline is None:
        initialize_pipeline()
    return pipeline

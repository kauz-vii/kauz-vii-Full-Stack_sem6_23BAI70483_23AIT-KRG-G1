"""
Offline LLM Integration with Fallback System
Supports local LLaMA or template-based medical guidance
"""

import json
from typing import Dict, Optional


class TemplateBasedResponder:
    """
    Fallback template-based medical guidance generator.
    Used when LLaMA is not available.
    """
    
    def __init__(self):
        """Initialize template responder."""
        self.confidence_thresholds = {
            'high': 0.75,
            'medium': 0.60,
            'low': 0.60
        }
    
    def generate_response(
        self,
        disease: str,
        confidence: float,
        description: str,
        symptoms: list,
        causes: str,
        treatment: str,
        when_to_see_doctor: str,
        user_symptoms: Optional[str] = None
    ) -> Dict:
        """
        Generate medical response using templates.
        
        Args:
            disease: Disease name
            confidence: Model confidence (0-1)
            description: Disease description
            symptoms: List of symptoms
            causes: Causes of disease
            treatment: Treatment recommendations
            when_to_see_doctor: When to seek professional help
            user_symptoms: User's symptoms (optional)
            
        Returns:
            Structured medical response
        """
        # Determine confidence level
        if confidence >= self.confidence_thresholds['high']:
            confidence_text = "High"
            confidence_note = "This prediction has high confidence."
        elif confidence >= self.confidence_thresholds['medium']:
            confidence_text = "Medium"
            confidence_note = "This prediction has medium confidence. Consider consulting a doctor for confirmation."
        else:
            confidence_text = "Low"
            confidence_note = "This prediction has low confidence. Professional medical consultation is strongly recommended."
        
        # Build explanation
        explanation = f"{description}\n\n"
        
        # Add symptom information
        if symptoms:
            symptom_text = ", ".join(symptoms[:3])
            if len(symptoms) > 3:
                symptom_text += f", and {len(symptoms) - 3} more"
            explanation += f"**Common symptoms:** {symptom_text}\n\n"
        
        # Add causes
        explanation += f"**Causes:** {causes}\n\n"
        
        # Build treatment section
        treatment_info = f"**Treatment & Management:**\n{treatment}\n\n"
        treatment_info += "**Important:** Start with basic care and monitor for improvement."
        
        # Build urgency assessment
        urgency = "MODERATE"
        urgency_text = when_to_see_doctor
        if any(keyword in when_to_see_doctor.lower() for keyword in ['immediately', 'urgent', 'emergency', 'call']):
            urgency = "HIGH"
        elif any(keyword in when_to_see_doctor.lower() for keyword in ['monitor', 'if symptoms', 'doesn\'t improve']):
            urgency = "LOW"
        
        # Build next steps
        next_steps = []
        if urgency == "HIGH":
            next_steps.append(f"🚨 URGENT: {when_to_see_doctor}")
        else:
            next_steps.append(f"⏰ {when_to_see_doctor}")
        
        next_steps.append("📋 Keep track of symptoms for 7 days")
        next_steps.append("💊 Follow the treatment recommendations above")
        next_steps.append("👨‍⚕️ Consult a healthcare provider if symptoms persist or worsen")
        
        response = {
            "disease": disease.replace('_', ' ').title(),
            "confidence": f"{confidence:.1%}",
            "confidence_level": confidence_text,
            "explanation": explanation.strip(),
            "treatment": treatment_info.strip(),
            "urgency": urgency,
            "next_steps": next_steps,
            "disclaimer": "⚠️ This is AI-assisted guidance only, not a professional diagnosis. Always consult a qualified healthcare provider.",
            "model_type": "Template-Based (Offline)",
            "confidence_note": confidence_note
        }
        
        return response


class LlamaResponder:
    """
    Local LLaMA-based medical guidance generator.
    Falls back to template if LLaMA unavailable.
    """
    
    def __init__(self, model_name: str = "mistral", use_ollama: bool = True):
        """
        Initialize LLaMA responder.
        
        Args:
            model_name: LLaMA model name
            use_ollama: Use Ollama for LLaMA
        """
        self.model_name = model_name
        self.use_ollama = use_ollama
        self.client = None
        self.available = False
        self.template_responder = TemplateBasedResponder()
        
        self._initialize_llama()
    
    def _initialize_llama(self):
        """Try to initialize LLaMA connection."""
        if not self.use_ollama:
            return
        
        try:
            # Try to import ollama
            import ollama
            self.client = ollama
            self.available = True
            print("✓ LLaMA (Ollama) initialized")
        except ImportError:
            print("⚠️ Ollama not installed. Will use template-based responses.")
            self.available = False
        except Exception as e:
            print(f"⚠️ LLaMA initialization failed: {e}")
            self.available = False
    
    def generate_response(
        self,
        disease: str,
        confidence: float,
        description: str,
        symptoms: list,
        causes: str,
        treatment: str,
        when_to_see_doctor: str,
        user_symptoms: Optional[str] = None
    ) -> Dict:
        """
        Generate medical response using LLaMA or fallback.
        
        Args:
            disease: Disease name
            confidence: Model confidence (0-1)
            description: Disease description
            symptoms: List of symptoms
            causes: Causes of disease
            treatment: Treatment recommendations
            when_to_see_doctor: When to seek professional help
            user_symptoms: User's symptoms (optional)
            
        Returns:
            Structured medical response
        """
        if not self.available:
            return self.template_responder.generate_response(
                disease, confidence, description, symptoms,
                causes, treatment, when_to_see_doctor, user_symptoms
            )
        
        try:
            return self._query_llama(
                disease, confidence, description, symptoms,
                causes, treatment, when_to_see_doctor, user_symptoms
            )
        except Exception as e:
            print(f"LLaMA query failed: {e}. Falling back to templates.")
            return self.template_responder.generate_response(
                disease, confidence, description, symptoms,
                causes, treatment, when_to_see_doctor, user_symptoms
            )
    
    def _query_llama(
        self,
        disease: str,
        confidence: float,
        description: str,
        symptoms: list,
        causes: str,
        treatment: str,
        when_to_see_doctor: str,
        user_symptoms: Optional[str]
    ) -> Dict:
        """Query LLaMA for medical guidance."""
        
        symptoms_text = ", ".join(symptoms) if symptoms else "Not specified"
        
        prompt = f"""You are a medical assistant for rural healthcare. Provide simple, clear guidance.

Disease: {disease}
Confidence: {confidence:.0%}
Description: {description}
Symptoms: {symptoms_text}
Causes: {causes}
Treatment: {treatment}
When to see doctor: {when_to_see_doctor}

{f'User symptoms: {user_symptoms}' if user_symptoms else ''}

Provide a structured response with:
1. Simple explanation (2-3 sentences)
2. Key symptoms to watch
3. What to do now (simple steps)
4. When to see a doctor
5. 2-3 important warnings

Keep language simple for rural healthcare workers. No medical jargon."""

        try:
            response = self.client.generate(
                model=self.model_name,
                prompt=prompt,
                stream=False,
                system="You are a helpful medical assistant for rural areas. Be clear, simple, and practical."
            )
            
            llama_output = response.get('response', '')
            
            return {
                "disease": disease.replace('_', ' ').title(),
                "confidence": f"{confidence:.1%}",
                "explanation": llama_output.strip(),
                "treatment": treatment,
                "next_steps": self._extract_steps(llama_output),
                "disclaimer": "⚠️ This is AI-assisted guidance only, not a professional diagnosis. Always consult a qualified healthcare provider.",
                "model_type": "LLaMA (Offline)",
                "urgency": self._assess_urgency(when_to_see_doctor)
            }
        
        except Exception as e:
            print(f"Error in LLaMA query: {e}")
            raise
    
    def _extract_steps(self, text: str) -> list:
        """Extract actionable steps from LLaMA response."""
        steps = []
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if line and any(line.startswith(c) for c in ['•', '-', '*', '1', '2', '3']):
                # Remove bullet points/numbers
                clean_line = line.lstrip('•-*0123456789. ')
                if clean_line:
                    steps.append(clean_line)
        return steps[:5]  # Top 5 steps
    
    def _assess_urgency(self, when_to_see: str) -> str:
        """Assess urgency from 'when to see doctor' text."""
        urgency_keywords = {
            'HIGH': ['immediately', 'emergency', 'urgent', 'call ambulance', 'severe'],
            'MODERATE': ['soon', 'today', 'within', 'today'],
            'LOW': ['monitor', 'if symptoms', 'doesn\'t improve', 'persists']
        }
        
        text_lower = when_to_see.lower()
        for urgency, keywords in urgency_keywords.items():
            if any(kw in text_lower for kw in keywords):
                return urgency
        
        return "MODERATE"


# Global responder instance
responder = None


def initialize_responder(use_llama: bool = True):
    """Initialize global responder."""
    global responder
    if use_llama:
        responder = LlamaResponder()
    else:
        responder = LlamaResponder()
        responder.available = False
    return responder


def get_responder():
    """Get global responder instance."""
    global responder
    if responder is None:
        initialize_responder()
    return responder


def generate_medical_response(
    disease: str,
    confidence: float,
    description: str,
    symptoms: list,
    causes: str,
    treatment: str,
    when_to_see_doctor: str,
    user_symptoms: Optional[str] = None
) -> Dict:
    """Generate complete medical response."""
    gen = get_responder()
    return gen.generate_response(
        disease, confidence, description, symptoms,
        causes, treatment, when_to_see_doctor, user_symptoms
    )

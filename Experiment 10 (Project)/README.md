# AI Health Assistant: Hybrid CNN+RAG Medical Diagnosis System

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture & System Design](#architecture--system-design)
3. [Technology Stack](#technology-stack)
4. [Features](#features)
5. [Installation & Setup](#installation--setup)
6. [Project Structure](#project-structure)
7. [Module Documentation](#module-documentation)
8. [How the Hybrid Pipeline Works](#how-the-hybrid-pipeline-works)
9. [Disease Knowledge Base](#disease-knowledge-base)
10. [Running the Application](#running-the-application)
11. [Usage Guide](#usage-guide)
12. [Known Issues & Solutions](#known-issues--solutions)
13. [Design Decisions](#design-decisions)
14. [Future Enhancements](#future-enhancements)

---

## Project Overview

The **AI Health Assistant** is a multimodal, offline-capable medical diagnosis system that combines state-of-the-art computer vision with structured symptom analysis and knowledge-based retrieval. It is designed to handle diverse input scenarios—from image-only consultations to complex multimodal sessions.

### Purpose
Provide rural and offline-capable medical guidance by analyzing skin disease images and symptoms, offering evidence-based recommendations while emphasizing the importance of professional medical consultation.

### Key Capabilities
✅ **Gated Hybrid Pipeline**: Intelligent 4-case logic that scales based on input availability (Images vs. Symptoms).  
✅ **Adaptive Weighting**: Dynamically adjusts model influence based on symptom ambiguity and visual confidence.  
✅ **Voice Command Integration**: Multilingual voice input with real-time transcription and auto-translation.  
✅ **AI Decision Transparency**: Expert-level reports explaining the "Why" behind every diagnosis using Grad-CAM and Trace logic.  
✅ **Multi-image batch analysis** with consensus aggregation.  
✅ **Extensive Medical Knowledge Base**: Comprehensive multi-lingual symptom dataset covering 37+ viral, dermatological, and systemic conditions with clinical keyword matching.
✅ **Completely offline operation** for rural and low-bandwidth deployment.  

---

## Architecture & System Design

### Gated Hybrid Architecture (4-Case Logic)

The system employs a gated architecture that automatically reconfigures the diagnostic engine based on the data provided:

1. **Case 1: Symptoms + Image (Full Hybrid)**
   - **Weights**: Symptoms (70%), Image (20%), RAG (10%) — *Adjusted by Adaptive Logic*.
   - **Logic**: Full multimodal fusion with contextual RAG retrieval.
2. **Case 2: Only Image (Visual-First)**
   - **Weights**: Image (75%), RAG Knowledge (25%).
   - **Logic**: Uses top image prediction to query the medical knowledge base for verification.
3. **Case 3: Only Symptoms (Logic-First)**
   - **Weights**: Symptom Engine (100%).
   - **Logic**: Pure rule-based and fuzzy matching; gates out CNN/RAG noise for 0% interference.
4. **Case 4: Empty Input**
   - **Logic**: Graceful error handling and prompt for data.

### System Data Flow

```mermaid
graph TD
    A[User Input] --> B{Input Type?}
    B -->|Voice| C[Speech Recognition]
    C --> D[Auto-Translation]
    D --> E[Symptom Text]
    B -->|Text| E
    B -->|Image| F[EfficientNet-B0 CNN]
    
    E --> G{Diagnostic Mode}
    F --> G
    
    G -->|Both| H[Adaptive Weighting Engine]
    G -->|Image Only| I[Image-First Logic]
    G -->|Symptoms Only| J[Pure Symptom Engine]
    
    H --> K[Consensus Fusion]
    I --> K
    J --> K
    
    K --> L[AI Decision Trace]
    L --> M[Grad-CAM Visualization]
    M --> N[Transparency Report]
    N --> O[User UI]
```

---

## Technology Stack

### Machine Learning & Vision
- **PyTorch / TorchVision**: Powers the EfficientNet-B0 backbone for disease classification.
- **OpenCV**: Handles Grad-CAM heatmap generation and image preprocessing.
- **EfficientNet-B0**: High-efficiency CNN optimized for CPU-based inference.

### Natural Language & Knowledge
- **Sentence-Transformers**: Provides semantic understanding for medical documentation.
- **ChromaDB / JSON KB**: Indexed medical knowledge base containing 500+ disease mappings.
- **Deep-Translator**: Real-time translation for Hindi, Punjabi, and other regional languages.

### Voice & Accessibility
- **SpeechRecognition**: High-fidelity transcription of regional languages.
- **PyAudio**: Low-latency voice capture for real-time symptom reporting.

### UI & UX
- **Streamlit**: Powers the interactive dashboard with dynamic tab rendering.
- **Pandas/Numpy**: handles probability aggregation and ensemble voting.

### Backend & Persistence
- **Supabase (PostgreSQL)**: Secure cloud database for user profiles, medical reports, and global analytics.
- **Supabase Auth**: JWT-based authentication for patients and healthcare providers.
- **Row Level Security (RLS)**: Ensures data privacy and doctor-patient confidentiality.
- **Database Triggers**: Automated real-time analytics aggregation.

---

## Features

### 1. **Adaptive AI Confidence Weighting**
Unlike static models, this system evaluates the "quality" of its inputs:
- **Symptom Ambiguity**: If the top two symptom matches are too close (gap < 10%), the system reduces symptom weight and shifts priority to the image.
- **Visual Signal Strength**: If the CNN is >80% confident, it gains priority.
- **Consensus Boost**: If both sources agree with high confidence, the system generates a "Strong Prediction" badge.

### 2. **Voice-to-Diagnosis Pipeline**
- Supports direct voice input for symptoms.
- Detects regional dialects and translates them into clinical English for processing.
- Populates the analysis field automatically, enabling hands-free operation for practitioners.

### 3. **Expert Transparency Reports**
- **Decision Trace**: Explains the exact math behind the fusion score.
- **RAG Insights**: Shows the specific medical documents retrieved from the knowledge base.
- **Grad-CAM**: Visually highlights the "Area of Concern" in uploaded images.

### 4. **Medical Safety Frameworks**
- **Urgency Detection**: Identifies high-risk conditions (e.g., Melanoma) as `🔴 URGENT`.
- **Inconclusive Fallback**: If confidence is below 20%, the system advises: *"Insufficient data for a clear diagnosis; consult a specialist."*

### 5. **Patient Data & Medical History**
- **Cloud Persistence**: Reports are automatically saved to Supabase for long-term tracking.
- **Recurrence Tracking**: The system detects if a patient has reported the same condition multiple times.
- **Contextual Recall**: Past history is fed back into the AI to provide personalized recommendations.

### 6. **Doctor-Patient Ecosystem**
- **Secure Access Control**: Patients can grant specific doctors temporary or permanent access to their medical records.
- **Healthcare Portal**: Dedicated view for doctors to monitor patient history and response trends.

### 7. **Global Health Analytics**
- **Real-time Heatmaps**: Aggregated data on disease prevalence across different locations.
- **Trend Analysis**: Tracks the spread of viral conditions (like Monkeypox) based on anonymous diagnostic data.

---

## Installation & Setup

### System Requirements
- **OS**: Windows, macOS, or Linux
- **Python**: 3.10+ (tested with 3.14 venv)
- **RAM**: 8GB minimum, 16GB recommended
- **Disk Space**: 2GB for models + dependencies
- **GPU**: Not required (CPU-only recommended for stability)

### Step 1: Setup Environment
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Configure Environment
Create a `.env` file in the root directory and add your Supabase credentials:
```env
SUPABASE_URL=your_project_url
SUPABASE_ANON_KEY=your_public_anon_key
SUPABASE_SERVICE_KEY=your_private_service_role_key
```

### Step 3: Initialize Database
If setting up a new Supabase project, execute the SQL found in `supabase_schema.sql` within the Supabase SQL Editor.

### Step 4: Verify Model Files
Ensure `model_weights.pth`, `classes.txt`, and `knowledge_base.json` are in the root directory.

### Step 5: Create a Test User (Optional)
If you encounter email rate limits or authentication issues during setup, use the administrative script to create a verified test account:
```bash
python scratch/create_test_user.py
```
*Note: This requires a valid `SUPABASE_SERVICE_KEY` in your `.env` file.*

### Step 6: Run Application
```bash
streamlit run app.py
```

---

## Project Structure

```
e:\0000001\new4 - check\
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── model_weights.pth            # Trained CNN weights (17 classes)
├── classes.txt                  # Disease class names
├── knowledge_base.json          # Medical knowledge base
├── symptom_dataset_large.json   # Primary disease symptoms (37+ conditions)
├── symptom_dataset.json         # Secondary/Legacy symptom dataset
│
├── app.py                       # Streamlit UI & Orchestrator
├── hybrid_pipeline.py           # Gated 4-case logic & adaptive weighting
├── explainability.py            # Decision trace & transparency reporting
├── predict.py                   # EfficientNet-B0 inference & Grad-CAM
├── symptoms.py                  # Symptom matching & clinical parsing
├── voice_input.py               # Speech capture & regional transcription
├── voice_ui.py                  # Real-time voice UI integration
├── translate.py                 # Regional language auto-translation
├── rag.py                       # Knowledge retrieval & explanation logic
├── embeddings.py                # Semantic indexing & similarity search
├── offline_llm.py               # Local medical response generation
│
├── supabase_config.py           # Supabase client initialization
├── db_operations.py             # Auth, Reporting, & Analytics CRUD
├── supabase_schema.sql          # PostgreSQL table schemas & RLS policies
├── .env                         # Environment variables (Private)
│
├── dataset/                     # Training & Validation data (Original)
├── disease_samples/             # 1-2 Sample images per disease for testing
└── scratch/                     # Administrative & Debugging scripts
    ├── create_test_user.py      # Programmatic user & profile creation
    └── copy_samples.py          # Utility to populate disease_samples folder
```
```

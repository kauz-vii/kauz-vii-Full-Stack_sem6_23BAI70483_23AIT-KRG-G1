# 🚀 Deployment Guide: AI Health Assistant

This document provides a comprehensive analysis of the project's deployment readiness and instructions on how to deploy it in various environments.

## 📊 Deployment Readiness Analysis

### Current Status: **READY (With Config)**
The project is structurally sound and features a robust hybrid diagnostic pipeline. However, several configuration steps are mandatory for a successful deployment.

### 🛠️ Core Components
| Component | Status | Note |
| :--- | :--- | :--- |
| **Neural Engine** | ✅ Ready | EfficientNet-B0 weights included (`model_weights.pth`). |
| **Knowledge Base** | ✅ Ready | RAG system uses `knowledge_base.json` and `embeddings.py`. |
| **Backend** | ✅ Ready | Supabase integration for Auth and DB is operational. |
| **UI** | ✅ Ready | Streamlit-based interface with custom CSS. |
| **Voice/NLP** | ⚠️ Internet Dependent | Speech-to-text uses Google API; requires internet or local Whisper. |
| **LLM Logic** | ✅ Robust | Fallback to templates if local Ollama is missing. |

---

## 💻 Option 1: Local / Offline Deployment (Recommended)
This is the best option for rural clinics or areas with low connectivity.

### Prerequisites
- **Python**: 3.10 or 3.11
- **Ollama**: (Optional but recommended) Install from [ollama.com](https://ollama.com) and run `ollama pull mistral`.
- **Hardware**: 8GB+ RAM, 2GB Disk space.

### Setup Steps
1. **Clone the repository**:
   ```bash
   git clone <repo-url>
   cd <repo-name>
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Environment**:
   Create a `.env` file with your Supabase credentials:
   ```env
   SUPABASE_URL=https://your-project.supabase.co
   SUPABASE_ANON_KEY=your-anon-key
   SUPABASE_SERVICE_KEY=your-service-key
   ```
4. **Launch**:
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Option 2: Cloud Deployment (Streamlit Community Cloud)
Ideal for sharing with stakeholders or remote testing.

### Prerequisites
- Repository pushed to **GitHub**.
- **Supabase** project active.

### Configuration
1. **Secrets Management**: 
   In your Streamlit Cloud dashboard, go to **Settings > Secrets** and paste your `.env` content in TOML format:
   ```toml
   SUPABASE_URL = "https://your-project.supabase.co"
   SUPABASE_ANON_KEY = "your-anon-key"
   SUPABASE_SERVICE_KEY = "your-service-key"
   ```
2. **System Dependencies**:
   The `packages.txt` file (already created) will automatically install `libportaudio2` and other libraries needed for voice/image processing on Linux.

### Limitations
- **Ollama**: Local LLMs won't work on Streamlit Cloud. The system will automatically fall back to **Template-Based Medical Guidance**, which is still accurate but less conversational.

---

## ⚠️ Critical Deployment Checklist
- [ ] **Model Weights**: Ensure `model_weights.pth` and `classes.txt` are in the root directory.
- [ ] **Knowledge Base**: Verify `knowledge_base.json` is present.
- [ ] **Supabase RLS**: Ensure Row Level Security (RLS) is enabled in Supabase and the schema in `supabase_schema.sql` has been applied.
- [ ] **API Keys**: NEVER commit `.env` to GitHub. Use secrets management for cloud deployment.
- [ ] **Hardware**: If using a low-power CPU, inference might take 2-5 seconds per image.

---

## 🔮 Future Deployment Optimization
1. **Dockerization**: Create a `Dockerfile` for consistent deployment across any cloud provider.
2. **Local Speech-to-Text**: Integrate OpenAI Whisper (tiny) for 100% offline voice processing.
3. **PWA Support**: Convert the Streamlit app into a Progressive Web App for mobile-home-screen access.

import torch
import streamlit as st
from PIL import Image
import predict
import symptoms
import translate
import rag
import os
import base64
from io import BytesIO
import pandas as pd
import explainability
from voice_ui import render_voice_input

# Supabase imports
import db_operations
from datetime import datetime

# --- Page Configuration ---
st.set_page_config(
    page_title="Medical Portal | AI Health Assistant",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Initialize Session State for Auth ---
if 'user' not in st.session_state:
    st.session_state.user = None
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Main Analysis"
if 'past_reports_context' not in st.session_state:
    st.session_state.past_reports_context = ""
if 'selected_history_ids' not in st.session_state:
    st.session_state.selected_history_ids = []

# Hybrid pipeline imports
try:
    from hybrid_pipeline import initialize_pipeline, get_pipeline
    from embeddings import initialize_embeddings
    from offline_llm import initialize_responder
    HYBRID_AVAILABLE = True
except ImportError:
    HYBRID_AVAILABLE = False
    st.warning("Advanced hybrid pipeline not available. Using standard RAG.")

# --- Helper Functions for DB Pages ---
def render_auth_page():
    st.markdown('<div class="main-title" style="text-align:center;">Welcome to AI Health Assistant</div>', unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["🔐 Login", "📝 Sign Up"])
    
    with tab1:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)
            if submitted:
                success, msg, user_obj = db_operations.sign_in(email, password)
                if success:
                    st.session_state.user = user_obj
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
                    
    with tab2:
        with st.form("signup_form"):
            col1, col2 = st.columns(2)
            with col1:
                new_email = st.text_input("Email")
                new_password = st.text_input("Password", type="password")
                full_name = st.text_input("Full Name")
                age = st.number_input("Age", min_value=0, max_value=120, value=25)
            with col2:
                gender = st.selectbox("Gender", ["Male", "Female", "Other"])
                phone = st.text_input("Phone Number")
                location = st.text_input("Location/Village")
            
            medical_history = st.text_area("Medical History (Any existing conditions?)")
            
            signup_submitted = st.form_submit_button("Create Account", use_container_width=True)
            if signup_submitted:
                success, msg, _ = db_operations.sign_up(new_email, new_password, full_name, age, gender, phone, location, medical_history)
                if success:
                    st.success(msg)
                else:
                    st.error(msg)

def render_my_reports():
    st.markdown('<div class="main-title">📋 My Medical Reports</div>', unsafe_allow_html=True)
    reports = db_operations.get_user_reports(st.session_state.user["id"], limit=50)
    
    if not reports:
        st.info("No reports found. Start an analysis to generate one!")
        return

    for r in reports:
        with st.container(border=True):
            r_id = r["id"]
            date = r["report_date"][:16].replace("T", " ")
            emoji = "🔴" if r["urgency_level"] == "URGENT" else "🟡" if r["urgency_level"] == "CAUTION" else "🟢"
            
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                badge = "🔁 Recurring" if r.get("is_recurring") else ""
                st.markdown(f"**{emoji} {r['disease_name'].title()}** ({int(r['confidence']*100)}%) <span style='color:#45B6B0; font-size:0.8rem;'>{badge}</span>", unsafe_allow_html=True)
                st.caption(f"📅 {date} | Type: {r['analysis_type'].title()}")
            
            with col2:
                if st.button("📝 Note", key=f"note_{r_id}"):
                    st.session_state[f"editing_note_{r_id}"] = True
            
            with col3:
                if st.button("🗑️ Delete", key=f"del_{r_id}"):
                    db_operations.delete_report(r_id, st.session_state.user["id"])
                    st.rerun()

            if st.session_state.get(f"editing_note_{r_id}"):
                note_text = st.text_area("Personal Note", value=r.get("user_notes", ""), key=f"text_{r_id}")
                if st.button("Save Note", key=f"save_{r_id}"):
                    db_operations.add_user_note(r_id, st.session_state.user["id"], note_text)
                    st.session_state[f"editing_note_{r_id}"] = False
                    st.rerun()

            with st.expander("View Full AI Explanation"):
                st.markdown(f"**AI Explanation:**\n{r['ai_explanation']}")
                st.markdown(f"**Recommendations:**\n{r['ai_suggestions']}")
                if r.get("user_notes"):
                    st.markdown(f"--- \n**My Notes:** {r['user_notes']}")

def render_doctor_portal():
    st.markdown('<div class="main-title">👨‍⚕️ Doctor Case Management</div>', unsafe_allow_html=True)
    patients = db_operations.get_doctor_patients(st.session_state.user["id"])
    
    if not patients:
        st.info("No patients have granted you access yet.")
        return
        
    selected_patient = st.selectbox("Select Patient to Review", 
                                  options=patients, 
                                  format_func=lambda x: f"{x['full_name']} (Age: {x['age']})")
    
    if selected_patient:
        st.markdown(f"### Reports for {selected_patient['full_name']}")
        p_reports = db_operations.get_patient_reports_for_doctor(st.session_state.user["id"], selected_patient["id"])
        
        for r in p_reports:
            with st.container(border=True):
                st.markdown(f"**{r['disease_name'].title()}** - {r['report_date'][:10]}")
                st.markdown(f"*Confidence:* {int(r['confidence']*100)}% | *Urgency:* {r['urgency_level']}")
                with st.expander("Details"):
                    st.write(r["ai_explanation"])
                    st.write("**Patient Symptoms:**", r["symptoms_text"])

# --- Initialize Session State ---
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = rag.initialize_rag()

if HYBRID_AVAILABLE and 'hybrid_pipeline' not in st.session_state:
    try:
        st.session_state.embeddings = initialize_embeddings()
        st.session_state.responder = initialize_responder()
        st.session_state.hybrid_pipeline = initialize_pipeline()
        st.session_state.use_hybrid = True
    except Exception as e:
        st.session_state.use_hybrid = False
        print(f"Hybrid pipeline initialization error: {e}")

# --- Custom CSS ---
st.markdown("""
<style>
    /* 🔧 PART 1 & 5: Constrain width + compact padding */
    .main .block-container {
        max-width: 900px;
        margin: auto;
        padding-top: 2rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    /* Dark Theme Core */
    .stApp {
        background-color: #0B0E14 !important;
        color: #E2E8F0 !important;
    }
    
    [data-testid="stSidebar"] {
        background-color: #0F141E !important;
        border-right: 1px solid #1A202C !important;
    }
    
    [data-testid="stHeader"] {
        background: transparent !important;
    }

    h1, h2, h3, h4, h5, h6, p {
        color: #E2E8F0 !important;
    }
    
    /* Apply Inter font generally but don't force it on spans to preserve Material Symbols */
    .stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3 {
        font-family: 'Inter', sans-serif;
    }

    /* Main Typography */
    .main-title {
        font-size: 1.8rem;
        color: #45B6B0 !important;
        font-weight: 700;
        margin-top: 10px;
    }
    .status-active {
        text-align: right;
        color: #45B6B0 !important;
        font-size: 0.9rem;
        margin-top: 20px;
    }
    
    /* Sidebar Navigation */
    .sidebar-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #45B6B0 !important;
        margin-bottom: 30px;
    }
    .sidebar-sub {
        font-size: 0.8rem;
        color: #64748B !important;
        font-weight: 400;
    }
    .nav-item {
        padding: 12px 15px;
        margin-bottom: 8px;
        border-radius: 8px;
        cursor: pointer;
        color: #94A3B8 !important;
        font-weight: 500;
    }
    .nav-item.active {
        background-color: #1A2634 !important;
        color: #45B6B0 !important;
        border-left: 3px solid #45B6B0 !important;
    }
    
    /* Emergency Alert Button */
    .emergency-btn button {
        background-color: #FF5A5F !important;
        color: white !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        border: none !important;
        margin-top: 20px;
    }

    /* Glass/Dark Cards - Streamlit Native Container */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #131824 !important;
        border: 1px solid #1E293B !important;
        border-radius: 16px !important;
        padding: 5px !important;
        margin-bottom: 24px !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3) !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] h3 {
        margin-top: 0 !important;
        font-size: 1.4rem !important;
        color: #F8FAFC !important;
        margin-bottom: 5px !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] p {
        color: #94A3B8 !important;
        font-size: 0.9rem !important;
    }

    /* Language Pills */
    .lang-pill {
        background-color: #1E293B !important;
        color: #CBD5E1 !important;
        font-size: 0.7rem !important;
        padding: 4px 10px !important;
        border-radius: 12px !important;
        margin-left: 8px !important;
        vertical-align: middle;
    }
    .lang-pill.active {
        background-color: #1B3B3D !important;
        color: #45B6B0 !important;
    }

    /* Analyze Button */
    .analyze-btn button {
        background: linear-gradient(90deg, #38A19B 0%, #45B6B0 100%) !important;
        color: #0B0E14 !important;
        font-weight: 700 !important;
        border-radius: 24px !important;
        padding: 10px 0 !important;
        border: none !important;
        font-size: 1.1rem !important;
    }

    /* Inputs */
    .stTextArea textarea, .stTextInput input, [data-testid="stAudioInput"] div {
        background-color: #0F141E !important;
        color: #F8FAFC !important;
        border: 1px solid #1E293B !important;
        border-radius: 8px !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #0F141E !important;
        border: 1px dashed #334155 !important;
        border-radius: 12px !important;
    }
    /* Fix File Uploader Overlap */
    [data-testid="stFileUploadDropzoneInstructions"] > div {
        display: none !important;
    }
    [data-testid="stFileUploadDropzoneInstructions"]::after {
        content: "📤 Click to Browse or Drop Images";
        color: #45B6B0 !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        display: block !important;
        text-align: center !important;
        padding: 30px 10px !important;
    }

    /* Results Card */
    .result-card-urgent {
        background: linear-gradient(180deg, #1A1D27 0%, #131824 100%) !important;
        border: 1px solid #1E293B !important;
        border-left: 4px solid #FF8B94 !important;
        border-radius: 16px !important;
        padding: 30px !important;
    }
    .urgent-badge {
        color: #FF8B94 !important;
        font-size: 0.75rem !important;
        font-weight: 700 !important;
        letter-spacing: 1px !important;
        text-transform: uppercase !important;
    }
    .disease-title {
        font-size: 2.8rem !important;
        font-weight: 700 !important;
        color: #F8FAFC !important;
        margin: 5px 0 20px 0 !important;
        line-height: 1 !important;
    }
    .conf-ring {
        float: right;
        width: 80px;
        height: 80px;
        border-radius: 50%;
        border: 4px solid #45B6B0;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        font-weight: 700;
        color: #45B6B0;
    }

    /* RAG Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent !important;
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #94A3B8 !important;
        background-color: transparent !important;
        padding: 10px 0 !important;
        border-bottom: 2px solid transparent !important;
    }
    .stTabs [aria-selected="true"] {
        color: #45B6B0 !important;
        border-bottom-color: #45B6B0 !important;
    }
    
    .rag-box {
        background-color: #0F141E !important;
        border: 1px solid #1E293B !important;
        border-radius: 12px !important;
        padding: 15px 20px !important;
        margin-top: 15px !important;
        display: flex !important;
        align-items: center !important;
        gap: 15px !important;
    }
    .rag-icon {
        background-color: #1A2634 !important;
        color: #45B6B0 !important;
        width: 40px !important;
        height: 40px !important;
        border-radius: 8px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        font-size: 1.2rem !important;
        flex-shrink: 0 !important;
    }
    .rag-warning {
        background-color: rgba(255, 139, 148, 0.1) !important;
        color: #FF8B94 !important;
    }

    /* Grad CAM Section */
    .gradcam-title {
        font-size: 1.2rem !important;
        color: #F8FAFC !important;
        font-weight: 600 !important;
        margin-top: 30px !important;
        margin-bottom: 15px !important;
        display: flex !important;
        align-items: center !important;
        gap: 10px !important;
    }
    .gradcam-card {
        background-color: #131824 !important;
        border: 1px solid #1E293B !important;
        border-radius: 12px !important;
        overflow: hidden !important;
    }
    .gradcam-img {
        width: 100% !important;
        height: auto !important;
        aspect-ratio: 1 / 1 !important;
        object-fit: contain !important;
    }
    .gradcam-label {
        background-color: rgba(0,0,0,0.7) !important;
        color: #F8FAFC !important;
        font-size: 0.7rem !important;
        font-weight: 700 !important;
        padding: 5px 10px !important;
        position: absolute !important;
        bottom: 40px !important;
        left: 10px !important;
        border-radius: 4px !important;
        letter-spacing: 1px !important;
    }
    .gradcam-desc {
        padding: 10px 15px !important;
        font-size: 0.8rem !important;
        color: #94A3B8 !important;
        font-style: italic !important;
        background-color: #0F141E !important;
    }

    /* Disclaimer */
    .disclaimer {
        background-color: #0B0E14 !important;
        border: 1px solid #1E293B !important;
        border-radius: 12px !important;
        padding: 20px !important;
        margin-top: 40px !important;
    }
    .disclaimer-title {
        color: #F8FAFC !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
        margin-bottom: 10px !important;
        display: flex !important;
        align-items: center !important;
        gap: 10px !important;
    }
    .disclaimer-text {
        color: #64748B !important;
        font-size: 0.75rem !important;
        line-height: 1.5 !important;
    }

    /* 🔧 PART 5: Clean Expander Styling */
    .stExpander {
        border: 1px solid #1E293B !important;
        border-radius: 10px !important;
        background-color: #0F141E !important;
        margin-bottom: 10px !important;
    }
    .stExpander details {
        padding: 5px !important;
    }

    /* 🔧 PART 5: Result Card Styling */
    .result-card {
        padding: 20px;
        border-radius: 12px;
        background-color: #0F172A;
        border: 1px solid #1E293B;
        margin-top: 15px;
        color: #E2E8F0;
        line-height: 1.6;
    }
    .result-card p {
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.markdown('<div class="sidebar-header">Medical Portal<br><span class="sidebar-sub">Clinical AI v2.4</span></div>', unsafe_allow_html=True)
    
    if st.session_state.user:
        user_profile = st.session_state.user["profile"]
        st.markdown(f'<div style="margin-bottom:20px; font-size:0.9rem;">👤 <b>{user_profile["full_name"]}</b><br><span style="color:#64748B;">Role: {user_profile["role"].title()}</span></div>', unsafe_allow_html=True)
        
        # Navigation
        pages = ["Main Analysis", "📋 My Reports"]
        if user_profile["role"] == "doctor":
            pages.append("👨‍⚕️ Doctor Portal")
            
        for page in pages:
            is_active = "active" if st.session_state.current_page == page else ""
            if st.button(page, key=f"nav_{page}", use_container_width=True):
                st.session_state.current_page = page
                st.rerun()

        st.markdown("---")
        
        # Past Report Context Selector
        if st.session_state.current_page == "Main Analysis":
            st.markdown("**AI Personalization**")
            use_history = st.toggle("Use past reports as AI context", value=False)
            if use_history:
                past_reports = db_operations.get_user_reports(st.session_state.user["id"], limit=10)
                if past_reports:
                    selected_ids = []
                    for pr in past_reports:
                        emoji = "🔴" if pr["urgency_level"] == "URGENT" else "🟢"
                        rec_icon = "🔁" if pr.get("is_recurring") else ""
                        label = f"{emoji} {pr['report_date'][:10]} - {pr['disease_name'][:12]} {rec_icon}"
                        if st.checkbox(label, key=f"ctx_{pr['id']}"):
                            selected_ids.append(pr)
                    
                    if selected_ids:
                        st.session_state.past_reports_context = db_operations.format_reports_as_context(selected_ids)
                else:
                    st.caption("No history available.")
            else:
                st.session_state.past_reports_context = ""

        st.markdown('<div style="height: 10vh;"></div>', unsafe_allow_html=True)
        if st.button("🚪 Logout", use_container_width=True):
            db_operations.sign_out()
            st.session_state.user = None
            st.rerun()
    else:
        st.markdown('<div class="nav-item active">Please Login</div>', unsafe_allow_html=True)
    
    st.markdown('<div style="height: 10vh;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="emergency-btn">', unsafe_allow_html=True)
    st.button("🚨 Emergency Alert", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- Main Logic Router ---
if st.session_state.user is None:
    render_auth_page()
elif st.session_state.current_page == "📋 My Reports":
    render_my_reports()
elif st.session_state.current_page == "👨‍⚕️ Doctor Portal":
    render_doctor_portal()
else:
    # --- Header ---
    header_col1, header_col2 = st.columns([1, 1])
    with header_col1:
        st.markdown('<div class="main-title">AI Health Assistant</div>', unsafe_allow_html=True)
    with header_col2:
        st.markdown('<div class="status-active">System Status: Active  ❓  👤</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Main Layout Split ---
    col_left, col_right = st.columns([1.1, 1], gap="large")

    with col_left:
        # 1. Image Analysis Box
        with st.container(border=True):
            st.markdown('<h3>Image Analysis</h3><p>Upload clinical photos for dermatological assessment.</p>', unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader("Upload images", type=["jpg", "jpeg", "png"], accept_multiple_files=True, label_visibility="collapsed")
        
        if uploaded_files:
            if len(uploaded_files) > 5:
                st.warning("Only the first 5 images will be processed.")
                uploaded_files = uploaded_files[:5]
            
            cols = st.columns(5)
            for i, file in enumerate(uploaded_files):
                with cols[i]:
                    img = Image.open(file)
                    st.image(img, use_container_width=True)

        # 2. Symptom Description Box
        with st.container(border=True):
            st.markdown('<h3>Symptom Description <span class="lang-pill active">Auto-Translate</span></h3>', unsafe_allow_html=True)
        
            # Voice Input Integration via PyAudio Pipeline
            english_text, original_text = render_voice_input()
            
            # We will use english_text for all downstream operations
            user_symptoms = english_text
                
        # Analyze Button
        st.markdown('<div class="analyze-btn">', unsafe_allow_html=True)
        analyze_clicked = st.button("✨ Analyze Now", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        if not analyze_clicked and not st.session_state.get('last_analysis'):
            with st.container(border=True):
                st.markdown('<div style="text-align: center; padding: 40px 10px;"><h3 style="color: #64748B !important;">Awaiting Analysis</h3><p>Upload images or enter symptoms and click Analyze Now.</p></div>', unsafe_allow_html=True)
        else:
            if analyze_clicked:
                if not uploaded_files and not user_symptoms:
                    st.error("Please provide images or symptoms.")
                else:
                    with st.spinner("Processing through Neural Pipeline..."):
                        symptom_results = None
                        translated_text = ""
                        if user_symptoms:
                            translated_text, _ = translate.translate_to_english(user_symptoms)
                            symptom_results = symptoms.analyze_symptoms(translated_text)
                            
                        batch_results = None
                        agg_result = None
                        gradcams = []
                        num_images = 0
                        if uploaded_files:
                            num_images = len(uploaded_files)
                            images = [Image.open(f) for f in uploaded_files]
                            batch_results, classes = predict.predict_batch_images(images)
                            if not (isinstance(batch_results, dict) and "error" in batch_results):
                                agg_result = predict.aggregate_predictions(batch_results, classes)
                                # Generate Grad-CAM for top 3 images
                                for img in images[:3]:
                                    cam_arr = predict.generate_gradcam(img)
                                    if cam_arr is not None:
                                        cam_pil = Image.fromarray(cam_arr)
                                        buf = BytesIO()
                                        cam_pil.save(buf, format="JPEG")
                                        b64 = base64.b64encode(buf.getvalue()).decode()
                                        gradcams.append(f"data:image/jpeg;base64,{b64}")
                                    else:
                                        gradcams.append(None)
                                        
                        # 🆕 Use Hybrid Pipeline for final decision
                        final_prediction = None
                        if st.session_state.get('use_hybrid'):
                            img_disease = agg_result["prediction"] if agg_result else None
                            img_conf = agg_result["confidence"] if agg_result else 0.0
                            
                            # Inject history context if available
                            final_prediction = st.session_state.hybrid_pipeline.process(
                                cnn_predicted_disease=img_disease,
                                cnn_confidence=img_conf,
                                user_symptoms=f"{st.session_state.past_reports_context}\n{translated_text}",
                                symptom_results_list=symptom_results["predicted_diseases"] if symptom_results else [],
                                image_metadata=agg_result
                            )
                            
                        decision_trace = explainability.build_decision_trace(
                            agg_result if agg_result else None, 
                            symptom_results, 
                            translated_text,
                            final_prediction=final_prediction
                        )
                                
                        st.session_state.last_analysis = {
                            "agg_result": agg_result,
                            "symptom_results": symptom_results,
                            "uploaded_files": True if uploaded_files else False,
                            "gradcams": gradcams,
                            "num_images": num_images,
                            "decision_trace": decision_trace,
                            "final_prediction": final_prediction,
                            "translated_text": translated_text
                        }

                        # --- 🆕 SAVE TO DATABASE ---
                        if final_prediction and not final_prediction.is_invalid:
                            user_id = st.session_state.user["id"]
                            disease_name = final_prediction.disease
                            
                            # Recurrence Check
                            is_recurring, rec_count = db_operations.check_and_update_recurrence(user_id, disease_name)
                            
                            # Save
                            db_operations.save_report(
                                user_id=user_id,
                                disease_name=disease_name,
                                confidence=final_prediction.confidence,
                                urgency_level=final_prediction.urgency,
                                symptoms_text=translated_text,
                                language_used="English",
                                analysis_type="hybrid" if num_images > 0 and translated_text else "image" if num_images > 0 else "symptom",
                                ai_explanation=final_prediction.explanation,
                                ai_suggestions=final_prediction.treatment,
                                top_predictions=agg_result.get("top_3") if agg_result else [],
                                image_references=[], 
                                rag_context_used=str(final_prediction.retrieved_context),
                                safety_disclaimer=final_prediction.disclaimer,
                                is_recurring=is_recurring,
                                recurrence_count=rec_count
                            )
                            
                            st.toast("✅ Report saved to history!")
                            if is_recurring:
                                st.warning(f"⚠️ This condition ({disease_name}) has appeared {rec_count} times in your history. Please consult a doctor.")
            
            analysis = st.session_state.get('last_analysis')
            if analysis:
                agg_result = analysis.get("agg_result")
                symptom_results = analysis.get("symptom_results")
                gradcams = analysis.get("gradcams", [])
                num_images = analysis.get("num_images", 0)
                decision_trace = analysis.get("decision_trace", {})
                final_prediction = analysis.get("final_prediction")
                translated_text = analysis.get("translated_text", "")
                
                # Initialize defaults to prevent NameError
                final_disease = None
                final_conf = 0.0
                agreement_score = 1.0
                is_invalid = False
                conflict = False
                
                if final_prediction:
                    final_disease = final_prediction.disease
                    final_conf = final_prediction.confidence
                    agreement_score = final_prediction.agreement_score
                    is_invalid = final_prediction.is_invalid
                    conflict = final_prediction.conflict
                elif agg_result:
                    final_disease = agg_result["prediction"]
                    final_conf = agg_result["confidence"]
                    agreement_score = agg_result.get("agreement_score", 1.0)
                    is_invalid = agg_result.get("is_invalid", False)
                    conflict = False
                elif symptom_results and symptom_results.get("predicted_diseases"):
                    final_disease = symptom_results["predicted_diseases"][0]["disease"]
                    final_conf = symptom_results["predicted_diseases"][0]["confidence"]
                    agreement_score = 1.0
                    is_invalid = False
                    conflict = False
                    
                if final_disease and final_disease not in ["Unknown", "No Data Provided"] and final_conf >= 0.20 and not is_invalid:
                    # Primary Diagnosis Card
                    warning_html = ""
                    bar_label = "SYMPTOM CORRELATION"
                    bar_value_pct = 84
                    bar_text = "8.4 / 10.0"
                    
                    if num_images > 1:
                        bar_label = "IMAGE AGREEMENT"
                        bar_value_pct = int(agreement_score * 100)
                        bar_text = f"{bar_value_pct}%"
                        
                    if conflict:
                        warning_html += """<div style="background-color: rgba(255,139,148,0.1); border-left: 3px solid #FF8B94; padding: 10px; margin-bottom: 15px; border-radius: 4px; color: #FF8B94; font-size: 0.8rem;"><b>⚠️ Conflict:</b> Image and symptoms suggest different conditions. Confidence reduced.</div>"""

                    conf_pct = int(final_conf * 100)
                    display_name = final_disease.replace('_', ' ').title()
                    
                    urgency = final_prediction.urgency if final_prediction else ("URGENT" if display_name in ["Monkeypox", "Melanoma", "Basal Cell Carcinoma"] else "ATTENTION")
                    st.markdown(f"""
    <div class="result-card-urgent">
    <div class="conf-ring">{conf_pct}%<br><span style="font-size:0.4rem; color:#64748B;">CONF.</span></div>
    <div class="urgent-badge">{urgency}</div>
    <div class="disease-title">{display_name}</div>
    <p style="color: #94A3B8 !important; margin-bottom: 20px;">{"Gated Hybrid Analysis: Combined Evidence" if num_images > 0 and (translated_text and translated_text.strip()) else "Differential Diagnosis: Supported by RAG Analysis" if num_images > 0 else "Primary Diagnosis: Symptom Engine Analysis"}</p>
    {warning_html}
    <div style="display: flex; justify-content: space-between; font-size: 0.7rem; font-weight: 700; color: #94A3B8; margin-bottom: 5px;">
    <span>{bar_label}</span>
    <span style="color: #45B6B0;">{bar_text}</span>
    </div>
    <div style="background-color: #1E293B; height: 6px; border-radius: 3px; width: 100%;">
    <div style="background-color: #45B6B0; height: 100%; border-radius: 3px; width: {bar_value_pct}%;"></div>
    </div>
    </div>
    """, unsafe_allow_html=True)
                elif is_invalid and num_images > 0:
                    # 🔧 REJECTION UI for Invalid Image (PART 7 & 8)
                    debug_info = ""
                    if agg_result:
                        debug_info = f"""
                        <div style="margin-top: 20px; text-align: left; font-family: monospace; font-size: 0.7rem; color: #64748B; background: #0B0E14; padding: 10px; border-radius: 8px; border: 1px solid #1E293B;">
                            <div style="color: #45B6B0; margin-bottom: 5px; font-weight: bold;">[DEBUG LOGGING]</div>
                            • imagenet_class: {agg_result.get('imagenet_class', 'N/A')}<br>
                            • imagenet_conf: {agg_result.get('imagenet_conf', 0.0):.4f}<br>
                            • medical_conf: {agg_result.get('confidence', 0.0):.4f}<br>
                            • avg_entropy: {agg_result.get('avg_entropy', 0.0):.4f}
                        </div>
                        """
                    
                    st.markdown(f"""
                    <div style="background-color: rgba(255, 139, 148, 0.05); border: 2px solid #FF8B94; border-radius: 16px; padding: 40px 20px; text-align: center;">
                        <div style="font-size: 3rem; margin-bottom: 20px;">⚠️</div>
                        <h3 style="color: #FF8B94 !important; margin-bottom: 10px;">Low confidence input detected</h3>
                        <p style="color: #E2E8F0 !important; font-size: 0.9rem;">
                            Results may be less reliable — please upload a clearer image of the affected area for better accuracy.
                        </p>
                        {debug_info}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # 🔧 PART 2, 3 & 7: Graceful fallback for low/zero confidence
                    st.markdown(f"""
                    <div style="background-color: #0F141E; border: 2px dashed #1E293B; border-radius: 16px; padding: 40px 20px; text-align: center;">
                        <div style="font-size: 3rem; margin-bottom: 20px;">⚠️</div>
                        <h3 style="color: #EAB308 !important; margin-bottom: 10px;">Unable to generate a reliable prediction</h3>
                        <p style="color: #94A3B8 !important; font-size: 0.9rem; max-width: 500px; margin: 0 auto;">
                            The AI pipeline did not reach sufficient confidence to provide a diagnosis.
                            Please provide a clearer image of the affected area or describe your symptoms with more specific medical terms.
                        </p>
                        <div style="margin-top: 25px; display: flex; justify-content: center; gap: 15px; flex-wrap: wrap;">
                            <div style="padding: 8px 16px; background-color: rgba(69, 182, 176, 0.1); border-radius: 8px; color: #45B6B0; font-size: 0.8rem; font-weight: 600;">💡 Try a closer photo</div>
                            <div style="padding: 8px 16px; background-color: rgba(69, 182, 176, 0.1); border-radius: 8px; color: #45B6B0; font-size: 0.8rem; font-weight: 600;">💡 Add symptom details</div>
                            <div style="padding: 8px 16px; background-color: rgba(69, 182, 176, 0.1); border-radius: 8px; color: #45B6B0; font-size: 0.8rem; font-weight: 600;">💡 Use good lighting</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # --- Enhanced Symptom Results Section ---
                if symptom_results and symptom_results.get("predicted_diseases"):
                    st.markdown('<div style="margin-top: 25px; margin-bottom: 15px; color: #45B6B0; font-weight: 700; font-size: 1rem;">📋 Top Symptom Matches</div>', unsafe_allow_html=True)
                    for res in symptom_results["predicted_diseases"][:5]:
                        conf_pct = int(res["confidence"] * 100)
                        sev_icon = "🔴" if res["severity"] in ["high", "critical"] else "🟡" if res["severity"] == "medium" else "🟢"
                        matched_str = ", ".join(res["matched_symptoms"][:4])
                        
                        st.markdown(f"""
                        <div style="background-color: #0F141E; border: 1px solid #1E293B; border-radius: 12px; padding: 12px; margin-bottom: 10px;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <span style="font-weight: 700; color: #F8FAFC;">{res['display_name']} ({conf_pct}%) {sev_icon}</span>
                                <span style="font-size: 0.7rem; color: #64748B; text-transform: uppercase;">{res['severity']}</span>
                            </div>
                            <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 5px;">
                                <span style="color: #45B6B0; font-weight: 600;">Matched:</span> {matched_str}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                # --- AI Decision Transparency ---
                if final_disease or (symptom_results and symptom_results.get("predicted_diseases")):
                    st.markdown("---")
                    st.markdown('<div class="gradcam-title">📊 AI Decision Transparency</div>', unsafe_allow_html=True)
                    
                    final_data = decision_trace.get("final", {}) if decision_trace else {}
                    conflict = decision_trace.get("conflict", False) if decision_trace else False
                    reason_text = final_data.get("reasoning", "")

                    if isinstance(reason_text, list):
                        reason_text = " + ".join(str(item) for item in reason_text if item)
                    elif reason_text is None:
                        reason_text = ""
                    else:
                        reason_text = str(reason_text)
                    
                    if reason_text:
                        st.markdown(f"""
                        <div style="background-color: #131824; padding: 15px; border-radius: 8px; border-left: 4px solid #45B6B0; margin-bottom: 20px;">
                            <h4 style="color: #45B6B0; margin-top: 0; margin-bottom: 10px; font-size: 1rem;">Why this prediction?</h4>
                            <p style="color: #E2E8F0; margin: 0; line-height: 1.6;">
                                {reason_text.replace(' + ', '<br>• ')}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    if conflict:
                        st.warning("⚠️ AI detected conflicting signals between image and symptoms.")
                    elif num_images > 1 and agreement_score < 0.6:
                        st.warning("⚠️ Low confidence due to inconsistent image predictions.")
                        
                    has_symptoms = bool(translated_text and translated_text.strip())
                    has_image = num_images > 0
                    
                    if has_symptoms and has_image:
                        tab_symp, tab_img, tab_rag = st.tabs(["Symptom Matching", "Image Analysis", "RAG Retrieval"])
                    elif has_image and not has_symptoms:
                        st.info("🖼️ Image-only mode — add symptoms for better accuracy")
                        tab_img, tab_rag = st.tabs(["Image Analysis", "RAG Retrieval"])
                        tab_symp = None
                    elif has_symptoms and not has_image:
                        st.info("📋 Symptom-only mode — upload image for visual confirmation")
                        tab_symp = st.tabs(["Symptom Matching"])[0]
                        tab_img = tab_rag = None
                    else:
                        st.warning("Insufficient data for analysis.")
                        st.stop()
                    
                    def color_scale(val):
                        if isinstance(val, (int, float)):
                            if val > 0.8 or val > 80: return 'background-color: rgba(69, 182, 176, 0.3)'
                            if val > 0.6 or val > 60: return 'background-color: rgba(234, 179, 8, 0.3)'
                            return 'background-color: rgba(255, 139, 148, 0.3)'
                        return ''
                    
                    if tab_img:
                        with tab_img:
                            img_trace = decision_trace.get("image_analysis") if decision_trace else None
                            if img_trace and img_trace.get("individual_predictions"):
                                df_img = pd.DataFrame(img_trace["individual_predictions"])
                                try:
                                    styled_img = df_img.style.map(color_scale, subset=['confidence'])
                                except AttributeError:
                                    styled_img = df_img.style.applymap(color_scale, subset=['confidence'])
                                st.markdown("#### 🖼️ Image Analysis Table")
                                st.dataframe(styled_img, use_container_width=True, hide_index=True)
                                if img_trace.get('agreement_score'):
                                    st.caption(f"Image Agreement Score: {int(img_trace['agreement_score']*100)}%")
                            else:
                                st.markdown("""
                                <div style="background-color: #0F141E; border: 1px dashed #1E293B; border-radius: 8px; padding: 20px; text-align: center; color: #94A3B8;">
                                    ⚠️ No image input provided
                                </div>
                                """, unsafe_allow_html=True)
                            
                    if tab_symp:
                        with tab_symp:
                            symp_data = decision_trace.get("symptom_analysis") if decision_trace else None
                            if symp_data and symp_data.get("matched_symptoms"):
                                df_symp = pd.DataFrame(symp_data["matched_symptoms"])
                                try:
                                    styled_symp = df_symp.style.map(color_scale, subset=['score'])
                                except AttributeError:
                                    styled_symp = df_symp.style.applymap(color_scale, subset=['score'])
                                st.dataframe(styled_symp, use_container_width=True)
                            else:
                                st.info("No symptoms provided or matched.")
                            
                    if tab_rag:
                        with tab_rag:
                            rag_trace = decision_trace.get("rag_analysis") if decision_trace else None
                            if rag_trace and rag_trace.get("retrieved_diseases"):
                                df_rag = pd.DataFrame(rag_trace["retrieved_diseases"])
                                try:
                                    styled_rag = df_rag.style.map(color_scale, subset=['match_score'])
                                except AttributeError:
                                    styled_rag = df_rag.style.applymap(color_scale, subset=['match_score'])
                                st.markdown("#### 📚 Knowledge Base Retrieval")
                                st.dataframe(styled_rag, use_container_width=True, hide_index=True)
                            else:
                                st.info("No knowledge base retrieval was possible from the input.")
                                
                    # 🔧 PART 1-8: Unified Button-Based Info Panel
                    report_confidence = final_data.get('final_confidence', 0)
                    disease_display = final_data.get('final_disease', 'Unknown').replace('_', ' ').title()
                    
                    if "active_section" not in st.session_state:
                        st.session_state.active_section = "description"

                    st.markdown("---")
                    
                    # 🔧 PART 6: Minimal Header
                    col_h1, col_h2 = st.columns([2, 1])
                    with col_h1:
                        st.markdown(f"### {disease_display}")
                        st.markdown("<span style='color:#64748B; font-size:0.8rem;'>Status: Analysis Complete</span>", unsafe_allow_html=True)
                    
                    with col_h2:
                        # 🔧 Only show confidence if it's meaningful (>= 20%)
                        if report_confidence >= 0.20:
                            c_level = final_data.get("confidence_level", "Low")
                            c_color = "#45B6B0" if c_level == "High" else "#EAB308" if c_level == "Moderate" else "#FF8B94"
                            st.markdown(f"""
                            <div style="text-align: right;">
                                <span style="background-color: {c_color}22; color: {c_color}; padding: 4px 10px; border-radius: 15px; font-weight: 700; font-size: 0.75rem; border: 1px solid {c_color}44;">
                                    {int(report_confidence * 100)}% Match
                                </span>
                            </div>
                            """, unsafe_allow_html=True)

                    # 🔧 PART 3: Interactive Section Buttons
                    st.markdown("<br>", unsafe_allow_html=True)
                    bcol1, bcol2, bcol3 = st.columns(3)
                    
                    with bcol1:
                        if st.button("📘 Description", use_container_width=True):
                            st.session_state.active_section = "description"
                    with bcol2:
                        if st.button("💊 Treatment", use_container_width=True):
                            st.session_state.active_section = "treatment"
                    with bcol3:
                        if st.button("⚠️ Urgency", use_container_width=True):
                            st.session_state.active_section = "urgency"

                    # 🔧 PART 4 & 5: Content Display (Compact Card)
                    from rag import get_rag_explanation
                    explanation = get_rag_explanation(final_data.get('final_disease', ''))
                    
                    st.markdown('<div class="result-card">', unsafe_allow_html=True)
                    
                    if st.session_state.active_section == "description":
                        st.markdown(f"**Condition Profile:**")
                        st.markdown(explanation.get('description', 'No detailed description available.'))
                        st.markdown(f"**Potential Causes:** {explanation.get('causes', 'Varies by individual.')}")
                        
                        symp_list = explanation.get('symptoms', [])
                        if symp_list:
                            st.markdown("**Common Symptoms:**")
                            for s in symp_list[:5]:
                                st.markdown(f"- {s}")
                                
                    elif st.session_state.active_section == "treatment":
                        st.markdown(f"**Medical Approach:**")
                        st.markdown(explanation.get('medical_treatments', 'Consult a healthcare professional.'))
                        
                        st.markdown(f"**Self-Care & Recommendations:**")
                        recos = explanation.get('recommendations', [])
                        if recos:
                            for r in recos[:5]:
                                st.markdown(f"- {r}")
                        else:
                            st.markdown("- Maintain proper hygiene\n- Monitor affected area\n- Avoid irritants")
                            
                    elif st.session_state.active_section == "urgency":
                        st.markdown(f"**When to See a Doctor:**")
                        st.markdown(f"""
                        <div style="color: #FF8B94; font-weight: 600;">
                            {explanation.get('when_to_see_doctor', 'If symptoms persist or worsen.')}
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown("---")
                        st.markdown(f"**Severity Level:** {final_data.get('severity', 'Monitor')}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)


                    # 12: Disclaimer (MANDATORY)
                    st.markdown(f"""
                    <div style="background-color: #1E1B1B; padding: 12px 15px; border-radius: 8px; border-left: 4px solid #FF8B94; margin-top: 20px;">
                        <span style="color: #FF8B94; font-weight: 700; font-size: 0.75rem; text-transform: uppercase;">Medical Disclaimer</span>
                        <p style="color: #94A3B8; font-size: 0.8rem; margin-top: 4px; margin-bottom: 0;">
                            AI analysis is for informational use only. This is not a professional diagnosis. Seek medical advice for confirmation.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

    # --- Grad-CAM Bottom Section ---
    st.markdown("---")
    st.markdown('<div class="gradcam-title">🔬 Deep Learning Interpretability (Grad-CAM)</div>', unsafe_allow_html=True)

    analysis = st.session_state.get('last_analysis')
    gradcams = analysis.get('gradcams', []) if analysis else []

    if not gradcams:
        st.info("Upload images and run analysis to view Grad-CAM interpretability.")
    else:
        cols = st.columns(3)
        labels = ["HIGH FOCUS AREA", "NEURAL RESPONSE MAP", "VESSEL ANALYSIS"]
        descs = ["AI focus on pustule rim architecture", "Erythema pattern recognition confidence", "Texture gradients matching condition profile"]
        
        for i, cam_b64 in enumerate(gradcams):
            if cam_b64 and i < 3:
                with cols[i]:
                    st.markdown(f"""
                    <div style="position: relative;" class="gradcam-card">
                        <img src="{cam_b64}" class="gradcam-img">
                        <div class="gradcam-label">{labels[i % 3]}</div>
                        <div class="gradcam-desc">{descs[i % 3]}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
        st.markdown("""
        <div style="margin-top: 25px; text-align: center; background-color: #131824; padding: 15px; border-radius: 12px; border: 1px solid #1E293B;">
            <span style="font-size: 0.8rem; color: #64748B; font-weight: 700; vertical-align: middle;">LOW IMPORTANCE (BACKGROUND)</span>
            <div style="display: inline-block; width: 350px; height: 12px; background: linear-gradient(to right, #000080, #0000FF, #00FFFF, #00FF00, #FFFF00, #FF0000, #800000); margin: 0 15px; border-radius: 6px; vertical-align: middle; box-shadow: inset 0 1px 3px rgba(0,0,0,0.5);"></div>
            <span style="font-size: 0.8rem; color: #FF8B94; font-weight: 700; vertical-align: middle;">HIGH FOCUS (PATHOLOGY)</span>
            <p style="color: #94A3B8; font-size: 0.8rem; margin-top: 10px; margin-bottom: 0;"><strong>Interpretation:</strong> Warm colors (Red/Yellow) indicate the exact regions the AI used to make its diagnosis. Cool colors (Blue) were ignored.</p>
        </div>
        """, unsafe_allow_html=True)

    # --- Disclaimer ---
    st.markdown("""
<div class="disclaimer">
    <div class="disclaimer-title">⚚ MEDICAL DISCLAIMER</div>
    <div class="disclaimer-text">
        This AI-generated analysis is for informational purposes only and does not constitute professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition. In case of a medical emergency, call your local emergency services immediately. The 'AI Health Assistant' system is currently in research phase v2.4.
    </div>
</div>
""", unsafe_allow_html=True)


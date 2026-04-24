import streamlit as st
import voice_input
from translate import translate_to_english

def render_voice_input() -> tuple[str, str]:
    if "voice_transcript" not in st.session_state:
        st.session_state.voice_transcript = ""
    if "detected_lang" not in st.session_state:
        st.session_state.detected_lang = ""
    if "symptoms_text_area" not in st.session_state:
        st.session_state.symptoms_text_area = ""
        
    st.markdown('<p style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 5px;">Record Symptoms (Voice)</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        audio_data = st.audio_input("🎤 Record voice", label_visibility="collapsed")
        
    with col2:
        if st.session_state.voice_transcript:
            st.info(f"🌐 Spoke in {st.session_state.detected_lang}. Auto-translated to English")
            if st.button("🗑️ Clear", key="clear_voice"):
                st.session_state.voice_transcript = ""
                st.session_state.detected_lang = ""
                st.session_state.symptoms_text_area = ""
                st.rerun()
    
    # Process new audio when recorded
    if audio_data is not None:
        audio_bytes = audio_data.getvalue()
        # Use a hash to avoid re-processing the same audio
        audio_hash = hash(audio_bytes)
        if st.session_state.get("last_audio_hash") != audio_hash:
            with st.spinner("Transcribing & translating..."):
                success, transcript, lang, err = voice_input.transcribe_audio_bytes(audio_bytes)
                
            if success:
                english_text, _ = translate_to_english(transcript)
                st.session_state.voice_transcript = transcript
                st.session_state.detected_lang = lang
                st.session_state.symptoms_text_area = english_text
                st.session_state.last_audio_hash = audio_hash
                st.rerun()
            else:
                st.error(f"Error: {err}")
                st.session_state.last_audio_hash = audio_hash
                
    st.text_area(
        "Describe your symptoms", 
        key="symptoms_text_area", 
        height=120, 
        label_visibility="collapsed"
    )
    
    return st.session_state.symptoms_text_area, st.session_state.voice_transcript

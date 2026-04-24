import speech_recognition as sr
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
import io

DetectorFactory.seed = 0

def detect_language(text: str) -> str:
    lang_map = {
        "hi": "Hindi",
        "pa": "Punjabi",
        "es": "Spanish",
        "en": "English",
    }
    try:
        code = detect(text)
        return lang_map.get(code, f"Unknown ({code})")
    except LangDetectException:
        return "Unknown"

def transcribe_audio_bytes(audio_bytes: bytes) -> tuple[bool, str, str, str]:
    """Transcribe audio bytes (WAV format from Streamlit audio_input) using Google Speech Recognition."""
    r = sr.Recognizer()
    
    try:
        audio_file = io.BytesIO(audio_bytes)
        with sr.AudioFile(audio_file) as source:
            audio = r.record(source)
    except Exception as e:
        return False, "", "Unknown", f"Failed to read audio: {e}"
    
    languages_to_try = ["hi-IN", "en-IN", "pa-IN"]
    
    for lang in languages_to_try:
        try:
            transcript = r.recognize_google(audio, language=lang)
            if transcript:
                detected = detect_language(transcript)
                return True, transcript, detected, ""
        except sr.UnknownValueError:
            continue
        except sr.RequestError as e:
            return False, "", "Unknown", f"API Error: {e}"
            
    return False, "", "Unknown", "Could not understand audio"

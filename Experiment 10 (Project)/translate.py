from deep_translator import GoogleTranslator

def translate_to_english(text):
    """
    Translates input text (Hindi, Punjabi, etc.) to English.
    Returns the translated text and the detected source language.
    """
    if not text or text.strip() == "":
        return "", "Unknown"
        
    try:
        translator = GoogleTranslator(source='auto', target='en')
        translated_text = translator.translate(text)
        
        detected_lang = "Auto-detected"
        
        return translated_text, detected_lang
    except Exception as e:
        print(f"Translation Error: {e}")
        # Fallback to returning original text if translation fails (e.g. API limits)
        return text, "Error/Fallback"

if __name__ == "__main__":
    # Test cases
    test_hindi = "मुझे बुखार और त्वचा पर लाल चकत्ते हैं"
    test_punjabi = "ਮੈਨੂੰ ਖੰਘ ਅਤੇ ਬੁਖਾਰ ਹੈ"
    
    en_hi, lang_hi = translate_to_english(test_hindi)
    print(f"Hindi -> English: {en_hi} (Detected: {lang_hi})")
    
    en_pa, lang_pa = translate_to_english(test_punjabi)
    print(f"Punjabi -> English: {en_pa} (Detected: {lang_pa})")

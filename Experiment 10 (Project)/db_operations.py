import datetime
from typing import Dict, List, Optional, Tuple, Any
from supabase_config import get_supabase_client

# Initialize Supabase client
supabase = get_supabase_client()

# =========================================================
# 1. AUTH FUNCTIONS
# =========================================================

def sign_up(email, password, full_name, age, gender, phone_number, location, medical_history) -> Tuple[bool, str, Optional[str]]:
    """
    Signs up a new user and creates their profile in the profiles table.
    Returns (success: bool, message: str, user_id: str)
    """
    try:
        # Create user in Supabase Auth
        auth_response = supabase.auth.sign_up({
            "email": email,
            "password": password
        })
        
        if not auth_response.user:
            return False, "Signup failed: Authentication error.", None
        
        user_id = auth_response.user.id
        
        # Create entry in profiles table
        profile_data = {
            "id": user_id,
            "full_name": full_name,
            "age": int(age) if age else None,
            "gender": gender,
            "phone_number": phone_number,
            "location": location,
            "medical_history": medical_history,
            "role": "patient" # Default role
        }
        
        supabase.table("profiles").insert(profile_data).execute()
        
        return True, "Signup successful! You can now log in.", user_id
    except Exception as e:
        return False, f"Error during signup: {str(e)}", None

def sign_in(email, password) -> Tuple[bool, str, Optional[Any]]:
    """
    Authenticates a user and returns their user object with profile info.
    Returns (success: bool, message: str, user_object: dict)
    """
    try:
        response = supabase.auth.sign_in_with_password({
            "email": email,
            "password": password
        })
        
        if not response.user:
            return False, "Sign-in failed: Invalid credentials.", None
        
        # Fetch profile info
        profile = supabase.table("profiles").select("*").eq("id", response.user.id).single().execute()
        
        user_data = {
            "id": response.user.id,
            "email": response.user.email,
            "profile": profile.data
        }
        
        # Update last login
        update_last_login(response.user.id)
        
        return True, "Sign-in successful!", user_data
    except Exception as e:
        return False, f"Error during sign-in: {str(e)}", None

def sign_out() -> Tuple[bool, str]:
    """
    Signs out the current user session.
    """
    try:
        supabase.auth.sign_out()
        return True, "Signed out successfully."
    except Exception as e:
        return False, f"Error during sign-out: {str(e)}"

def update_last_login(user_id) -> bool:
    """
    Updates the last_login timestamp for a user in the profiles table.
    """
    try:
        supabase.table("profiles").update({"last_login": datetime.datetime.now().isoformat()}).eq("id", user_id).execute()
        return True
    except:
        return False

# =========================================================
# 2. REPORT FUNCTIONS
# =========================================================

def save_report(user_id, disease_name, confidence, urgency_level, symptoms_text,
                language_used, analysis_type, ai_explanation, ai_suggestions,
                top_predictions, image_references, rag_context_used,
                safety_disclaimer, user_notes=None, is_recurring=False, recurrence_count=1) -> Tuple[bool, Optional[str]]:
    """
    Saves a generated medical report to the database.
    """
    try:
        report_data = {
            "user_id": user_id,
            "disease_name": disease_name,
            "confidence": float(confidence),
            "urgency_level": urgency_level,
            "symptoms_text": symptoms_text,
            "language_used": language_used,
            "analysis_type": analysis_type,
            "ai_explanation": ai_explanation,
            "ai_suggestions": ai_suggestions,
            "top_predictions": top_predictions,
            "image_references": image_references,
            "rag_context_used": rag_context_used,
            "safety_disclaimer": safety_disclaimer,
            "is_recurring": is_recurring,
            "recurrence_count": recurrence_count,
            "user_notes": user_notes
        }
        
        response = supabase.table("reports").insert(report_data).execute()
        
        if response.data:
            return True, response.data[0]["id"]
        return False, "Failed to save report: No data returned."
    except Exception as e:
        print(f"Error saving report: {e}")
        return False, str(e)

def get_user_reports(user_id, limit=10, include_deleted=False) -> List[Dict]:
    """
    Retrieves the latest reports for a specific user, excluding soft-deleted ones by default.
    """
    try:
        query = supabase.table("reports").select("*").eq("user_id", user_id).order("report_date", desc=True).limit(limit)
        
        if not include_deleted:
            query = query.eq("is_deleted", False)
            
        response = query.execute()
        return response.data if response.data else []
    except Exception as e:
        print(f"Error fetching reports: {e}")
        return []

def get_report_by_id(report_id) -> Optional[Dict]:
    """
    Fetches a single report by its unique ID.
    """
    try:
        response = supabase.table("reports").select("*").eq("id", report_id).single().execute()
        return response.data if response.data else None
    except Exception as e:
        print(f"Error fetching report {report_id}: {e}")
        return None

def delete_report(report_id, user_id) -> Tuple[bool, str]:
    """
    Performs a soft delete on a report by setting is_deleted=True.
    """
    try:
        response = supabase.table("reports").update({"is_deleted": True}).eq("id", report_id).eq("user_id", user_id).execute()
        if response.data:
            return True, "Report moved to trash."
        return False, "Report not found or permission denied."
    except Exception as e:
        return False, str(e)

def add_user_note(report_id, user_id, note_text) -> Tuple[bool, str]:
    """
    Updates the user_notes field for a specific report.
    """
    try:
        response = supabase.table("reports").update({"user_notes": note_text}).eq("id", report_id).eq("user_id", user_id).execute()
        if response.data:
            return True, "Note updated successfully."
        return False, "Report not found or permission denied."
    except Exception as e:
        return False, str(e)

# =========================================================
# 3. RECURRENCE DETECTION
# =========================================================

def check_and_update_recurrence(user_id, disease_name) -> Tuple[bool, int]:
    """
    Queries history to see if a disease has appeared before.
    Logic: Count existing reports of same disease for user.
    """
    try:
        response = supabase.table("reports").select("id", count="exact").eq("user_id", user_id).eq("disease_name", disease_name).eq("is_deleted", False).execute()
        
        count = response.count if response.count is not None else 0
        
        if count > 0:
            return True, int(count + 1)
        else:
            return False, 1
    except Exception as e:
        print(f"Recurrence check error: {e}")
        return False, 1

# =========================================================
# 4. DOCTOR PORTAL FUNCTIONS
# =========================================================

def grant_doctor_access(patient_id, doctor_id) -> Tuple[bool, str]:
    """
    Creates or updates an access record allowing a doctor to view a patient's data.
    """
    try:
        data = {"patient_id": patient_id, "doctor_id": doctor_id, "is_active": True}
        supabase.table("doctor_patient_access").upsert(data, on_conflict="doctor_id,patient_id").execute()
        return True, "Access granted to doctor."
    except Exception as e:
        return False, str(e)

def revoke_doctor_access(patient_id, doctor_id) -> Tuple[bool, str]:
    """
    Deactivates a doctor's access to a patient's data.
    """
    try:
        supabase.table("doctor_patient_access").update({"is_active": False}).eq("patient_id", patient_id).eq("doctor_id", doctor_id).execute()
        return True, "Access revoked."
    except Exception as e:
        return False, str(e)

def get_doctor_patients(doctor_id) -> List[Dict]:
    """
    Returns a list of patient profiles who have granted active access to the doctor.
    """
    try:
        response = supabase.table("doctor_patient_access").select("patient_id, profiles!doctor_patient_access_patient_id_fkey(*)").eq("doctor_id", doctor_id).eq("is_active", True).execute()
        
        patients = []
        if response.data:
            for item in response.data:
                if item.get("profiles"):
                    patients.append(item["profiles"])
        return patients
    except Exception as e:
        print(f"Error fetching patients for doctor {doctor_id}: {e}")
        return []

def get_patient_reports_for_doctor(doctor_id, patient_id, limit=20) -> List[Dict]:
    """
    Retrieves reports for a patient if and only if the doctor has active access.
    """
    try:
        # Verify active access
        access = supabase.table("doctor_patient_access").select("id").eq("doctor_id", doctor_id).eq("patient_id", patient_id).eq("is_active", True).execute()
        
        if not access.data:
            return []
            
        # Fetch reports using existing function
        return get_user_reports(patient_id, limit=limit)
    except Exception as e:
        print(f"Security check/fetch failed for doctor {doctor_id}: {e}")
        return []

# =========================================================
# 5. ANALYTICS FUNCTIONS
# =========================================================

def update_analytics(disease_name, urgency_level, confidence) -> bool:
    """
    Explicitly updates analytics summary. 
    Note: Database trigger already handles this on INSERT.
    """
    # Placeholder as DB trigger handles real-time updates.
    return True

def get_analytics_summary(top_n=10) -> List[Dict]:
    """
    Retrieves global disease statistics ordered by prevalence.
    """
    try:
        response = supabase.table("analytics_summary").select("*").order("total_cases", desc=True).limit(top_n).execute()
        return response.data if response.data else []
    except Exception as e:
        print(f"Error fetching analytics summary: {e}")
        return []

# =========================================================
# 6. CONTEXT FORMATTING
# =========================================================

def format_reports_as_context(selected_reports: List[Dict]) -> str:
    """
    Formats a list of past reports into a structured text block for LLM context.
    """
    if not selected_reports:
        return ""
        
    context = "=== PATIENT HISTORY ===\n\n"
    context += "The following are confirmed past diagnoses and symptom history for this patient:\n\n"
    
    for r in selected_reports:
        date = r.get("report_date", "N/A")[:10]
        disease = r.get("disease_name", "Unknown")
        conf = r.get("confidence", 0)
        urgency = r.get("urgency_level", "Unknown")
        symptoms = r.get("symptoms_text", "None")
        lang = r.get("language_used", "English")
        rec = "Yes" if r.get("is_recurring") else "No"
        count = r.get("recurrence_count", 1)
        
        context += f"DATE: {date} | DIAGNOSIS: {disease} ({int(conf*100)}% confidence)\n"
        context += f"URGENCY: {urgency} | RECURRING: {rec} (Occurrence #{count})\n"
        context += f"RECORDED SYMPTOMS: {symptoms}\n"
        context += f"LANGUAGE: {lang}\n"
        context += "-" * 30 + "\n"
        
    context += "\n=== END OF HISTORY ===\n"
    context += "INSTRUCTION: Use this history to personalize recommendations and flag recurring conditions. "
    context += "Prioritize continuity of care and flag if symptoms are worsening over time."
    
    return context

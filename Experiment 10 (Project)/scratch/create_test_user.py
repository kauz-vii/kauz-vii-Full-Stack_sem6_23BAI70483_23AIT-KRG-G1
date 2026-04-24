import os
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")

supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

email = "testuser@example.com"
password = "Password123!"

try:
    # Use admin API to create user without email confirmation and bypass rate limits
    response = supabase.auth.admin.create_user({
        "email": email,
        "password": password,
        "email_confirm": True
    })
    print(f"User created: {response.user.id}")
    
    # Create profile
    profile_data = {
        "id": response.user.id,
        "full_name": "Test User",
        "age": 30,
        "gender": "Male",
        "phone_number": "1234567890",
        "location": "Test City",
        "medical_history": "None",
        "role": "patient"
    }
    
    profile_response = supabase.table("profiles").insert(profile_data).execute()
    print(f"Profile created: {profile_response.data}")

except Exception as e:
    print(f"Error: {e}")

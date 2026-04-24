import os
from supabase import create_client, Client
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Supabase Credentials
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_ANON_KEY = os.environ.get("SUPABASE_ANON_KEY")       # Publishable Key (Public)
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY") # Secret Key (Private/Admin)

def get_supabase_client() -> Client:
    """
    Returns a Supabase client using the SERVICE ROLE key.
    Use this for backend operations (Signup, Analytics, Database Triggers).
    """
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        raise ValueError("Supabase credentials missing. Ensure SUPABASE_URL and SUPABASE_SERVICE_KEY are set in .env")
    
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

def get_supabase_anon_client() -> Client:
    """
    Returns a Supabase client using the ANON key.
    Use this for standard user-level operations that respect RLS.
    """
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        raise ValueError("Supabase credentials missing. Ensure SUPABASE_URL and SUPABASE_ANON_KEY are set in .env")
    
    return create_client(SUPABASE_URL, SUPABASE_ANON_KEY)

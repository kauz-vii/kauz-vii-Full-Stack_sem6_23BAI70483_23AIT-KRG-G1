-- SUPABASE DATABASE SCHEMA FOR AI HEALTH ASSISTANT

-- 1. Profiles Table
CREATE TABLE IF NOT EXISTS profiles (
    id UUID PRIMARY KEY REFERENCES auth.users ON DELETE CASCADE,
    full_name TEXT NOT NULL,
    age INTEGER,
    gender TEXT CHECK (gender IN ('Male', 'Female', 'Other')),
    phone_number TEXT,
    location TEXT,
    medical_history TEXT,
    role TEXT DEFAULT 'patient' CHECK (role IN ('patient', 'doctor')),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_login TIMESTAMP WITH TIME ZONE
);

-- 2. Reports Table
CREATE TABLE IF NOT EXISTS reports (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    report_date TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    disease_name TEXT NOT NULL,
    confidence FLOAT NOT NULL,
    urgency_level TEXT CHECK (urgency_level IN ('URGENT', 'CAUTION', 'MONITOR', 'ATTENTION')),
    symptoms_text TEXT,
    language_used TEXT DEFAULT 'English',
    analysis_type TEXT CHECK (analysis_type IN ('image', 'symptom', 'hybrid')),
    ai_explanation TEXT,
    ai_suggestions TEXT,
    top_predictions JSONB,
    image_references JSONB, -- List of paths
    rag_context_used TEXT,
    safety_disclaimer TEXT,
    is_recurring BOOLEAN DEFAULT FALSE,
    recurrence_count INTEGER DEFAULT 1,
    user_notes TEXT,
    is_deleted BOOLEAN DEFAULT FALSE
);

-- 3. Doctor Patient Access Table
CREATE TABLE IF NOT EXISTS doctor_patient_access (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doctor_id UUID NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    patient_id UUID NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    granted_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    is_active BOOLEAN DEFAULT TRUE,
    UNIQUE(doctor_id, patient_id)
);

-- 4. Analytics Summary Table
CREATE TABLE IF NOT EXISTS analytics_summary (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    disease_name TEXT UNIQUE NOT NULL,
    total_cases INTEGER DEFAULT 0,
    urgent_cases INTEGER DEFAULT 0,
    avg_confidence FLOAT DEFAULT 0,
    last_seen TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- INDEXES
CREATE INDEX IF NOT EXISTS idx_reports_user_id ON reports(user_id);
CREATE INDEX IF NOT EXISTS idx_reports_disease_name ON reports(disease_name);
CREATE INDEX IF NOT EXISTS idx_reports_report_date ON reports(report_date);
CREATE INDEX IF NOT EXISTS idx_access_doctor_id ON doctor_patient_access(doctor_id);

-- ROW LEVEL SECURITY (RLS)
ALTER TABLE profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE reports ENABLE ROW LEVEL SECURITY;
ALTER TABLE doctor_patient_access ENABLE ROW LEVEL SECURITY;
ALTER TABLE analytics_summary ENABLE ROW LEVEL SECURITY;

-- Profiles Policies
CREATE POLICY "Users can read their own profile" ON profiles 
    FOR SELECT USING (auth.uid() = id);

CREATE POLICY "Users can update their own profile" ON profiles 
    FOR UPDATE USING (auth.uid() = id);

CREATE POLICY "Doctors can read patient profiles they have access to" ON profiles
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM doctor_patient_access dpa 
            WHERE dpa.doctor_id = auth.uid() AND dpa.patient_id = profiles.id AND dpa.is_active = TRUE
        )
    );

-- Reports Policies
CREATE POLICY "Users can read their own reports" ON reports 
    FOR SELECT USING (auth.uid() = user_id AND is_deleted = FALSE);

CREATE POLICY "Users can update their own reports" ON reports 
    FOR UPDATE USING (auth.uid() = user_id);

CREATE POLICY "Doctors can read patient reports they have access to" ON reports
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM doctor_patient_access dpa 
            WHERE dpa.doctor_id = auth.uid() AND dpa.patient_id = reports.user_id AND dpa.is_active = TRUE
        )
    );

-- Doctor Patient Access Policies
CREATE POLICY "Patients can manage their own access records" ON doctor_patient_access
    FOR ALL USING (auth.uid() = patient_id);

CREATE POLICY "Doctors can view their access records" ON doctor_patient_access
    FOR SELECT USING (auth.uid() = doctor_id);

-- Analytics Policies
CREATE POLICY "Analytics readable by everyone" ON analytics_summary
    FOR SELECT USING (TRUE);

-- TRIGGER FOR ANALYTICS
CREATE OR REPLACE FUNCTION update_analytics_summary()
RETURNS TRIGGER AS $$
BEGIN
    INSERT INTO analytics_summary (disease_name, total_cases, urgent_cases, avg_confidence, last_seen)
    VALUES (
        NEW.disease_name, 
        1, 
        CASE WHEN NEW.urgency_level = 'URGENT' THEN 1 ELSE 0 END, 
        NEW.confidence, 
        NEW.report_date
    )
    ON CONFLICT (disease_name) DO UPDATE SET
        total_cases = analytics_summary.total_cases + 1,
        urgent_cases = analytics_summary.urgent_cases + (CASE WHEN EXCLUDED.urgent_cases = 1 THEN 1 ELSE 0 END),
        avg_confidence = (analytics_summary.avg_confidence * analytics_summary.total_cases + EXCLUDED.avg_confidence) / (analytics_summary.total_cases + 1),
        last_seen = EXCLUDED.last_seen;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trigger_update_analytics
AFTER INSERT ON reports
FOR EACH ROW
WHEN (NEW.is_deleted = FALSE)
EXECUTE FUNCTION update_analytics_summary();

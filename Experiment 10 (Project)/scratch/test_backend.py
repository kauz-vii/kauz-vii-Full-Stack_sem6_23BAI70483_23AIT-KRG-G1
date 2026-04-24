import sys
import os
sys.path.append(os.getcwd())

try:
    import symptoms
    import predict
    import explainability
    import rag
    
    print("Modules loaded successfully")
    
    # Test symptom analysis
    res = symptoms.analyze_symptoms("I have fever and chills")
    print(f"Symptom results: {len(res.get('predicted_diseases', []))} matches")
    
    # Test explainability (dummy data)
    trace = explainability.build_decision_trace(None, res, "I have fever and chills")
    print(f"Decision trace built: {trace.keys()}")
    print(f"Final decision: {trace.get('final_decision', {}).get('final_disease')}")

except Exception as e:
    import traceback
    traceback.print_exc()

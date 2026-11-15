from pathlib import Path

import pandas as pd
import joblib
import warnings

# Suppress warnings for cleaner terminal output
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / 'heart_disease_model.pkl'

# 1. Instantly load the pre-trained model
try:
    model = joblib.load(MODEL_PATH)
    print("Pre-trained model loaded successfully!")
except FileNotFoundError:
    print(f"Error: '{MODEL_PATH.name}' not found. Run the training script first.")
    raise SystemExit(1)

# 2. Define the prompts
prompts = {
    'age': 'Age (in years): ',
    'sex': 'Sex (1 = male, 0 = female): ',
    'cp': 'Chest pain type (1=typical angina, 2=atypical, 3=non-anginal, 4=asymptomatic): ',
    'trestbps': 'Resting blood pressure (in mm Hg): ',
    'chol': 'Serum cholesterol (in mg/dl): ',
    'fbs': 'Fasting blood sugar > 120 mg/dl (1 = true, 0 = false): ',
    'restecg': 'Resting ECG results (0=normal, 1=abnormality, 2=hypertrophy): ',
    'thalach': 'Maximum heart rate achieved: ',
    'exang': 'Exercise induced angina (1 = yes, 0 = no): ',
    'oldpeak': 'ST depression induced by exercise (e.g., 2.3): ',
    'slope': 'Slope of the peak exercise ST segment (1=upsloping, 2=flat, 3=downsloping): ',
    'ca': 'Number of major vessels colored by fluoroscopy (0-3): ',
    'thal': 'Thal (3 = normal, 6 = fixed defect, 7 = reversable defect): '
}

columns = list(prompts.keys())

# 3. Start the interactive loop
while True:
    print("\n" + "=" * 40)
    print("   ENTER PATIENT DETAILS FOR PREDICTION   ")
    print("=" * 40)
    
    user_data = {}
    
    # Collect inputs from the user
    for feature in columns:
        while True:
            try:
                val = input(prompts[feature])
                user_data[feature] = [float(val)]
                break
            except ValueError:
                print("Invalid input. Please enter a numerical value.")
    
    # Convert input to DataFrame
    input_df = pd.DataFrame(user_data)
    
    # Predict directly using the loaded pipeline (it scales automatically)
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    print("\n" + "=" * 35)
    print("         PREDICTION RESULT         ")
    print("=" * 35)
    
    if prediction == 1:
        print(f"OUTCOME: Heart Disease PRESENCE detected.")
    else:
        print(f"OUTCOME: Heart Disease ABSENCE (Healthy).")
        
    print(f"RISK PROBABILITY: {probability:.2%}")
    print("=" * 35 + "\n")
    
    # Ask to continue
    cont = input("Do you want to predict another patient? (y/n): ").strip().lower()
    if cont != 'y':
        print("Exiting prediction tool...")
        break
import pandas as pd
import joblib
import warnings

# Suppress warnings for cleaner terminal output
warnings.filterwarnings('ignore')

# 1. Instantly load the pre-trained model
try:
    model = joblib.load('MEDICARE_PROJECT_AI/stroke_ai_project/stroke_disease_model.pkl')
    scaler = joblib.load('MEDICARE_PROJECT_AI/stroke_ai_project/stroke_disease_scaler.pkl')
    print("Pre-trained model loaded successfully!")
except FileNotFoundError:
    print("Error: Model or scaler file not found. Run the training script first.")
    exit()


prompts = {
    'age': 'Age (in years): ',
    'hypertension': 'Hypertension (1 = Yes, 0 = No): ',
    'heart_disease': 'Heart Disease (1 = Yes, 0 = No): ',
    'avg_glucose_level': 'Average Glucose Level (e.g., 105.0): ',
    'bmi': 'Body Mass Index (BMI, e.g., 28.5): ',
    'gender_Male': 'Is the patient Male? (1 = Yes, 0 = No/Female): ',
    'ever_married_Yes': 'Has the patient ever been married? (1 = Yes, 0 = No): ',
    'work_type_Never_worked': 'Has the patient never worked? (1 = Yes, 0 = No): ',
    'work_type_Private': 'Does the patient work in the Private sector? (1 = Yes, 0 = No): ',
    'work_type_Self-employed': 'Is the patient Self-Employed? (1 = Yes, 0 = No): ',
    'work_type_children': 'Is the patient a child? (1 = Yes, 0 = No): ',
    'Residence_type_Urban': 'Does the patient live in an Urban area? (1 = Yes, 0 = Rural): ',
    'smoking_status_formerly smoked': 'Is the patient a former smoker? (1 = Yes, 0 = No): ',
    'smoking_status_never smoked': 'Has the patient never smoked? (1 = Yes, 0 = No): ',
    'smoking_status_smokes': 'Does the patient currently smoke? (1 = Yes, 0 = No): '
}
columns = list(prompts.keys())
while True:
    print("\n" + "=" * 45)
    print("   ENTER PATIENT DETAILS FOR STROKE PREDICTION   ")
    print("=" * 45)
    
    user_data = {}
    
    for feature in columns:
        while True:
            try:
                val = input(prompts[feature])
                user_data[feature] = [float(val)]
                break
            except ValueError:
                print("Invalid input. Please enter a numerical value (0, 1, or a decimal).")
    
    # Convert and scale input
    input_df = pd.DataFrame(user_data)
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]
    
    print("\n" + "=" * 35)
    print("         PREDICTION RESULT         ")
    print("=" * 35)
    
    if prediction == 1:
        print(f"OUTCOME: HIGH RISK of Stroke detected.")
    else:
        print(f"OUTCOME: LOW RISK of Stroke (Healthy).")
        
    print(f"RISK PROBABILITY: {probability:.2%}")
    print("=" * 35 + "\n")
    
    cont = input("Do you want to predict another patient? (y/n): ").strip().lower()
    if cont != 'y':
        print("Exiting prediction tool...")
        break
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "stroke_disease_model.pkl"
SCALER_PATH = BASE_DIR / "stroke_disease_scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

FEATURE_COLUMNS = [
    "age", "hypertension", "heart_disease", "avg_glucose_level", "bmi",
    "gender_Male", "ever_married_Yes", "work_type_Never_worked",
    "work_type_Private", "work_type_Self-employed", "work_type_children",
    "Residence_type_Urban", "smoking_status_formerly smoked",
    "smoking_status_never smoked", "smoking_status_smokes"
]

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "MediCare Stroke Prediction API is running!"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Please send valid JSON data."}), 400

        work_type = str(data.get("work_type", ""))
        smoking = str(data.get("smoking_status", ""))

        input_data = {
            "age": float(data["age"]),
            "hypertension": float(data["hypertension"]),
            "heart_disease": float(data["heart_disease"]),
            "avg_glucose_level": float(data["avg_glucose_level"]),
            "bmi": float(data["bmi"]),
            "gender_Male": 1.0 if str(data.get("gender")) == "Male" else 0.0,
            "ever_married_Yes": 1.0 if str(data.get("ever_married")) == "Yes" else 0.0,
            "work_type_Never_worked": 1.0 if work_type == "Never_worked" else 0.0,
            "work_type_Private": 1.0 if work_type == "Private" else 0.0,
            "work_type_Self-employed": 1.0 if work_type == "Self-employed" else 0.0,
            "work_type_children": 1.0 if work_type == "children" else 0.0,
            "Residence_type_Urban": 1.0 if str(data.get("residence")) == "Urban" else 0.0,
            "smoking_status_formerly smoked": 1.0 if smoking == "formerly smoked" else 0.0,
            "smoking_status_never smoked": 1.0 if smoking == "never smoked" else 0.0,
            "smoking_status_smokes": 1.0 if smoking == "smokes" else 0.0,
        }

        patient_df = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)
        patient_scaled = scaler.transform(patient_df)

        prediction = int(model.predict(patient_scaled)[0])
        score = float(model.predict_proba(patient_scaled)[0][1])

        result = "Higher stroke risk pattern" if prediction == 1 else "Lower stroke risk pattern"

        return jsonify({
            "success": True,
            "prediction": prediction,
            "result": result,
            "model_score": round(score * 100, 2),
            "message": (
                "This is an experimental machine-learning estimate, "
                "not a medical diagnosis. Please consult a qualified "
                "healthcare professional."
            )
        })
    except Exception as error:
        print("Prediction error:", error)
        return jsonify({"error": "Please check all fields and try again."}), 400

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5002)

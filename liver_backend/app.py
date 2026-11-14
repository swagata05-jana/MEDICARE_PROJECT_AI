
from pathlib import Path

import joblib
import pandas as pd

from flask import Flask, request, jsonify
from flask_cors import CORS


app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "liver_model.pkl"

# Load trained model
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURE_COLUMNS = bundle["feature_columns"]

NUMERIC_FEATURES = [
    col for col in FEATURE_COLUMNS if col != "Gender"
]


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "MediCare Liver Prediction API is running!"
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Please send valid JSON data."}), 400

        missing = [
            col for col in FEATURE_COLUMNS
            if col not in data or data[col] is None or str(data[col]).strip() == ""
        ]

        if missing:
            return jsonify({
                "error": "Missing required fields.",
                "fields": missing
            }), 400

        # Prepare input in the exact training feature order.
        input_data = {}

        for col in NUMERIC_FEATURES:
            try:
                value = float(data[col])
                if not pd.notna(value):
                    raise ValueError()
                input_data[col] = value
            except (ValueError, TypeError):
                return jsonify({
                    "error": f"Invalid numeric value for {col}."
                }), 400

        gender = str(data["Gender"]).strip().capitalize()

        if gender not in ["Male", "Female"]:
            return jsonify({
                "error": "Gender must be Male or Female."
            }), 400

        input_data["Gender"] = gender

        patient_df = pd.DataFrame(
            [input_data],
            columns=FEATURE_COLUMNS
        )

        prediction = int(model.predict(patient_df)[0])
        score = float(model.predict_proba(patient_df)[0][1])

        if prediction == 1:
            result = "Liver patient pattern"
        else:
            result = "Non-liver patient pattern"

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
        return jsonify({
            "error": "Prediction could not be completed."
        }), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)

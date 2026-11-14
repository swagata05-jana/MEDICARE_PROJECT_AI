
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)
CORS(app)

# Load trained model
MODEL_PATH = Path(__file__).resolve().parent / "diabetes_model.pkl"
model = joblib.load(MODEL_PATH)

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

@app.route("/", methods=["GET"])
def home():
    return "MediCare Diabetes Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "success": False,
                "message": "Please provide patient information."
            }), 400

        # Validate required fields
        missing = [f for f in FEATURES if f not in data]

        if missing:
            return jsonify({
                "success": False,
                "message": "Missing fields: " + ", ".join(missing)
            }), 400

        # Convert inputs to numeric values
        values = {}

        for feature in FEATURES:
            values[feature] = float(data[feature])

            if not pd.notna(values[feature]):
                raise ValueError(f"Invalid value for {feature}")

        # Basic input validation
        if values["Pregnancies"] < 0 or values["Pregnancies"] > 20:
            raise ValueError("Invalid number of pregnancies.")

        if values["Age"] < 18 or values["Age"] > 120:
            raise ValueError("Age must be between 18 and 120.")

        for feature in [
            "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction"
        ]:
            if values[feature] <= 0:
                raise ValueError(f"{feature} must be greater than zero.")

        # Prepare input
        input_df = pd.DataFrame([values], columns=FEATURES)

        # Prediction
        prediction = int(model.predict(input_df)[0])

        probabilities = model.predict_proba(input_df)[0]
        model_score = float(probabilities[list(model.classes_).index(prediction)])

        if prediction == 1:
            result = "Diabetes-associated pattern detected"
        else:
            result = "No diabetes-associated pattern detected"

        return jsonify({
            "success": True,
            "prediction": prediction,
            "result": result,
            "model_score": round(model_score * 100, 2),
            "message": (
                "Experimental machine-learning output only. "
                "This is not a medical diagnosis. "
                "Please consult a qualified healthcare professional."
            )
        })

    except (ValueError, TypeError) as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 400

    except Exception as e:
        return jsonify({
            "success": False,
            "message": "Prediction failed. Please try again."
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)

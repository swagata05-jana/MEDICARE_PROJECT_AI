
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_PATH = BASE_DIR / "liver_dataset" / "test.csv.xlsx"
MODEL_PATH = Path(__file__).resolve().parent / "liver_model.pkl"

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "SGPT",
    "SGOT",
    "Total_Proteins",
    "Albumin",
    "AG_Ratio",
]

# Read without treating the first patient as a header.
df = pd.read_excel(TEST_PATH, header=None)

df.columns = FEATURE_COLUMNS

for col in FEATURE_COLUMNS:
    if col != "Gender":
        df[col] = pd.to_numeric(df[col], errors="coerce")

df["Gender"] = df["Gender"].astype(object)
df["Gender"] = df["Gender"].where(df["Gender"].notna(), None)

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]

predictions = model.predict(df[FEATURE_COLUMNS])
probabilities = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]

df["Prediction"] = [
    "Liver patient pattern" if p == 1
    else "Non-liver patient pattern"
    for p in predictions
]

df["Model score (%)"] = (probabilities * 100).round(2)

print("Test records:", len(df))
print("\nPrediction distribution:")
print(df["Prediction"].value_counts())

print("\nFirst 10 predictions:")
print(df[["Prediction", "Model score (%)"]].head(10).to_string())

output_path = Path(__file__).resolve().parent / "test_predictions.xlsx"
df.to_excel(output_path, index=False)

print("\nPredictions saved to:", output_path)

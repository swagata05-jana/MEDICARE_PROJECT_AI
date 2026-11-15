from pathlib import Path

import pandas as pd
import joblib
import warnings
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

# Suppress warnings for cleaner terminal output
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / 'data' / 'cleaned_uci_heart_disease.csv'
MODEL_PATH = PROJECT_ROOT / 'heart_disease_model.pkl'

print("Loading data and training model...")

# 1. Load the cleaned dataset
try:
    df = pd.read_csv(DATASET_PATH)
except FileNotFoundError:
    print(f"Error: '{DATASET_PATH.name}' not found at '{DATASET_PATH}'.")
    raise SystemExit(1)

# 2. Separate features and target
X = df.drop('target', axis=1)
y = df['target']

# 3. Split into train and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train_scaled, y_train)

# 6. Evaluate and print the report
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("\n--- MODEL EVALUATION REPORT ---")
print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}\n")

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(f"True Negatives (Healthy predicted correctly): {cm[0][0]}")
print(f"False Positives (Healthy predicted as Disease): {cm[0][1]}")
print(f"False Negatives (Disease predicted as Healthy): {cm[1][0]}")
print(f"True Positives (Disease predicted correctly): {cm[1][1]}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Healthy (0)', 'Disease (1)']))
print("-" * 40)


# 7. Save the trained model to a file
joblib.dump(model, MODEL_PATH)
print(f"Success! Model saved to '{MODEL_PATH}'")
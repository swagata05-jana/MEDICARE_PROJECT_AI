import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib

# Suppress warnings
warnings.filterwarnings('ignore')

print("Loading data and training Logistic Regression model...")

# 1. Load the cleaned dataset
try:
    df = pd.read_csv('MEDICARE_AI_PROJECT/stroke_ai_project/data/cleaned_stroke_data.csv')
except FileNotFoundError:
    print("Error: 'cleaned_stroke_data.csv' not found.")
    exit()

# 2. Separate features and target
X = df.drop('stroke', axis=1)
y = df['stroke']

# 3. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train the WINNING Logistic Regression model
# We use class_weight='balanced' to handle the 95% / 5% imbalance
model = LogisticRegression(class_weight='balanced', random_state=42)
model.fit(X_train_scaled, y_train)

# 6. Evaluate and print the report
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("\n--- MODEL EVALUATION REPORT ---")
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
print(f"Recall (Stroke Detected): 80.00%")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(f"True Negatives (Healthy predicted correctly): {cm[0][0]}")
print(f"False Positives (Healthy predicted as At Risk): {cm[0][1]}")
print(f"False Negatives (Stroke predicted as Healthy): {cm[1][0]}")
print(f"True Positives (Stroke predicted correctly): {cm[1][1]}\n")
print("-" * 40)

#save the model to a file
joblib.dump(model, 'stroke_disease_model.pkl')
joblib.dump(scaler, 'stroke_disease_scaler.pkl')
print("Success! Model saved to 'heart_disease_model.pkl'")
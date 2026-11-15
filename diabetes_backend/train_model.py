
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATASET_PATH = PROJECT_ROOT / "diabetes_dataset" / "diabetes.csv"
MODEL_PATH = BASE_DIR / "diabetes_model.pkl"

# 1. Load dataset
columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

df = pd.read_csv(
    DATASET_PATH,
    names=columns
)

print("Dataset loaded:", df.shape)

# 2. Separate features and target
X = df.drop("Outcome", axis=1).copy()
y = df["Outcome"]

# 3. Convert medically invalid zero measurements to missing values
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

X[zero_columns] = X[zero_columns].replace(0, np.nan)

print("\nMissing values after preprocessing:")
print(X.isnull().sum())

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, columns[:-1])
])

# 6. Define models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
}

best_model = None
best_score = -1
best_name = ""

# 7. Train and evaluate models
for name, classifier in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print("Accuracy:", round(accuracy, 4))
    print("Balanced Accuracy:", round(balanced_accuracy, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Non-diabetic", "Diabetic"]
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc"
    )

    print("5-Fold CV ROC-AUC:", np.round(cv_scores, 4))
    print("Mean CV ROC-AUC:", round(cv_scores.mean(), 4))

    # Select model using cross-validation ROC-AUC
    if cv_scores.mean() > best_score:
        best_score = cv_scores.mean()
        best_model = pipeline
        best_name = name

# 8. Save the selected model
joblib.dump(best_model, MODEL_PATH)

print("\n" + "=" * 50)
print("Best model:", best_name)
print("Mean CV ROC-AUC:", round(best_score, 4))
print("Model saved successfully!")

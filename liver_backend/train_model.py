
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = (
    BASE_DIR
    / "liver_dataset"
    / "Liver Patient Dataset (LPD)_train.csv"
)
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

NUMERIC_FEATURES = [
    col for col in FEATURE_COLUMNS if col != "Gender"
]


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    # This CSV contains special Windows-encoded characters.
    df = pd.read_csv(DATASET_PATH, encoding="cp1252")

    # Normalize column names.
    df.columns = [
        str(col).replace("\xa0", " ").strip().lower()
        for col in df.columns
    ]

    column_mapping = {
        "age of the patient": "Age",
        "gender of the patient": "Gender",
        "total bilirubin": "Total_Bilirubin",
        "direct bilirubin": "Direct_Bilirubin",
        "alkphos alkaline phosphotase": "Alkaline_Phosphotase",
        "sgpt alamine aminotransferase": "SGPT",
        "sgot aspartate aminotransferase": "SGOT",
        "total protiens": "Total_Proteins",
        "alb albumin": "Albumin",
        "a/g ratio albumin and globulin ratio": "AG_Ratio",
        "result": "Result",
    }

    df = df.rename(columns=column_mapping)

    missing_columns = set(FEATURE_COLUMNS + ["Result"]) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}"
        )

    # Convert measurements to numeric values.
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Gender"] = df["Gender"].astype(object)
    df["Gender"] = df["Gender"].where(df["Gender"].notna(), None)
    df["Gender"] = df["Gender"].apply(
    lambda x: str(x).strip() if x is not None else None
    )

    # Remove rows without a valid target.
    df["Result"] = pd.to_numeric(df["Result"], errors="coerce")
    df = df.dropna(subset=["Result"])
    df = df[df["Result"].isin([1, 2])].copy()

    # Exact duplicate rows are removed before splitting.
    df = df.drop_duplicates().reset_index(drop=True)

    # Dataset labels: 1 = liver patient, 2 = non-liver patient.
    # Convert to binary: 1 = liver patient, 0 = non-liver patient.
    X = df[FEATURE_COLUMNS].copy()
    y = (df["Result"] == 1).astype(int)

    return X, y


def main():
    print("Loading liver disease dataset...")

    X, y = load_dataset()

    print(f"\nRecords after preprocessing: {len(X)}")
    print(f"Input features: {len(FEATURE_COLUMNS)}")

    print("\nClass distribution:")
    print("Liver patients:", int((y == 1).sum()))
    print("Non-liver patients:", int((y == 0).sum()))

    # Group identical feature rows together to reduce duplicate leakage.
    groups = pd.util.hash_pandas_object(
        X.astype("string").fillna("__MISSING__"),
        index=False
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]
    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    # Preprocessing for numeric and categorical columns.
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, ["Gender"]),
    ])

    # Classification model.
    classifier = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2,
        n_jobs=-1,
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    print("\nTraining model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n========== MODEL EVALUATION ==========")

    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions), 4)
    )

    print(
        "Balanced accuracy:",
        round(balanced_accuracy_score(y_test, predictions), 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_test, probabilities), 4)
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "Non-liver patient",
                "Liver patient",
            ],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    # Retrain the final model using all available training records.
    print("\nTraining final model on all available records...")
    model.fit(X, y)

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "positive_class": 1,
            "label_mapping": {
                0: "Non-liver patient",
                1: "Liver patient",
            },
        },
        MODEL_PATH,
    )

    print("\nModel saved successfully!")
    print("Location:", MODEL_PATH)


if __name__ == "__main__":
    main()

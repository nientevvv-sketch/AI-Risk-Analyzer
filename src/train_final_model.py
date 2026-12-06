
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "data.csv"
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results" / "final_model_92"

MODEL_PATH = MODEL_DIR / "risk_model_92_candidate.joblib"
REPORT_PATH = RESULTS_DIR / "evaluation.json"

TARGET = "Bankrupt?"

DROP_FEATURES = [
    " Net Income Flag",
    " Current Liability to Liability",
    " Current Liability to Equity",
]

RANDOM_STATE = 42
BETA = 2

N_ESTIMATORS = 200


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print(f"Loading dataset: {DATA_PATH}")
    print(f"File size: {DATA_PATH.stat().st_size / (1024 ** 2):.2f} MB")

    try:
        df = pd.read_csv(
            DATA_PATH,
            engine="python",
            low_memory=True,
        )
    except Exception as error:
        raise RuntimeError(
            f"Failed to read dataset: {error}"
        ) from error

    print(f"Loaded dataset shape: {df.shape}")

    if TARGET not in df.columns:
        raise ValueError(f"Target column not found: {TARGET}")

    df = df.replace([np.inf, -np.inf], np.nan)

    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    X = df.drop(columns=[TARGET])

    missing_drop_features = [
        feature
        for feature in DROP_FEATURES
        if feature not in X.columns
    ]

    if missing_drop_features:
        raise ValueError(
            f"Features to remove not found: {missing_drop_features}"
        )

    X = X.drop(columns=DROP_FEATURES)

    if X.isna().any().any():
        raise ValueError(
            "Missing values detected. Resolve them before training."
        )

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    if len(X) != 6819 or X.shape[1] != 92:
        raise ValueError(
            f"Unexpected dataset shape after cleaning: {X.shape}"
        )

    return X, y


def create_model():
    return Pipeline([
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=N_ESTIMATORS,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        )
    ])


def find_best_threshold(y_true, probabilities):
    thresholds = np.arange(0.05, 0.951, 0.01)

    best_threshold = 0.5
    best_f2 = -1

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        score = fbeta_score(
            y_true,
            predictions,
            beta=BETA,
            zero_division=0,
        )

        if score > best_f2:
            best_f2 = score
            best_threshold = float(threshold)

    return best_threshold, float(best_f2)


def evaluate_model(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "f2": float(
            fbeta_score(
                y_true,
                predictions,
                beta=BETA,
                zero_division=0,
            )
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()

    print("========== FINAL MODEL TRAINING ==========")
    print(f"Dataset: {X.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Bankrupt cases: {int(y.sum())}")
    print(f"Non-bankrupt cases: {int((y == 0).sum())}")

    # 60% train, 40% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Split temporary data equally: 20% validation, 20% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    print("\n========== DATA SPLIT ==========")
    print(f"Train: {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Test: {X_test.shape}")

    model = create_model()

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    # Select threshold using validation only
    val_probabilities = model.predict_proba(X_val)[:, 1]

    best_threshold, validation_f2 = find_best_threshold(
        y_val,
        val_probabilities,
    )

    print("\n========== VALIDATION ==========")
    print(f"Selected threshold: {best_threshold:.2f}")
    print(f"Validation F2: {validation_f2:.4f}")

    # Final holdout evaluation: do not tune using these results
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_metrics = evaluate_model(
        y_test,
        test_probabilities,
        best_threshold,
    )

    print("\n========== FINAL TEST RESULTS ==========")

    for key, value in test_metrics.items():
        if key == "confusion_matrix":
            print("Confusion matrix:")
            for matrix_key, matrix_value in value.items():
                print(f"  {matrix_key}: {matrix_value}")
        elif isinstance(value, float):
            print(f"{key}: {value:.4f}")

    # Save as a separate candidate. Do not overwrite the current model.
    dump(model, MODEL_PATH)

    report = {
        "model_name": "RandomForest_92",
        "target": TARGET,
        "positive_class": 1,
        "feature_count": int(X.shape[1]),
        "features": X.columns.tolist(),
        "dropped_features": DROP_FEATURES,
        "random_state": RANDOM_STATE,
        "split": {
            "train_rows": len(X_train),
            "validation_rows": len(X_val),
            "test_rows": len(X_test),
        },
        "model_parameters": {
            "n_estimators": N_ESTIMATORS,
            "class_weight": "balanced_subsample",
            "random_state": RANDOM_STATE,
        },
        "threshold_selection": {
            "method": "F2",
            "beta": BETA,
            "threshold": best_threshold,
            "validation_f2": validation_f2,
        },
        "test_metrics": test_metrics,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== SAVED ==========")
    print(f"Candidate model: {MODEL_PATH}")
    print(f"Evaluation report: {REPORT_PATH}")
    print("\nCurrent production model was not modified.")
    print("========== FINISHED ==========")


if __name__ == "__main__":
    main()


from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "data.csv"
RESULTS_DIR = ROOT_DIR / "results" / "bankruptcy_model_evaluation"

TARGET = "Bankrupt?"
POSITIVE_CLASS = 1
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_dataset():
    """Load and validate the bankruptcy dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig",
    )

    if TARGET not in data.columns:
        raise ValueError(
            f"Target column {TARGET!r} not found."
        )

    if data.empty:
        raise ValueError("Dataset is empty.")

    if data[TARGET].isna().any():
        raise ValueError(
            "Target column contains missing values."
        )

    X = data.drop(columns=[TARGET]).apply(
        pd.to_numeric,
        errors="raise",
    )

    X = X.replace([np.inf, -np.inf], np.nan)

    y = pd.to_numeric(
        data[TARGET],
        errors="raise",
    )

    classes = set(y.unique())

    if classes != {0, 1}:
        raise ValueError(
            f"Expected target classes {{0, 1}}, got {classes}."
        )

    if y.value_counts().min() < 2:
        raise ValueError(
            "Each target class must contain at least two observations."
        )

    if X.shape[1] == 0:
        raise ValueError("Dataset contains no features.")

    return X, y.astype(int)


def build_model():
    """Create the Random Forest pipeline."""

    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )


def main():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, y = load_dataset()

    print("Dataset loaded successfully.")
    print(f"Total observations: {len(X)}")
    print(f"Number of features: {X.shape[1]}")
    print("\nTarget distribution:")
    print(y.value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nData split:")
    print(f"Training observations: {len(X_train)}")
    print(f"Test observations: {len(X_test)}")

    model = build_model()

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    classifier = model.named_steps["classifier"]
    positive_class_index = list(
        classifier.classes_
    ).index(POSITIVE_CLASS)

    y_probability = model.predict_proba(X_test)[
        :, positive_class_index
    ]

    # All binary classification metrics use class 1
    # (bankruptcy) as the positive class.

    metrics = {
        "task": "Company Bankruptcy Prediction",
        "positive_class": POSITIVE_CLASS,
        "model": "Random Forest",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "total_observations": int(len(X)),
        "training_observations": int(len(X_train)),
        "test_observations": int(len(X_test)),
        "number_of_features": int(X.shape[1]),
        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, y_pred)
        ),
        "precision": float(
            precision_score(
                y_test,
                y_pred,
                pos_label=POSITIVE_CLASS,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                y_pred,
                pos_label=POSITIVE_CLASS,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_test,
                y_pred,
                pos_label=POSITIVE_CLASS,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, y_probability)
        ),
        "pr_auc": float(
            average_precision_score(
                y_test,
                y_probability,
            )
        ),
    }

    # Save metrics.
    metrics_path = RESULTS_DIR / "metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Save confusion matrix.
    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1],
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            "Actual non-bankrupt (0)",
            "Actual bankrupt (1)",
        ],
        columns=[
            "Predicted non-bankrupt (0)",
            "Predicted bankrupt (1)",
        ],
    )

    matrix_df.to_csv(
        RESULTS_DIR / "confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    # Save detailed classification report.
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Non-bankrupt (0)",
            "Bankrupt (1)",
        ],
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / "classification_report.csv",
        encoding="utf-8-sig",
    )

    # Save individual test predictions.
    predictions = pd.DataFrame(
        {
            "actual": y_test.to_numpy(),
            "predicted": y_pred,
            "bankruptcy_probability": y_probability,
        },
        index=y_test.index,
    )

    predictions.index.name = "original_row_index"

    predictions.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        encoding="utf-8-sig",
    )

    print("\nEvaluation results")
    print("-" * 40)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\nConfusion matrix:")
    print(matrix_df)

    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Non-bankrupt (0)",
            "Bankrupt (1)",
        ],
        zero_division=0,
    ))

    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

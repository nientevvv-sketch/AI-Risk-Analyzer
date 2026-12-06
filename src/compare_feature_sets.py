
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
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
RESULTS_DIR = ROOT_DIR / "results" / "feature_comparison"

TARGET = "Bankrupt?"
RANDOM_STATE = 42
THRESHOLD = 0.50

# Names are matched after removing surrounding whitespace.
CONSTANT_FEATURE = "Net Income Flag"

DUPLICATE_FEATURES = [
    "Current Liability to Liability",
    "Current Liability to Equity",
]


def resolve_column(columns, expected_name):
    """Find exactly one column, ignoring surrounding whitespace."""
    matches = [
        column
        for column in columns
        if column.strip() == expected_name.strip()
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one column matching {expected_name!r}, "
            f"found: {matches}"
        )

    return matches[0]


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    if TARGET not in data.columns:
        raise ValueError(f"Target column {TARGET!r} not found.")

    X = data.drop(columns=[TARGET]).apply(
        pd.to_numeric, errors="raise"
    )

    X = X.replace([np.inf, -np.inf], np.nan)

    y = pd.to_numeric(data[TARGET], errors="raise")

    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain classes 0 and 1.")

    return X, y.astype(int)


def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    ])


def evaluate_model(name, X_train, X_test, y_train, y_test):
    model = create_model()
    model.fit(X_train, y_train)

    classifier = model.named_steps["classifier"]
    positive_index = list(classifier.classes_).index(1)

    probabilities = model.predict_proba(X_test)[:, positive_index]
    predictions = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "model": name,
        "features": X_train.shape[1],
        "threshold": THRESHOLD,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()

    constant_column = resolve_column(
        X.columns, CONSTANT_FEATURE
    )

    duplicate_columns = [
        resolve_column(X.columns, name)
        for name in DUPLICATE_FEATURES
    ]

    columns_to_remove = [
        constant_column,
        *duplicate_columns,
    ]

    if len(set(columns_to_remove)) != 3:
        raise ValueError(
            "The three columns selected for removal are not unique."
        )

    X_cleaned = X.drop(columns=columns_to_remove)

    # Same 60/20/20 split for both experiments.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    X_clean_train = X_train.drop(columns=columns_to_remove)
    X_clean_test = X_test.drop(columns=columns_to_remove)

    print("========== FEATURE COMPARISON ==========")
    print("Dataset:", X.shape)
    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Test rows:", len(X_test))
    print("Bankrupt cases in test:", int(y_test.sum()))

    print("\nRemoved features:")
    for column in columns_to_remove:
        print(f"- {column!r}")

    print("\nBaseline features:", X_train.shape[1])
    print("Cleaned features:", X_clean_train.shape[1])

    baseline_results = evaluate_model(
        "Baseline",
        X_train,
        X_test,
        y_train,
        y_test,
    )

    cleaned_results = evaluate_model(
        "Cleaned",
        X_clean_train,
        X_clean_test,
        y_train,
        y_test,
    )

    results = pd.DataFrame([
        baseline_results,
        cleaned_results,
    ])

    results.to_csv(
        RESULTS_DIR / "feature_comparison.csv",
        index=False,
    )

    print("\n========== RESULTS ==========")
    print(results.to_string(index=False))

    print("\nResults saved to:")
    print(RESULTS_DIR)
    print("\n========== FINISHED ==========")


if __name__ == "__main__":
    main()

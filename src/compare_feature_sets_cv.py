
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold



ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "data.csv"
RESULTS_DIR = ROOT_DIR / "results" / "feature_comparison_cv"

TARGET = "Bankrupt?"
RANDOM_STATE = 42

N_SPLITS = 5
N_REPEATS = 3
THRESHOLD = 0.50

CONSTANT_FEATURE = "Net Income Flag"

DUPLICATE_FEATURES = [
    "Current Liability to Liability",
    "Current Liability to Equity",
]


def resolve_column(columns, expected_name):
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
        pd.to_numeric,
        errors="raise",
    )

    X = X.replace([np.inf, -np.inf], np.nan)

    y = pd.to_numeric(data[TARGET], errors="raise")

    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain exactly classes 0 and 1.")

    return X, y.astype(int)


def create_model():
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1
    )


def evaluate_fold(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    return {
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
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
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()

    constant_column = resolve_column(X.columns, CONSTANT_FEATURE)

    duplicate_columns = [
        resolve_column(X.columns, name)
        for name in DUPLICATE_FEATURES
    ]

    columns_to_remove = [
        constant_column,
        *duplicate_columns,
    ]

    if len(set(columns_to_remove)) != 3:
        raise ValueError("Expected exactly three unique columns to remove.")

    X_cleaned = X.drop(columns=columns_to_remove)

    feature_sets = {
        "Baseline_95": X,
        "Cleaned_92": X_cleaned,
    }

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )

    records = []

    print("========== REPEATED STRATIFIED CROSS-VALIDATION ==========")
    print("Dataset:", X.shape)
    print("Baseline features:", X.shape[1])
    print("Cleaned features:", X_cleaned.shape[1])
    print("Folds:", N_SPLITS)
    print("Repeats:", N_REPEATS)
    print("Total evaluations per model:", N_SPLITS * N_REPEATS)
    print("Threshold:", THRESHOLD)

    for split_number, (train_indices, test_indices) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]

        for model_name, feature_data in feature_sets.items():
            X_train = feature_data.iloc[train_indices]
            X_test = feature_data.iloc[test_indices]

            model = create_model()

            metrics = evaluate_fold(
                model,
                X_train,
                X_test,
                y_train,
                y_test,
            )

            records.append({
                "split": split_number,
                "model": model_name,
                **metrics,
            })

        if split_number % N_SPLITS == 0:
            print(
                f"Completed repeat "
                f"{split_number // N_SPLITS}/{N_REPEATS}"
            )

    results = pd.DataFrame(records)

    results.to_csv(
        RESULTS_DIR / "fold_results.csv",
        index=False,
    )

    metric_columns = [
        "roc_auc",
        "pr_auc",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
    ]

    summary_records = []

    for model_name, group in results.groupby("model"):
        row = {"model": model_name}

        for metric in metric_columns:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1)

        summary_records.append(row)

    summary = pd.DataFrame(summary_records)

    summary.to_csv(
        RESULTS_DIR / "summary.csv",
        index=False,
    )

    print("\n========== CROSS-VALIDATION SUMMARY ==========")
    print(summary.to_string(index=False, float_format="%.4f"))

    print("\n========== MEAN METRIC DIFFERENCE ==========")

    baseline = summary.set_index("model").loc["Baseline_95"]
    cleaned = summary.set_index("model").loc["Cleaned_92"]

    for metric in metric_columns:
        difference = (
            cleaned[f"{metric}_mean"]
            - baseline[f"{metric}_mean"]
        )

        print(f"{metric}: {difference:+.4f}")

    print("\nResults saved to:")
    print(RESULTS_DIR)
    print("\n========== FINISHED ==========")


if __name__ == "__main__":
    main()

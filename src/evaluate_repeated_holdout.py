
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "data.csv"
OUTPUT_DIR = ROOT_DIR / "results" / "repeated_holdout"

TARGET = "Bankrupt?"

DROP_FEATURES = [
    " Net Income Flag",
    " Current Liability to Liability",
    " Current Liability to Equity",
]

N_REPEATS = 10
BETA = 2

THRESHOLDS = np.arange(0.05, 0.951, 0.01)


def create_model():
    """Create a fresh model with the candidate's original parameters."""
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )


def select_threshold(y_true, probabilities):
    """Select threshold maximizing F2 on validation data."""
    best_threshold = 0.5
    best_f2 = -1.0

    for threshold in THRESHOLDS:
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


def evaluate_split(seed, X, y):
    """Train, tune and evaluate one stratified 60/20/20 split."""

    # First split: 60% train, 40% temporary.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=seed,
        stratify=y,
    )

    # Second split: 20% validation, 20% test.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=seed,
        stratify=y_temp,
    )

    model = create_model()
    model.fit(X_train, y_train)

    # Select threshold using validation only.
    val_probabilities = model.predict_proba(X_val)[:, 1]

    threshold, validation_f2 = select_threshold(
        y_val.to_numpy(),
        val_probabilities,
    )

    # Evaluate once on the held-out test split.
    test_probabilities = model.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy()

    predictions = (test_probabilities >= threshold).astype(int)

    return {
        "seed": seed,
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "test_rows": len(X_test),
        "test_positive_cases": int(y_true.sum()),
        "threshold": threshold,
        "validation_f2": validation_f2,
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "f2": fbeta_score(
            y_true, predictions, beta=BETA, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, test_probabilities),
        "pr_auc": average_precision_score(
            y_true, test_probabilities
        ),
        "baseline_pr_auc": float(y_true.mean()),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    print("Loading dataset...")

    df = pd.read_csv(
        DATA_PATH,
        engine="python",
        low_memory=True,
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, *DROP_FEATURES])

    if X.isna().any().any():
        raise ValueError(
            "Missing feature values detected. "
            "The candidate training pipeline must be checked."
        )

    print(f"Dataset: {X.shape}")
    print(f"Positive cases: {int(y.sum())}")
    print(f"Negative cases: {int((y == 0).sum())}")
    print(f"Repeats: {N_REPEATS}")

    results = []

    for iteration in range(N_REPEATS):
        seed = 100 + iteration

        print(
            f"\nRunning split {iteration + 1}/{N_REPEATS} "
            f"(seed={seed})..."
        )

        result = evaluate_split(seed, X, y)
        results.append(result)

        print(
            f"Threshold={result['threshold']:.2f} | "
            f"PR-AUC={result['pr_auc']:.4f} | "
            f"ROC-AUC={result['roc_auc']:.4f} | "
            f"Recall={result['recall']:.4f} | "
            f"Precision={result['precision']:.4f} | "
            f"F2={result['f2']:.4f}"
        )

    results_df = pd.DataFrame(results)

    metric_columns = [
        "threshold",
        "validation_f2",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "f2",
        "roc_auc",
        "pr_auc",
        "baseline_pr_auc",
    ]

    summary = {}

    for metric in metric_columns:
        values = results_df[metric]

        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "split_results.csv"
    json_path = OUTPUT_DIR / "summary.json"

    results_df.to_csv(csv_path, index=False)

    report = {
        "experiment": "Repeated Stratified Holdout Validation",
        "repeats": N_REPEATS,
        "split": {
            "train": 0.60,
            "validation": 0.20,
            "test": 0.20,
        },
        "model": {
            "type": "RandomForestClassifier",
            "n_estimators": 200,
            "class_weight": "balanced_subsample",
            "random_state": 42,
        },
        "threshold_selection": {
            "metric": "F2",
            "beta": BETA,
            "range": [0.05, 0.95],
            "step": 0.01,
        },
        "summary": summary,
        "limitations": [
            "Test sets from different repetitions can overlap.",
            "This experiment measures sensitivity to random splitting.",
            "It does not establish generalization to unseen companies.",
            "It does not replace temporal or company-level validation.",
        ],
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== REPEATED HOLDOUT SUMMARY ==========")

    print(
        f"{'Metric':<22}"
        f"{'Mean':>12}"
        f"{'Std':>12}"
        f"{'Min':>12}"
        f"{'Max':>12}"
    )

    for metric in metric_columns:
        item = summary[metric]

        print(
            f"{metric:<22}"
            f"{item['mean']:>12.4f}"
            f"{item['std']:>12.4f}"
            f"{item['min']:>12.4f}"
            f"{item['max']:>12.4f}"
        )

    print("\n========== FILES SAVED ==========")
    print(f"Individual splits: {csv_path}")
    print(f"Summary: {json_path}")

    print("\nExisting candidate model was not modified.")
    print("Production model was not modified.")
    print("========== FINISHED ==========")


if __name__ == "__main__":
    main()

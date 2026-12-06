
from pathlib import Path
import json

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
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "data.csv"
RESULTS_DIR = ROOT_DIR / "results" / "threshold_tuning"

TARGET = "Bankrupt?"
RANDOM_STATE = 42
BETA = 2


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' not found.")

    if data[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")

    X = data.drop(columns=[TARGET]).apply(
        pd.to_numeric, errors="raise"
    )
    X = X.replace([np.inf, -np.inf], np.nan)

    y = pd.to_numeric(data[TARGET], errors="raise")

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            f"Expected target classes {{0, 1}}, got {sorted(y.unique())}"
        )

    return X, y.astype(int)


def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )),
    ])


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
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
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()

    # First split: 60% train, 40% temporary data.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Second split: 20% validation, 20% test.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print("Dataset:", X.shape)
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    print("\nPositive class distribution:")
    print("Train:", int(y_train.sum()))
    print("Validation:", int(y_val.sum()))
    print("Test:", int(y_test.sum()))

    model = create_model()
    model.fit(X_train, y_train)

    # Select the positive-class probability.
    classifier = model.named_steps["classifier"]
    positive_class_index = list(classifier.classes_).index(1)

    val_probabilities = model.predict_proba(X_val)[
        :, positive_class_index
    ]

    # Evaluate candidate thresholds on validation data only.
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

    validation_results = [
        calculate_metrics(y_val, val_probabilities, threshold)
        for threshold in thresholds
    ]

    validation_df = pd.DataFrame(validation_results)

    validation_df = validation_df.sort_values(
        by=["f2", "precision", "threshold"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    validation_df.to_csv(
        RESULTS_DIR / "validation_thresholds.csv",
        index=False,
    )

    best_threshold = float(validation_df.iloc[0]["threshold"])

    print("\nBest threshold selected on validation data:")
    print(best_threshold)

    print("\nTop 10 validation thresholds:")
    print(
        validation_df.head(10).to_string(index=False)
    )

    # Evaluate the selected threshold on the untouched test data.
    test_probabilities = model.predict_proba(X_test)[
        :, positive_class_index
    ]

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        best_threshold,
    )

    test_metrics["roc_auc"] = roc_auc_score(
        y_test, test_probabilities
    )
    test_metrics["pr_auc"] = average_precision_score(
        y_test, test_probabilities
    )

    # Also calculate test metrics at the original 0.50 threshold.
    baseline_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        0.50,
    )

    print("\nTest results at selected threshold:")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}" if isinstance(
            value, (float, np.floating)
        ) else f"{metric}: {value}")

    print("\nTest results at threshold 0.50:")
    for metric, value in baseline_metrics.items():
        print(f"{metric}: {value:.4f}" if isinstance(
            value, (float, np.floating)
        ) else f"{metric}: {value}")

    # Save test results.
    with open(
        RESULTS_DIR / "test_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(test_metrics, file, indent=4)

    pd.DataFrame(
        [test_metrics, baseline_metrics],
        index=["selected_threshold", "threshold_0.50"],
    ).to_csv(RESULTS_DIR / "test_metrics_comparison.csv")

    predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Non-bankrupt", "Bankrupt"],
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / "classification_report.csv"
    )

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    ).to_csv(RESULTS_DIR / "confusion_matrix.csv")

    print("\nResults saved to:")
    print(RESULTS_DIR)


if __name__ == "__main__":
    main()

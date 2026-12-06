
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "data.csv"
MODEL_PATH = ROOT_DIR / "models" / "risk_model_92_candidate.joblib"
REPORT_PATH = ROOT_DIR / "results" / "final_model_92" / "evaluation.json"
OUTPUT_DIR = ROOT_DIR / "results" / "calibration"

TARGET = "Bankrupt?"

DROP_FEATURES = [
    " Net Income Flag",
    " Current Liability to Liability",
    " Current Liability to Equity",
]


def main():
    print("Loading evaluation report...")

    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        report = json.load(file)

    threshold = float(report["threshold_selection"]["threshold"])

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH, engine="python")
    df = df.replace([np.inf, -np.inf], np.nan)

    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, *DROP_FEATURES])

    # Reproduce the original 60/20/20 stratified split.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=42,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )

    print(f"Test rows: {len(X_test)}")
    print(f"Bankrupt cases in test: {int(y_test.sum())}")

    print("Loading candidate model...")
    model = joblib.load(MODEL_PATH)

    # Confirm feature order.
    classifier = model
    if hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier", model)

    model_features = getattr(classifier, "feature_names_in_", None)

    if model_features is not None:
        if list(model_features) != list(X_test.columns):
            raise ValueError("Feature mismatch between model and test data.")

    print("Calculating probabilities...")

    probabilities = model.predict_proba(X_test)

    classes = list(model.classes_)
    positive_index = classes.index(1)

    y_probability = probabilities[:, positive_index]
    y_true = y_test.to_numpy()

    # Overall probability metrics.
    brier = brier_score_loss(y_true, y_probability)
    logloss = log_loss(y_true, y_probability, labels=[0, 1])

    # Calibration curve.
    fraction_positive, mean_predicted = calibration_curve(
        y_true,
        y_probability,
        n_bins=10,
        strategy="quantile",
    )

    calibration_bins = []

    for index, (predicted, actual) in enumerate(
        zip(mean_predicted, fraction_positive),
        start=1,
    ):
        calibration_bins.append({
            "bin": index,
            "mean_predicted_probability": float(predicted),
            "actual_positive_rate": float(actual),
        })

    # Classification at the previously selected threshold.
    predictions = (y_probability >= threshold).astype(int)

    tp = int(((predictions == 1) & (y_true == 1)).sum())
    fp = int(((predictions == 1) & (y_true == 0)).sum())
    tn = int(((predictions == 0) & (y_true == 0)).sum())
    fn = int(((predictions == 0) & (y_true == 1)).sum())

    results = {
        "model": "risk_model_92_candidate",
        "test_rows": int(len(y_true)),
        "positive_cases": int(y_true.sum()),
        "positive_rate": float(y_true.mean()),
        "threshold": threshold,
        "brier_score": float(brier),
        "log_loss": float(logloss),
        "confusion_matrix": {
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        },
        "calibration_bins": calibration_bins,
        "interpretation": {
            "brier_score": (
                "Lower is better. A value of zero means perfect probability predictions."
            ),
            "calibration": (
                "Compare mean predicted probability with actual positive rate in each bin."
            ),
            "important_note": (
                "Calibration metrics were calculated on the held-out test set. "
                "No calibration transformation was fitted."
            ),
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "calibration_report.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\n========== CALIBRATION RESULTS ==========")
    print(f"Brier Score: {brier:.6f}")
    print(f"Log Loss: {logloss:.6f}")
    print(f"Threshold: {threshold:.4f}")

    print("\nCalibration bins:")
    for item in calibration_bins:
        print(
            f"Bin {item['bin']}: "
            f"predicted={item['mean_predicted_probability']:.4f}, "
            f"actual={item['actual_positive_rate']:.4f}"
        )

    print("\nConfusion matrix:")
    print(f"TN: {tn} | FP: {fp}")
    print(f"FN: {fn} | TP: {tp}")

    print(f"\nReport saved to: {output_path}")
    print("Candidate model was not modified.")
    print("Production model was not modified.")
    print("========== FINISHED ==========")


if __name__ == "__main__":
    main()

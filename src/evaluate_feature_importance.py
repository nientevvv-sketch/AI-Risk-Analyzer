
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "data.csv"
MODEL_PATH = ROOT_DIR / "models" / "risk_model_92_candidate.joblib"
REPORT_PATH = ROOT_DIR / "results" / "final_model_92" / "evaluation.json"
OUTPUT_DIR = ROOT_DIR / "results" / "feature_importance"

TARGET = "Bankrupt?"

DROP_FEATURES = [
    " Net Income Flag",
    " Current Liability to Liability",
    " Current Liability to Equity",
]

N_REPEATS = 10


def main():
    print("Loading evaluation report...")

    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        evaluation = json.load(file)

    threshold = float(evaluation["threshold_selection"]["threshold"])

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH, engine="python")
    df = df.replace([np.inf, -np.inf], np.nan)

    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, *DROP_FEATURES])

    # Reproduce the original stratified 60/20/20 split.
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
    print(f"Features: {X_test.shape[1]}")
    print(f"Bankrupt cases: {int(y_test.sum())}")

    print("\nLoading candidate model...")
    model = joblib.load(MODEL_PATH)

    # Verify feature order.
    classifier = model
    if hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier", model)

    model_features = getattr(classifier, "feature_names_in_", None)

    if model_features is not None:
        if list(model_features) != list(X_test.columns):
            raise ValueError("Feature mismatch between model and test data.")

    print("Calculating baseline metrics...")

    probabilities = model.predict_proba(X_test)
    positive_index = list(model.classes_).index(1)
    y_probability = probabilities[:, positive_index]

    baseline_pr_auc = average_precision_score(y_test, y_probability)
    baseline_roc_auc = roc_auc_score(y_test, y_probability)

    print(f"Baseline PR-AUC: {baseline_pr_auc:.6f}")
    print(f"Baseline ROC-AUC: {baseline_roc_auc:.6f}")

    print("\nRunning permutation importance...")
    print(f"Repeats per feature: {N_REPEATS}")
    print("Scoring metric: Average Precision (PR-AUC)")
    print("This may take a few minutes...")

    result = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        scoring="average_precision",
        n_repeats=N_REPEATS,
        random_state=42,
        n_jobs=1,
    )

    importance_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    importance_df = importance_df.sort_values(
        by="importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    importance_df.insert(
        0,
        "rank",
        np.arange(1, len(importance_df) + 1),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "permutation_importance.csv"
    importance_df.to_csv(csv_path, index=False)

    top_20 = importance_df.head(20)

    summary = {
        "model": "risk_model_92_candidate",
        "test_rows": int(len(X_test)),
        "features": int(X_test.shape[1]),
        "positive_cases": int(y_test.sum()),
        "threshold": threshold,
        "scoring_metric": "average_precision",
        "n_repeats": N_REPEATS,
        "baseline_pr_auc": float(baseline_pr_auc),
        "baseline_roc_auc": float(baseline_roc_auc),
        "top_20_features": [
            {
                "rank": int(row.rank),
                "feature": str(row.feature),
                "importance_mean": float(row.importance_mean),
                "importance_std": float(row.importance_std),
            }
            for row in top_20.itertuples(index=False)
        ],
        "interpretation": (
            "Importance measures the decrease in test PR-AUC after "
            "randomly permuting one feature. Higher positive values "
            "indicate greater predictive importance. Negative values "
            "do not prove that a feature is harmful."
        ),
    }

    json_path = OUTPUT_DIR / "importance_summary.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n========== TOP 20 FEATURES ==========")

    print(
        top_20[
            ["rank", "feature", "importance_mean", "importance_std"]
        ].to_string(index=False)
    )

    print("\n========== RESULTS ==========")
    print(f"Baseline PR-AUC: {baseline_pr_auc:.6f}")
    print(f"Baseline ROC-AUC: {baseline_roc_auc:.6f}")
    print(f"CSV saved: {csv_path}")
    print(f"Summary saved: {json_path}")

    print("\nCandidate model was not modified.")
    print("Production model was not modified.")
    print("========== FINISHED ==========")


if __name__ == "__main__":
    main()

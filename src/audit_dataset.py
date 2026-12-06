
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "data.csv"
RESULTS_DIR = ROOT_DIR / "results" / "data_audit"

TARGET = "Bankrupt?"
POSITIVE_CLASS = 1


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    if TARGET not in data.columns:
        raise ValueError(f"Target '{TARGET}' not found.")

    return data


def audit_dataset(data):
    X = data.drop(columns=[TARGET])
    y = pd.to_numeric(data[TARGET], errors="raise")

    numeric_X = X.apply(pd.to_numeric, errors="coerce")

    # Basic dataset information
    basic_info = {
        "rows": int(data.shape[0]),
        "columns_including_target": int(data.shape[1]),
        "features": int(X.shape[1]),
        "duplicate_rows": int(data.duplicated().sum()),
        "duplicate_column_names": int(
            data.columns.duplicated().sum()
        ),
        "missing_target_values": int(y.isna().sum()),
        "target_unique_values": [
            int(v) for v in sorted(y.dropna().unique())
        ],
    }

    # Target distribution
    target_distribution = (
        y.value_counts(dropna=False)
        .sort_index()
        .rename_axis("class")
        .reset_index(name="count")
    )

    target_distribution["percentage"] = (
        target_distribution["count"] / len(data) * 100
    )

    # Missing values
    missing_report = pd.DataFrame({
        "missing_count": X.isna().sum(),
        "missing_percentage": X.isna().mean() * 100,
    }).sort_values("missing_percentage", ascending=False)

    # Infinite values
    infinite_report = pd.DataFrame({
        "infinite_count": np.isinf(numeric_X).sum(),
    })

    # Constant features
    constant_features = [
        column
        for column in X.columns
        if X[column].nunique(dropna=False) <= 1
    ]

    # Duplicate feature columns
    duplicate_features = (
        X.columns[X.T.duplicated()].tolist()
    )

    # Feature data types and unique values
    feature_report = pd.DataFrame({
        "dtype": X.dtypes.astype(str),
        "unique_values": X.nunique(dropna=False),
        "missing_values": X.isna().sum(),
        "missing_percentage": X.isna().mean() * 100,
    })

    # Feature-target correlation
    correlation_data = numeric_X.copy()
    correlation_data[TARGET] = y

    correlations = (
        correlation_data.corr(numeric_only=True)[TARGET]
        .drop(TARGET)
        .sort_values(key=abs, ascending=False)
    )

    correlation_report = pd.DataFrame({
        "correlation_with_target": correlations,
        "absolute_correlation": correlations.abs(),
    })

    # Suspicious feature names
    suspicious_keywords = [
        "bankrupt",
        "bankruptcy",
        "target",
        "label",
        "outcome",
        "default",
        "status",
    ]

    suspicious_features = [
        column
        for column in X.columns
        if any(
            keyword in str(column).lower()
            for keyword in suspicious_keywords
        )
    ]

    # Check whether a feature exactly reproduces the target.
    target_copy_features = []

    for column in X.columns:
        values = numeric_X[column]

        if values.notna().all() and len(values) == len(y):
            if np.array_equal(
                values.to_numpy(),
                y.to_numpy()
            ):
                target_copy_features.append(column)

    # Potentially suspicious correlations.
    high_correlation_features = (
        correlation_report[
            correlation_report["absolute_correlation"] >= 0.95
        ]
    )

    return {
        "basic_info": basic_info,
        "target_distribution": target_distribution,
        "missing_report": missing_report,
        "infinite_report": infinite_report,
        "constant_features": constant_features,
        "duplicate_features": duplicate_features,
        "feature_report": feature_report,
        "correlation_report": correlation_report,
        "suspicious_features": suspicious_features,
        "target_copy_features": target_copy_features,
        "high_correlation_features": high_correlation_features,
    }


def save_reports(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        RESULTS_DIR / "basic_info.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results["basic_info"],
            file,
            ensure_ascii=False,
            indent=4,
        )

    results["target_distribution"].to_csv(
        RESULTS_DIR / "target_distribution.csv",
        index=False,
    )

    results["missing_report"].to_csv(
        RESULTS_DIR / "missing_values.csv",
    )

    results["infinite_report"].to_csv(
        RESULTS_DIR / "infinite_values.csv",
    )

    results["feature_report"].to_csv(
        RESULTS_DIR / "feature_report.csv",
    )

    results["correlation_report"].to_csv(
        RESULTS_DIR / "feature_target_correlations.csv",
    )

    results["high_correlation_features"].to_csv(
        RESULTS_DIR / "high_correlation_features.csv",
    )


def print_results(results):
    info = results["basic_info"]

    print("\n========== DATASET AUDIT ==========")

    for key, value in info.items():
        print(f"{key}: {value}")

    print("\n========== TARGET DISTRIBUTION ==========")
    print(results["target_distribution"].to_string(index=False))

    print("\n========== MISSING VALUES ==========")
    missing = results["missing_report"]
    print(missing[missing["missing_count"] > 0].to_string())

    print("\n========== INFINITE VALUES ==========")
    infinite = results["infinite_report"]
    print(infinite[infinite["infinite_count"] > 0].to_string())

    print("\n========== CONSTANT FEATURES ==========")
    print(results["constant_features"])

    print("\n========== DUPLICATE FEATURES ==========")
    print(results["duplicate_features"])

    print("\n========== SUSPICIOUS FEATURE NAMES ==========")
    print(results["suspicious_features"])

    print("\n========== FEATURES IDENTICAL TO TARGET ==========")
    print(results["target_copy_features"])

    print("\n========== TOP 15 FEATURE-TARGET CORRELATIONS ==========")
    print(results["correlation_report"].head(15).to_string())

    print("\n========== CORRELATION >= 0.95 ==========")
    print(results["high_correlation_features"].to_string())

    print("\n====================================")
    print("Audit reports saved to:")
    print(RESULTS_DIR)


def main():
    data = load_data()

    results = audit_dataset(data)

    save_reports(results)
    print_results(results)


if __name__ == "__main__":
    main()

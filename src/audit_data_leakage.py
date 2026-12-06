
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "data.csv"
OUTPUT_DIR = ROOT_DIR / "results" / "leakage_audit"
OUTPUT_PATH = OUTPUT_DIR / "data_leakage_audit.json"

TARGET = "Bankrupt?"

DROP_FEATURES = {
    " Net Income Flag",
    " Current Liability to Liability",
    " Current Liability to Equity",
}


def normalize(value):
    """Normalize numeric strings for exact comparisons."""
    try:
        number = float(value)
        if not np.isfinite(number):
            return str(number)
        return format(number, ".15g")
    except (ValueError, TypeError):
        return str(value).strip()


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    print("========== DATA LEAKAGE AUDIT ==========")
    print("Reading CSV with streaming...")

    row_count = 0
    target_counts = Counter()

    column_hashes = {}
    column_first_values = {}
    column_constant = {}
    column_target_equal = {}

    row_hashes = set()
    feature_hashes = {}
    feature_label_map = {}

    duplicate_full_rows = 0
    duplicate_feature_rows = 0
    conflicting_feature_labels = 0

    with open(DATA_PATH, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        columns = reader.fieldnames

        if not columns:
            raise ValueError("CSV has no header.")

        if TARGET not in columns:
            raise ValueError(f"Target column {TARGET!r} not found.")

        duplicate_column_names = [
            name for name, count in Counter(columns).items()
            if count > 1
        ]

        feature_columns = [
            name for name in columns
            if name != TARGET
        ]

        for name in columns:
            column_hashes[name] = hashlib.sha256()
            column_first_values[name] = None
            column_constant[name] = True
            column_target_equal[name] = True

        for row in reader:
            row_count += 1

            target = normalize(row[TARGET])
            target_counts[target] += 1

            normalized_row = [
                normalize(row[name])
                for name in columns
            ]

            # Full row duplicate detection.
            full_signature = tuple(normalized_row)

            if full_signature in row_hashes:
                duplicate_full_rows += 1
            else:
                row_hashes.add(full_signature)

            # Feature-only duplicate detection.
            feature_signature = tuple(
                normalize(row[name])
                for name in feature_columns
            )

            feature_digest = hashlib.sha256(
                "|".join(feature_signature).encode("utf-8")
            ).hexdigest()

            if feature_digest in feature_hashes:
                duplicate_feature_rows += 1

                if feature_hashes[feature_digest] != target:
                    conflicting_feature_labels += 1
            else:
                feature_hashes[feature_digest] = target

            # Column-level audit.
            for name in columns:
                value = normalize(row[name])

                column_hashes[name].update(
                    (value + "\n").encode("utf-8")
                )

                if column_first_values[name] is None:
                    column_first_values[name] = value
                elif column_first_values[name] != value:
                    column_constant[name] = False

                if name != TARGET and value != target:
                    column_target_equal[name] = False

    # Identify constant features.
    constant_features = [
        name for name in feature_columns
        if column_constant[name]
    ]

    # Identify features exactly equal to the target.
    target_copy_features = [
        name for name in feature_columns
        if column_target_equal[name]
    ]

    # Detect exact duplicate feature columns using their hashes.
    hash_to_columns = {}

    for name in feature_columns:
        digest = column_hashes[name].hexdigest()
        hash_to_columns.setdefault(digest, []).append(name)

    duplicate_feature_columns = [
        group for group in hash_to_columns.values()
        if len(group) > 1
    ]

    # Detect possible identifiers and temporal columns by name.
    identifier_keywords = [
        "id", "identifier", "company", "firm", "stock code"
    ]

    time_keywords = [
        "year", "date", "time", "period", "quarter"
    ]

    possible_identifiers = [
        name for name in columns
        if name != TARGET
        and any(word in name.lower() for word in identifier_keywords)
    ]

    possible_time_columns = [
        name for name in columns
        if name != TARGET
        and any(word in name.lower() for word in time_keywords)
    ]

    total = sum(target_counts.values())

    results = {
        "dataset": {
            "file": str(DATA_PATH),
            "rows": row_count,
            "columns": len(columns),
            "features": len(feature_columns),
        },
        "target_distribution": {
            key: {
                "count": count,
                "percentage": round(count / total * 100, 5),
            }
            for key, count in target_counts.items()
        },
        "duplicate_rows": duplicate_full_rows,
        "duplicate_feature_rows": duplicate_feature_rows,
        "duplicate_feature_rows_with_conflicting_labels":
            conflicting_feature_labels,
        "duplicate_column_names": duplicate_column_names,
        "constant_features": constant_features,
        "features_identical_to_target": target_copy_features,
        "exact_duplicate_feature_columns": duplicate_feature_columns,
        "possible_identifier_columns": possible_identifiers,
        "possible_time_columns": possible_time_columns,
        "removed_features": sorted(DROP_FEATURES),
        "limitations": [
            "This audit cannot establish absence of temporal leakage.",
            "The released dataset has no explicit company identifier or observation date.",
            "Company-level and chronological validation cannot be reconstructed "
            "from this file alone.",
            "Feature names and structural checks cannot prove that all features "
            "were available before the bankruptcy event."
        ],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\n========== AUDIT RESULTS ==========")
    print(f"Rows: {row_count}")
    print(f"Columns: {len(columns)}")
    print(f"Features: {len(feature_columns)}")
    print(f"Target distribution: {dict(target_counts)}")
    print(f"Duplicate full rows: {duplicate_full_rows}")
    print(f"Duplicate feature rows: {duplicate_feature_rows}")
    print(f"Conflicting duplicate labels: {conflicting_feature_labels}")
    print(f"Duplicate column names: {duplicate_column_names}")
    print(f"Constant features: {constant_features}")
    print(f"Features identical to target: {target_copy_features}")
    print(f"Exact duplicate feature columns: {duplicate_feature_columns}")
    print(f"Possible identifiers: {possible_identifiers}")
    print(f"Possible time columns: {possible_time_columns}")

    print(f"\nReport saved: {OUTPUT_PATH}")
    print("No model was trained or modified.")
    print("========== FINISHED ==========")


if __name__ == "__main__":
    main()

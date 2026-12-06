import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "data.csv"
MODEL_PATH = ROOT_DIR / "models" / "risk_model_92_candidate.joblib"
REPORT_PATH = ROOT_DIR / "results" / "final_model_92" / "evaluation.json"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata_92_candidate.json"

TARGET = "Bankrupt?"

DROP_FEATURES = [
    " Net Income Flag",
    " Current Liability to Liability",
    " Current Liability to Equity",
]

CHUNK_SIZE = 250


def main():
    for path in [DATA_PATH, MODEL_PATH, REPORT_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    # Load selected threshold from the existing evaluation report.
    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        report = json.load(file)

    threshold = float(report["threshold_selection"]["threshold"])

    # Read only the target column to reproduce the original split.
    target_df = pd.read_csv(
        DATA_PATH,
        usecols=[TARGET],
        engine="python",
    )

    y = target_df[TARGET].astype(int).to_numpy()
    row_indices = np.arange(len(y))

    train_indices, temp_indices = train_test_split(
        row_indices,
        test_size=0.40,
        random_state=42,
        stratify=y,
    )

    # Verify the candidate model's expected feature names.
    model = joblib.load(MODEL_PATH)

    classifier = model
    if hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier", model)

    model_features = getattr(classifier, "feature_names_in_", None)

    if model_features is None:
        raise ValueError("Cannot retrieve feature names from the candidate model.")

    feature_names = list(model_features)

    # Collect training values in small chunks.
    collected = {name: [] for name in feature_names}
    train_index_set = set(train_indices.tolist())

    print("Reading training features in chunks...")

    offset = 0

    for chunk in pd.read_csv(
        DATA_PATH,
        engine="python",
        chunksize=CHUNK_SIZE,
    ):
        chunk_indices = np.arange(offset, offset + len(chunk))
        offset += len(chunk)

        selected_mask = np.isin(chunk_indices, train_indices)

        if not selected_mask.any():
            continue

        selected = chunk.loc[selected_mask, feature_names]

        for name in feature_names:
            values = pd.to_numeric(
                selected[name],
                errors="coerce",
            ).to_numpy(dtype=np.float64)

            values = values[np.isfinite(values)]

            if len(values):
                collected[name].append(values)

        del chunk, selected

    if offset != len(y):
        raise ValueError(
            f"Row count mismatch: target has {len(y)}, features have {offset}"
        )

    # Build feature metadata.
    features = []

    for name in feature_names:
        parts = collected[name]

        if not parts:
            raise ValueError(f"No numeric values found for feature: {name}")

        values = np.concatenate(parts)

        minimum = float(np.min(values))
        maximum = float(np.max(values))
        default = float(np.median(values))

        if minimum == maximum:
            minimum -= 1
            maximum += 1

        features.append({
            "name": name,
            "label": name.strip().replace("_", " ").title(),
            "type": "number",
            "min": minimum,
            "max": maximum,
            "default": min(max(default, minimum), maximum),
            "step": 0.01,
        })

    metadata = {
        "task_name": "Company Bankruptcy Prediction",
        "positive_class": 1,
        "threshold": threshold,
        "features": features,
    }

    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("\n========== CANDIDATE METADATA CREATED ==========")
    print(f"Training rows: {len(train_indices)}")
    print(f"Features: {len(features)}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Metadata saved to: {METADATA_PATH}")
    print("Production model and metadata were not modified.")
    print("========== FINISHED ==========")


if __name__ == "__main__":
    main()
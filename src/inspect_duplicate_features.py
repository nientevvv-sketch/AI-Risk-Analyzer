
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "data.csv"

TARGET = "Bankrupt?"


def main():
    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    X = data.drop(columns=[TARGET])

    print("========== CONSTANT FEATURES ==========")

    for column in X.columns:
        if X[column].nunique(dropna=False) <= 1:
            print(f"\nFeature: {column}")
            print("Unique values:", X[column].unique())

    print("\n========== EXACT DUPLICATE FEATURE PAIRS ==========")

    found = False
    columns = list(X.columns)

    for i, column_a in enumerate(columns):
        for column_b in columns[i + 1:]:
            if X[column_a].equals(X[column_b]):
                print(f"{column_a} == {column_b}")
                found = True

    if not found:
        print("No duplicate feature pairs found.")

    print("\n========== FINISHED ==========")


if __name__ == "__main__":
    main()

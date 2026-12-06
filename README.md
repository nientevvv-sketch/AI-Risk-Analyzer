# AI Risk Analyzer

**Machine Learning · Financial Risk Analytics · Corporate Bankruptcy Screening**

AI Risk Analyzer is an experimental machine-learning project that explores how financial indicators can support preliminary screening for corporate bankruptcy risk. It combines data auditing, model evaluation, feature analysis, and a Streamlit prototype.

> **Disclaimer:** This is a research and educational prototype. It is not a credit rating, investment recommendation, regulated underwriting system, or substitute for professional financial analysis.

## Project status

The latest local research track (6 December 2026) uses a cleaned 92-feature dataset and a Random Forest candidate. Detailed results are documented in [Experimental Results](docs/EXPERIMENTAL_RESULTS.md).

**Important synchronization status:** the experiments and candidate model described in that report were completed in the local development workspace. The tracked GitHub training script and Streamlit application still contain an earlier 95-feature implementation and legacy paths. The 92-feature candidate model, matching metadata, and latest experiment scripts have not yet been fully synchronized to this repository. Consequently, the public app must not yet be described as running the latest candidate.

## Research dataset

- File: `data/data.csv`
- Rows: 6,819
- Original predictors: 95
- Target: `Bankrupt?`
- Positive class: `1` (bankrupt), 220 rows (3.23%)
- Negative class: `0` (not bankrupt), 6,599 rows (96.77%)

The dataset is strongly imbalanced. Accuracy alone is therefore insufficient; PR-AUC, recall, precision, F1/F2, and the confusion matrix are also reported.

The audit found one constant feature and two pairs of exact duplicate features. Removing the constant and duplicate columns produced a 92-feature research set. The repeated feature-set comparison did not establish a statistically convincing performance improvement; the 92-feature set was retained for data-quality and redundancy reasons.

## Latest experimental results

### Candidate holdout

A Random Forest with 200 trees and `class_weight="balanced_subsample"` was evaluated using a stratified 60/20/20 train/validation/test split (random state 42). The threshold was selected on validation data by F2, not on the test set.

| Metric | Test result |
|---|---:|
| ROC-AUC | 0.9620 |
| PR-AUC / Average Precision | 0.4661 |
| Recall | 77.27% |
| Precision | 27.64% |
| F1 | 0.4072 |
| F2 | 0.5686 |
| Balanced accuracy | 0.8527 |
| Threshold | 0.08 |

Test confusion matrix: TN 1,231 · FP 89 · FN 10 · TP 34.

### Repeated holdout robustness

Across 10 stratified holdout repeats (seeds 100–109):

| Metric | Mean ± standard deviation |
|---|---:|
| ROC-AUC | 0.9217 ± 0.0200 |
| PR-AUC | 0.3654 ± 0.0809 |
| Recall | 61.82% ± 11.38 percentage points |
| Precision | 29.96% ± 5.72 percentage points |
| F2 | 0.4981 ± 0.0583 |

The variation across splits is material. The single holdout result should not be interpreted as guaranteed or typical performance. Repeated random splits are internal validation on the same dataset, not external or temporal validation.

### Calibration and interpretation

Held-out Brier score: 0.022489. Log loss: 0.075950. These metrics do not establish reliable real-world calibration; the interface should describe the output as a **model risk score**, not a calibrated probability.

Permutation importance highlighted liquidity, leverage, and profitability-related indicators. Feature importance describes predictive association, not causation.

See [docs/EXPERIMENTAL_RESULTS.md](docs/EXPERIMENTAL_RESULTS.md) for the audit findings, full metrics, confusion matrix, repeated validation summary, calibration caveats, and limitations.

## Repository structure

```text
AI-Risk-Analyzer/
├── app/                  # Streamlit prototype (legacy tracked implementation)
├── data/                 # Bankruptcy dataset and separate financial-analysis workbooks
├── models/               # Existing model metadata / model utilities
├── notebooks/            # Exploratory notebooks
├── reports/              # Financial-analysis report
├── results/              # Experiment outputs
├── src/                  # Existing training scripts
├── docs/
│   └── EXPERIMENTAL_RESULTS.md
├── requirements.txt
└── README.md
```

The financial peer-analysis workbooks (WTW, Aon, Marsh McLennan, Arthur J. Gallagher, and Brown & Brown) are used for descriptive financial benchmarking. They are **not** the labeled training data for the bankruptcy classifier.

## Environment

Recommended: Python 3.11 or 3.12.

```bash
git clone https://github.com/nientevvv-sketch/AI-Risk-Analyzer.git
cd AI-Risk-Analyzer
python -m venv .venv
```

Windows CMD:

```cmd
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Linux / macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Current application note

The Streamlit prototype is present at `app/streamlit_app.py`. Before using it as a reproducible demo of the latest 92-feature candidate, the application model and metadata paths, training data path, and feature schema must be synchronized with the latest local implementation. This repository update intentionally documents that gap rather than claiming the current tracked app already runs the new candidate.

## Limitations and next steps

- Only 220 positive examples are available in the dataset.
- False positives remain numerous at the recall-oriented operating threshold.
- The supplied table has no explicit company identifiers or observation dates; unseen-company and temporal generalization cannot be established.
- Repeated holdout experiments are not a substitute for independent external validation.
- Probability calibration, threshold selection under real operational costs, data drift, and external validation require further work.

**Intended use:** preliminary analytical screening to help prioritize further investigation. It should never be used as an automatic bankruptcy determination.

## Contributors

- **Nassyrov Nikita** — Machine Learning Development, Data Science, Financial Risk Analytics
- **Dyussembek Bauyrzhan** — Financial Analysis, Excel Data Preparation, Industry Research

## License

See the repository's `License` file. Dataset and third-party data terms must also be respected.

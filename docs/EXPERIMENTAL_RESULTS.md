# AI Risk Analyzer — Experimental Results (6 December 2026)

## Scope

This report records the latest local experiments for the bankruptcy-risk research track. The dataset contains 6,819 observations and 95 original financial predictors. The target is `Bankrupt?` (1 = bankrupt, 0 = not bankrupt). There are 220 positive observations (3.2263%) and 6,599 negative observations (96.7737%).

The bankruptcy model is separate from the WTW / insurance-broker peer-analysis workbooks in this repository. Those workbooks were not used to train the bankruptcy classifier.

## Data audit and feature selection

The audit found no duplicate rows, missing target values, missing feature values, infinite values, or features identical to the target. It identified:
- One constant feature: ` Net Income Flag`.
- Two exact duplicate feature pairs:
  - ` Current Liabilities/Liability` and ` Current Liability to Liability`.
  - ` Current Liabilities/Equity` and ` Current Liability to Equity`.

One constant and two redundant columns were removed, leaving 92 predictors. Repeated stratified 5-fold CV with 3 repeats compared the original 95-feature set with the cleaned 92-feature set. Mean PR-AUC was 0.4193 ± 0.0524 for 95 features and 0.4263 ± 0.0482 for 92 features. Mean ROC-AUC was 0.9345 ± 0.0134 and 0.9352 ± 0.0113 respectively. Corrected resampled confidence intervals for the metric differences included zero. Therefore, the 92-feature set was retained for data-quality reasons, not because a statistically significant performance improvement was established.

## Candidate model and held-out test

A Random Forest candidate was trained on a stratified 60/20/20 train/validation/test split (random state 42), with 200 trees and `class_weight="balanced_subsample"`. The classification threshold was selected on validation data by maximizing F2 (beta = 2). The selected threshold was 0.08.

Held-out test results (1,364 observations, including 44 bankrupt cases):

| Metric | Result |
|---|---:|
| Accuracy | 0.9274 |
| Balanced accuracy | 0.8527 |
| Precision | 0.2764 |
| Recall | 0.7727 |
| F1 | 0.4072 |
| F2 | 0.5686 |
| ROC-AUC | 0.9620 |
| PR-AUC / Average Precision | 0.4661 |

Confusion matrix: TN = 1,231; FP = 89; FN = 10; TP = 34.

The high recall comes with a substantial false-positive burden. This is a screening-oriented operating point, not an automatic bankruptcy verdict.

## Repeated holdout robustness experiment

Ten independent stratified holdout experiments were run with seeds 100–109. Each repeat trained a fresh Random Forest and selected its threshold on that repeat's validation subset. Test-set summary:

| Metric | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Threshold | 0.1260 | 0.0467 | 0.0600 | 0.1900 |
| Validation F2 | 0.5759 | 0.0477 | 0.4856 | 0.6327 |
| Accuracy | 0.9370 | 0.0207 | 0.8893 | 0.9575 |
| Balanced accuracy | 0.7829 | 0.0491 | 0.7004 | 0.8545 |
| Precision | 0.2996 | 0.0572 | 0.1834 | 0.3793 |
| Recall | 0.6182 | 0.1138 | 0.4318 | 0.7727 |
| F1 | 0.3948 | 0.0496 | 0.2911 | 0.4706 |
| F2 | 0.4981 | 0.0583 | 0.4025 | 0.5970 |
| ROC-AUC | 0.9217 | 0.0200 | 0.8843 | 0.9519 |
| PR-AUC | 0.3654 | 0.0809 | 0.2678 | 0.5295 |

The baseline PR-AUC equals the positive-class prevalence (approximately 0.0323). Results vary materially across splits, particularly PR-AUC and recall. The single held-out test result should therefore not be presented as the model's guaranteed or typical performance. Repeated random splits are still internal validation on the same source dataset, not external or temporal validation.

## Calibration

On the candidate's held-out test set:
- Brier score: 0.022489.
- Log loss: 0.075950.

The observed calibration bins showed discrepancies, including underprediction in the highest-score bin. These values do not establish reliable real-world probability calibration. In user-facing language, the output should be described as a model risk score / estimated score, not a calibrated probability.

## Permutation feature importance

Permutation importance was evaluated on the held-out test set using average precision (PR-AUC), with 10 repeats. Leading predictors by mean decrease in average precision included:
1. Inventory / Working Capital — 0.0510
2. Quick Ratio — 0.0479
3. Total assets to GNP price — 0.0452
4. Borrowing dependency — 0.0434
5. Continuous interest rate (after tax) — 0.0306
6. Persistent EPS in the Last Four Seasons — 0.0272
7. Interest-bearing debt interest rate — 0.0250

These are predictive associations under this dataset and model, not causal effects. Correlated features can share or dilute permutation importance.

## Important repository synchronization note

The experiments above were run in the local development workspace. At the time this report was committed, the public repository's tracked training script and Streamlit application still reflected an earlier 95-feature setup and legacy file paths. The locally validated 92-feature candidate model, its matching metadata, and the newer experiment scripts have not yet been synchronized into the public repository. Do not assume the GitHub app currently runs this candidate model. The next code-sync step must update the app's model/metadata paths and training/data paths together, then test a clean installation before claiming the public repository reproduces these results.

## Limitations and next steps

- The dataset is strongly imbalanced (3.23% positive class).
- No company identifiers or observation dates are available in the supplied table, so unseen-company and temporal generalization could not be established.
- False positives remain numerous at the recall-oriented threshold.
- External validation on a separate dataset / later time period is needed.
- Threshold selection should eventually incorporate the relative operational costs of false positives and false negatives.
- Monitor data drift and re-evaluate calibration before any real-world deployment.

**Conclusion:** AI Risk Analyzer is an experimental decision-support prototype for preliminary screening. It is not a production-grade bankruptcy prediction service, credit rating, or regulated underwriting system.

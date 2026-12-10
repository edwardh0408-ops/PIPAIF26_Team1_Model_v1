# Model v2 against always offering 60-day terms

v2 asks for upfront payment when the chance of bad debt is above one third. Bad debt means insolvency or compulsory strike-off; voluntary strike-off is not bad debt. Against the same money assumptions as v1 (£9,000 unpaid invoices; £4,500 lost when a healthy customer walks away), that threshold is break-even.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Target | 4 classes of `final_outcome` | Binary bad debt |
| Family | One decision tree, depth 12 | Gradient-boosted trees (XGBoost, 500 trees of depth 2) |
| Features | Raw snapshot fields | 24 clearer signals from the same fields |
| Validation | Random row split | Company-grouped: a company is never on both sides |
| Decision | Upfront if predicted class ≠ active | Upfront if P(bad debt) ≥ 1/3 |

The XGBoost settings are 500 trees, depth 2, learning rate 0.02, subsample and column sample 0.8, min child weight 3, seed 0. Features are logs of age and filing counts, clipped lateness, overdue accounts, director and charge signals, sector flags, jurisdiction, and accounts type. Only columns the app database already has.

## Results

On the same 69 held-out companies (230 snapshots) used for v1's company check: baseline saving is £0 (always offer terms). v1 saves **£920** per customer; v2 saves **£1154**. v1 caught 44 of 87 bad debts and raised 41 false alarms; v2 caught 49 and raised 39.

Repeated company-grouped cross-validation (5 repeats × 5 folds, stratified on `final_outcome`) is the more reliable comparison. v1 saves **£800 ± 178** per customer; v2 saves **£1158 ± 74**. v2 recall is **68.7%**, precision **50.8%**, AUC **0.719**. About 46 companies are held out per fold; all 228 companies are evaluated over the repeats.

Accuracy on companies never seen: 64.3% in 25 grouped folds and 66.5% on v1's 69 held-out companies (baseline 63.6% / 62.2%, v1 62.5% / 63.5%) at the money-saving 1/3 threshold. At a plain 50% cut-off, accuracy is 70.8% (folds) and 67.8% (held-out 69).

## How often to retrain

Drift check by snapshot year, training only on earlier years:

| Year | Bad-debt rate | Frozen (≤2022-06-30) | Retrained | Retrained + recalibrated |
|---|---:|---:|---:|---:|
| 2023 | 41% | £1800 | £1800 | £1710 |
| 2024 | 25% | £34 | £504 | £604 |
| 2025 | 16% | £−794 | £38 | £151 |

A model frozen on 2021–22 stays useful into 2023, then weakens as the bad-debt rate falls. Retraining on all past years helps; shifting probabilities to the previous year's rate improves the saving further. Plan to retrain at least yearly, and recalibrate the threshold or scores when the rate of failure moves.

## Limits

The panel is still 747 snapshots of 228 companies. Sector is mostly restaurants. The money figures assume £9,000 loss and a 30% walk-away of £15k gross profit; different terms change the break-even threshold. v2 does not name the kind of failure, and it will still flag some healthy customers.

The fit is in `train_v2.py`. Numbers are in `outputs/v2_results.json`. The app loads `outputs/v2_model.json`.

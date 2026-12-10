# Model v2 against always offering 60-day terms

v2 asks for upfront payment when the chance of bad debt is above one third. Bad debt means insolvency or compulsory strike-off; voluntary strike-off is not bad debt. Against the same money assumptions as v1 (£9,000 unpaid invoices; £4,500 lost when a healthy customer walks away), that threshold is break-even.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Target | 4 classes of `final_outcome` | Binary bad debt |
| Family | One decision tree, depth 12 | Random forest, 100 trees, depth 4 |
| Features | Raw snapshot fields | 24 clearer signals from the same fields |
| Validation | Random row split | Company-grouped: a company is never on both sides |
| Decision | Upfront if predicted class ≠ active | Upfront if P(bad debt) ≥ 1/3 |

The forest settings are 100 trees, depth 4, at least 10 rows per leaf, seed 0. Features are logs of age and filing counts, clipped lateness, overdue accounts, director and charge signals, sector flags, jurisdiction, and accounts type. Only columns the app database already has.

## Results

On the same 69 held-out companies (230 snapshots) used for v1's company check: baseline saving is £0 (always offer terms). v1 saves **£920** per customer; v2 saves **£939**. v1 caught 44 of 87 bad debts and raised 41 false alarms; v2 caught 50 and raised 52.

Repeated company-grouped cross-validation (5 repeats × 5 folds, stratified on `final_outcome`) is the more reliable comparison. v1 saves **£800 ± 178** per customer; v2 saves **£1016 ± 54**. v2 recall is **78.5%**, precision **45.2%**, AUC **0.712**. About 46 companies are held out per fold; all 228 companies are evaluated over the repeats.

## How often to retrain

Drift check by snapshot year, training only on earlier years:

| Year | Bad-debt rate | Frozen (≤2022-06-30) | Retrained | Retrained + recalibrated |
|---|---:|---:|---:|---:|
| 2023 | 41% | £1530 | £1530 | £1500 |
| 2024 | 25% | £−302 | £0 | £235 |
| 2025 | 16% | £−1702 | £−529 | £265 |

A model frozen on 2021–22 stays useful into 2023, then loses money as the bad-debt rate falls. Retraining on all past years helps a little; shifting probabilities to the previous year's rate restores a positive saving. Plan to retrain at least yearly, and recalibrate the threshold or scores when the rate of failure moves.

## Limits

The panel is still 747 snapshots of 228 companies. Sector is mostly restaurants. The money figures assume £9,000 loss and a 30% walk-away of £15k gross profit; different terms change the break-even threshold. v2 does not name the kind of failure, and it will still flag some healthy customers.

The fit is in `train_v2.py`. Numbers are in `outputs/v2_results.json`. The app loads `outputs/v2_model.json`.

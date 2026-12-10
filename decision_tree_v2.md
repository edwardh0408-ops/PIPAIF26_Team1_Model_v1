# Model v2 against always offering 60-day terms

v2 asks for upfront payment when the chance of bad debt is above one third. Bad debt means insolvency or compulsory strike-off; voluntary strike-off is not bad debt. Against the same money assumptions as v1 (£9,000 unpaid invoices; £4,500 lost when a healthy customer walks away), that threshold is break-even.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Target | 4 classes of `final_outcome` | Binary bad debt |
| Family | One decision tree, depth 12 | Gradient-boosted trees (XGBoost, 500 trees of depth 3) |
| Features | Raw snapshot fields | 24 filing-behaviour signals + 9 figures from the filed accounts (PRD-10) |
| Validation | Random row split | Company-grouped: a company is never on both sides |
| Decision | Upfront if predicted class ≠ active | Upfront if P(bad debt) ≥ 1/3 |

The XGBoost settings are 500 trees, depth 3, learning rate 0.02, subsample and column sample 0.8, min child weight 3, seed 0. Features are logs of age and filing counts, clipped lateness, overdue accounts, director and charge signals, sector flags, jurisdiction, and accounts type.

**Accounts features (PRD-10).** From the iXBRL accounts filed at Companies House (756 of 853 accounts documents; 97 are PDF-only and skipped), we read net assets, current assets, net current assets, cash, employees and prior-year net assets. Each snapshot uses only the latest accounts **filed** on or before its date. Nine features: `has_financials`, signed-log net assets, negative net assets, signed-log net current assets, current ratio, signed-log cash, cash to current liabilities, change in net assets, and employees (capped at 50). 73.9% of snapshots have figures. The app reads them from the `company_accounts` table.

## Results

On the same 69 held-out companies (230 snapshots) used for v1's company check: baseline saving is £0 (always offer terms). v1 saves **£920** per customer; v2 saves **£1467**. v1 caught 44 of 87 bad debts and raised 41 false alarms; v2 caught 61 and raised 47.

Repeated company-grouped cross-validation (5 repeats × 5 folds, stratified on `final_outcome`) is the more reliable comparison. v1 saves **£800 ± 178** per customer; v2 saves **£1283 ± 108**. v2 recall is **68.6%**, precision **53.8%**, AUC **0.742**. About 46 companies are held out per fold; all 228 companies are evaluated over the repeats.

Accuracy on companies never seen: 67.1% in 25 grouped folds and 68.3% on v1's 69 held-out companies (baseline 63.6% / 62.2%, v1 62.5% / 63.5%) at the money-saving 1/3 threshold. At a plain 50% cut-off, accuracy is 71.8% (folds) and 66.5% (held-out 69).

**Effect of the accounts data** (same splits, same threshold, same money): without it, v2 scored 64.3% / 66.5% accuracy, AUC 0.719, and saved £1158 ± 74 (folds) / £1154 (held-out). Adding it raises fold accuracy by 2.8 points, AUC to 0.742, and saving by £125 per customer (folds) and £313 (held-out). Depth 3 was chosen over depth 2 by cross-validation on the 159 training companies only. Full comparison: `compare_accounts.py`, `outputs/accounts_comparison.json`.

## How often to retrain

Drift check by snapshot year, training only on earlier years:

| Year | Bad-debt rate | Frozen (≤2022-06-30) | Retrained | Retrained + recalibrated |
|---|---:|---:|---:|---:|
| 2023 | 41% | £2250 | £2250 | £2190 |
| 2024 | 25% | £537 | £1041 | £1310 |
| 2025 | 16% | £−681 | £492 | £756 |

A model frozen on 2021–22 stays useful into 2023, then weakens as the bad-debt rate falls. Retraining on all past years helps; shifting probabilities to the previous year's rate improves the saving further. Plan to retrain at least yearly, and recalibrate the threshold or scores when the rate of failure moves.

## Limits

The panel is still 747 snapshots of 228 companies. Sector is mostly restaurants. The money figures assume £9,000 loss and a 30% walk-away of £15k gross profit; different terms change the break-even threshold. v2 does not name the kind of failure, and it will still flag some healthy customers.

Accounts are fetched by `fetch_accounts.py` (run locally, not committed) and parsed by `parse_accounts.py` into `outputs/accounts_values.csv`. The fit is in `train_v2.py`. Numbers are in `outputs/v2_results.json`. The app loads `outputs/v2_model.json`.

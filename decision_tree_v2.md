# Model v2 against always offering 60-day terms

v2 asks for upfront payment when the chance of bad debt is above one third. Bad debt means insolvency or compulsory strike-off; voluntary strike-off is not bad debt. A missed bad debt is costed at £9,000. A false alarm is costed at £4,500, which is 30% of £15,000 gross profit, the assumed share of healthy customers who walk away when asked to pay upfront. That ratio is why the cutoff is 1/3.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Target | 4 classes of `final_outcome` | Binary bad debt |
| Family | One decision tree, depth 12 | Gradient-boosted trees (XGBoost, 500 trees of depth 3) |
| Features | Raw snapshot fields | 24 filing signals, 9 accounts figures, 12 point-in-time signals |
| Data | 747 snapshots, 228 companies | 28,638 snapshots, 8,978 companies (`data.zip` plus the local 10k zip) |
| Validation | Random row split | Company-grouped: a company is never on both sides |
| Decision | Upfront if predicted class ≠ active | Upfront if P(bad debt) ≥ 1/3 |

The XGBoost settings are 500 trees, depth 3, learning rate 0.02, subsample and column sample 0.8, min child weight 3, seed 0.

**Accounts features.** Each snapshot uses only the latest accounts filed on or before its date. Nine features: `has_financials`, signed-log net assets, negative net assets, signed-log net current assets, current ratio, signed-log cash, cash to current liabilities, change in net assets, and employees (capped at 50). Missing values are 0.

**Point-in-time features** (`extra_features.py`). Changes since the previous snapshot, changes between the last two accounts, insolvency or dissolution filings dated on or before the snapshot, directors already linked by that date to another company with such a filing, and a SIC failure rate fit on the training companies only. The current registered office is not used.

## Results

Repeated company-grouped cross-validation (5 repeats × 5 folds, stratified on `final_outcome`) scores every company as unseen:

| | Always offer terms | v1 | v2 |
|---|---:|---:|---:|
| Accuracy | 61.5% | 62.1% ± 0.3 | **61.8% ± 0.1** |
| Recall | 0% | 35.9% | **76.4%** |
| Precision | | 51.1% | **50.2%** |
| Saving per snapshot | £0 | £649 ± 17 | **£1,337 ± 7** |
| AUC | | | **0.714 ± 0.002** |

One out-of-fold pass, rows true and columns predicted (`not bad debt`, `bad debt`):

```
[[9274, 8332],
 [2601, 8431]]
```

Accuracy there is 61.8%. Recall is 8,431 / 11,032 = 76.4%. Precision is 8,431 / 16,763 = 50.3%.

On a fixed 30% company holdout (seed 42: 2,694 companies, 8,577 snapshots) v2 accuracy is 61.7% against a 61.2% baseline, recall 77.1%, precision 50.4%, AUC 0.710. It caught 2,565 bad debts, missed 760, and raised 2,529 false alarms. Cost falls from £29.9 million to £18.2 million, £1,365 per snapshot. Confusion matrix:

```
[[2723, 2529],
 [760,  2565]]
```

v1 on that same holdout saves £595 per snapshot and catches 33.9% of bad debts. v2's accuracy is not higher than "always offer terms" in a way that matters. The saving comes from the catches, because a miss costs twice a false alarm.

The accuracy-maximising cutoff on that holdout is about 0.45–0.50 (accuracy 67.2%, recall 41–53%) and saves less money. The one-in-three cutoff is the one to ship.

## How often to retrain

Drift check by snapshot year, training only on earlier years. Figures are saving per snapshot:

| Year | Bad-debt rate | Frozen (≤2022-06-30) | Retrained | Retrained + recalibrated |
|---|---:|---:|---:|---:|
| 2023 | 42% | £1,669 | £1,669 | £1,676 |
| 2024 | 36% | £1,028 | £1,134 | £1,197 |
| 2025 | 23% | £−394 | £140 | £300 |

A model frozen on 2021–22 is still useful in 2023 and weaker after that. Plan to retrain at least yearly, and recalibrate when the failure rate moves.

## Limits

The bad-debt rate in this panel is 38.5% because failures were over-sampled. Public filings separate companies only to an AUC of about 0.71. At the shipped cutoff the model flags about 59% of snapshots. The pound costs are assumptions: the saving remains positive until roughly 61% of healthy flagged customers walk away.

The fit is `train_v2.py` with `extra_features.py`. Numbers are in `outputs/v2_results.json`. The exported trees are `outputs/v2_model.json`. The app repo still runs the v1 tree and has to be updated before it serves this file.

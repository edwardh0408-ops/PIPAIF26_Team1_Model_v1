# RedFlag model (v2)

This repo trains the model behind **RedFlag**, a credit-risk tool for suppliers who sell to UK restaurants, cafés, pubs and takeaways. The app that serves it is [pipaF26_Team1](https://github.com/edwardh0408-ops/pipaF26_Team1).

## What it predicts

For a company on a given date, the **chance it ends in insolvency or compulsory strike-off** ("bad debt"). Voluntary strike-off is not bad debt. The app should ask for payment upfront when that chance is at least 1/3, the break-even point for the money assumptions (£9,000 lost on a failed customer vs. £4,500 of profit lost when a healthy customer walks away over upfront payment).

Accuracy at that cutoff is about the same as always offering 60-day terms, because a catch and a false alarm nearly cancel in the accuracy count. The model is used because a miss costs twice a false alarm, so catching bad debts saves money.

## Data

- **Source:** Companies House public records (company profile, filing history, officers, charges, gazette notices) and the iXBRL accounts companies file.
- **Sample:** `data.zip` (747 snapshots, 228 companies) plus the local `redflag-10k-data.zip` (not in git). After dropping duplicate snapshots, the fit uses **28,638 snapshots of 8,978 companies**. The bad-debt rate is 38.5%. Failures are over-sampled, so this is not a calibrated real-world rate.
- **`data.zip`** contains `data/training_panel.csv`, `data/cache/*.json`, and the original company extracts.
- **`redflag-10k-data.zip`** contains `training_panel.csv`, `cache/*.json`, and `outputs/accounts_values.csv` at the zip root. The training script reads it in place.
- **Accounts figures:** each snapshot uses only accounts **filed** on or before its date. The old parsed file `outputs/accounts_values.csv` is unioned with the accounts file inside the 10k zip.

## Features (45)

**Filing behaviour (24):** log of age, log of accounts filed, log of total filings, filings per year, no accounts yet, days since last accounts, accounts overdue, average and maximum days late (clipped), strike-off warnings, active directors, director resignations and appointments in the last 12 months, address changes, has a charge, charges outstanding, sector flags (licensed restaurant, takeaway, pub or bar, more than one SIC code), registered in Scotland or Northern Ireland, and last accounts type (micro-entity, dormant, full or small).

**From the filed accounts (9):** has financials, signed-log net assets, negative net assets, signed-log net current assets, current ratio, signed-log cash, cash to current liabilities, change in net assets, employees (capped at 50). Missing values are 0.

**Point in time (12),** from `extra_features.py`: change since the previous snapshot in lateness, strike-off warnings, directors and filings; snapshots so far; signed-log total assets less current liabilities; change in net assets, cash and employees between the last two accounts; insolvency or dissolution filings dated on or before the snapshot; count of directors who, by that date, already sat on another company with such a filing; and the SIC failure rate fit on the training companies only. The current registered office is not a feature, because failed companies are often moved to an insolvency practitioner afterwards.

The filing and accounts formulas are in `build_features()` in `train_v2.py`. The SIC rate map is stored on the exported model.

## Model

Gradient-boosted trees (XGBoost): 500 trees, depth 3, learning rate 0.02, subsample and column sample 0.8, min child weight 3, seed 0.

v1 (`train_decision_tree_v1.py`) was one decision tree of depth 12 predicting four outcome classes. It is kept for comparison.

## How we evaluated it

**Repeated company-grouped cross-validation:** 5 repeats × 5 folds (`StratifiedGroupKFold`), so a company is never in both training and test. All 8,978 companies are scored as unseen companies over the repeats. A fixed 30% company holdout (seed 42) holds out 2,694 companies and 8,577 snapshots.

| | Always offer 60-day terms | v1 tree | **v2** |
|---|---:|---:|---:|
| Accuracy (25 folds) | 61.5% | 62.1% | **61.8%** |
| Saving per snapshot vs. baseline | £0 | £649 ± 17 | **£1,337 ± 7** |
| Recall (bad debts caught) | 0% | 35.9% | **76.4%** |
| Precision | | 51.1% | **50.2%** |
| AUC | | | **0.714** |

On the 2,694 held-out companies, v2 caught 2,565 of 3,325 bad debts and raised 2,529 false alarms. Accuracy is 61.7% against a 61.2% baseline. AUC is 0.710. Cost falls from £29.9 million to £18.2 million, **£1,365 per snapshot**. Out-of-fold confusion matrix (rows are the truth, columns the prediction, not-bad-debt then bad-debt): `[[9274, 8332], [2601, 8431]]`.

Raising the cutoff to chase accuracy cuts recall and saves less money. The one-in-three cutoff is the cost optimum.

![v1 vs v2](outputs/v1_vs_v2.png)

Full numbers: `outputs/v2_results.json`, `outputs/v1_results.json`. Write-ups: `decision_tree_v1.md`, `decision_tree_v2.md`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train_decision_tree_v1.py   # v1 tree + outputs/v1_results.json
python train_v2.py                 # v2 + outputs/v2_results.json, outputs/v2_model.json, outputs/v1_vs_v2.png
```

`train_v2.py` needs both `data.zip` and `redflag-10k-data.zip` in the repo root. XGBoost needs `libomp` (`brew install libomp` on macOS).

## How the model gets into the app

`train_v2.py` exports `outputs/v2_model.json`: every tree as plain data, the 45 feature names, the SIC failure-rate map, the 1/3 threshold, a confident-decision band, the track record, and check rows. The app walks the trees in pure Python.

The app on `pipaF26_Team1` main still scores with the v1 tree in `tree_rules.py`. It does not load this file. Copying the JSON in is not enough: the app has to build all 45 features, including prior snapshots, accounts changes, filing dates, and director links, then look up `sic_failure_rate` from the map in the JSON. Until that is done, the app is still serving v1.

## Retraining

A drift check (train on earlier years, test on later ones) shows a frozen model stays useful for about a year, then weakens as the failure rate changes. **Retrain at least once a year**, or sooner when the share of failures moves, and re-check the 1/3 threshold.

## Limits

Failures are over-sampled, and the panel is mostly hospitality. The model does not say which kind of failure is coming. At the 1/3 cutoff it flags about 59% of snapshots, and about half of those flags are healthy companies. The £9,000 loss and the 30% walk-away of £15,000 gross profit are assumptions. Public filings do not separate the companies much further than this (AUC about 0.71).

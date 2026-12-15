# RedFlag model (v2)

This repo trains the model behind **RedFlag**, a credit-risk tool for suppliers who sell to UK restaurants, cafés, pubs and takeaways. The app that serves it is [pipaF26_Team1](https://github.com/edwardh0408-ops/pipaF26_Team1).

## What it predicts

For a company on a given date, the **chance it ends in insolvency or compulsory strike-off** within the outcome window ("bad debt"). Voluntary strike-off is not bad debt. The app asks for payment upfront when that chance is at least 1/3, the break-even point for our money assumptions (£9,000 lost on a failed customer vs. £4,500 of profit lost when a healthy customer walks away over upfront payment).

## Data

- **Source:** Companies House public records (company profile, filing history, officers, charges, gazette notices) and the iXBRL accounts companies file.
- **Sample:** 228 UK hospitality companies (mostly restaurants, SIC 561xx/563xx), 747 yearly snapshots. Failures are over-sampled, so the % is a relative ranking, not a calibrated real-world rate. Data pulled November 2025.
- **`data.zip`** contains:
  - `data/companies_200.csv` and `data/companies_200.sql`: company profiles
  - `data/raw_200.json`: the raw Companies House responses
  - `data/training_panel.csv`: one row per company per snapshot date, with the outcome
  - `data/cache/*.json`: per-company API responses used by the scraper
- **Accounts figures:** `parse_accounts.py` reads the iXBRL accounts into `outputs/accounts_values.csv` (756 of 853 documents; 97 are PDF-only and skipped). Each snapshot only uses accounts **filed** on or before its date, so nothing leaks from the future.

## Features (33)

**Filing behaviour (24):** log of age, log of accounts filed, log of total filings, filings per year, no accounts yet, days since last accounts, accounts overdue, average and maximum days late (clipped), strike-off warnings, active directors, director resignations and appointments in the last 12 months, address changes, has a charge, charges outstanding, sector flags (licensed restaurant, takeaway, pub or bar, more than one SIC code), registered in Scotland or Northern Ireland, and last accounts type (micro-entity, dormant, full or small).

**From the filed accounts (9):** has financials, signed-log net assets, negative net assets, signed-log net current assets, current ratio, signed-log cash, cash to current liabilities, change in net assets, employees (capped at 50). Missing values are 0.

The exact formulas are in `build_features()` in `train_v2.py`; the app's `model_v2.py` copies them line for line.

## Model

Gradient-boosted trees (XGBoost): 500 trees, depth 3, learning rate 0.02, subsample and column sample 0.8, min child weight 3, seed 0. Depth 3 was chosen over depth 2 by cross-validation on the training companies only (`compare_accounts.py`).

v1 (`train_decision_tree_v1.py`) was one decision tree of depth 12 predicting four outcome classes. It is kept for comparison.

## How we evaluated it

**Repeated company-grouped cross-validation:** 5 repeats × 5 folds (`StratifiedGroupKFold`), so a company is never in both training and test. All 228 companies are scored as unseen companies over the repeats. We also report a fixed split with 69 companies held out.

| | Always offer 60-day terms (baseline) | v1 tree | **v2** |
|---|---:|---:|---:|
| Accuracy on unseen companies (25 folds) | 63.6% | 62.5% | **67.1%** |
| Saving per customer vs. baseline | £0 | £800 ± 178 | **£1,283 ± 108** |
| Recall (bad debts caught) | 0% | | **68.6%** |
| Precision | | | **53.8%** |
| AUC | | | **0.742** |

On the 69 held-out companies, v2 caught 61 of 87 bad debts (v1: 44) and saved £1,467 per customer (v1: £920). Adding the accounts figures raised fold accuracy by 2.8 points and AUC from 0.719 to 0.742.

![v1 vs v2](outputs/v1_vs_v2.png)

Full numbers: `outputs/v2_results.json`, `outputs/v1_results.json`, `outputs/accounts_comparison.json`. Write-ups: `decision_tree_v1.md`, `decision_tree_v2.md`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train_decision_tree_v1.py   # v1 tree + outputs/v1_results.json
python train_v2.py                 # v2 + outputs/v2_results.json, outputs/v2_model.json, outputs/v1_vs_v2.png
python compare_accounts.py         # with vs. without accounts features, depth 2 vs 3
```

`data.zip` is read directly; no unzip needed.

## How the model gets into the app

`train_v2.py` exports `outputs/v2_model.json`: every tree as plain data, the feature list, band cut-offs, the average probability, the track record, and 10 check rows. Copy it into the app repo as `model_v2.json` **unchanged**. The app walks the trees in pure Python (no XGBoost needed) and its tests check that it reproduces the 10 check rows exactly.

## Retraining

A drift check (train on earlier years, test on later ones) shows a frozen model stays useful for about a year, then weakens as the failure rate changes. **Retrain at least once a year**, or sooner when the share of failures moves, and re-check the 1/3 threshold.

## Limits

228 companies is small, and mostly restaurants. Failures are over-sampled. The model doesn't say which kind of failure is coming, and it will still flag some healthy customers. The app adds business rules on top (for example "do not trade" with companies that are already dissolved); those never change the model's probability.

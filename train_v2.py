"""Model v2: binary bad-debt XGBoost with company-grouped validation.

v2 differs from v1 in four ways:
- Target: binary bad_debt (insolvency or compulsory strike-off)
- Family: gradient-boosted trees (XGBoost, 500 trees of depth 3) instead of one depth-12 tree.
- Features: engineered snapshot signals; company-grouped splits so a company is never on both sides
- Decision: ask for upfront payment when P(bad debt) > 1/3

PRD-10 adds 9 point-in-time features from the filed accounts (outputs/accounts_values.csv,
built by parse_accounts.py) and uses max_depth=3 (chosen by CV on the 159 training companies;
see compare_accounts.py). A snapshot uses only the most recent parsed accounts whose FILING
date is <= as_of_date. With slog(x) = sign(x) * log1p(|x|), CL = current_assets - net_current_assets:
- has_financials: 1 if that accounts row has net_assets or current_assets, else 0
- slog_net_assets: slog(net_assets); negative_net_assets: 1 if net_assets < 0
- slog_net_current_assets: slog(net_current_assets); slog_cash: slog(cash)
- current_ratio: current_assets / CL, only when CL > 0, clipped to [0, 10], else 0
- cash_to_current_liabilities: cash / CL, only when CL > 0, clipped to [0, 10], else 0
- net_assets_change: slog(net_assets) - slog(prior_net_assets) when both exist, else 0
- employees: min(employees, 50)
Missing values -> 0.

Twelve further point-in-time features are built in extra_features.py: year-to-year changes in lateness, warnings, directors and filings; changes between the last two accounts; insolvency or dissolution filings dated on or before the snapshot; directors already appointed to another company that had such a filing by that date; and the training companies' SIC failure rate. The current registered office is not used.

Training reads data.zip and the local redflag-10k-data.zip (gitignored). Exports outputs/v2_model.json: the fitted boosted trees as plain data, for the app.

Run: python train_v2.py
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from xgboost import XGBClassifier

from train_decision_tree_v1 import (
    CATEGORICAL,
    DATA_ZIP,
    NUMERIC,
    RANDOM_STATE,
    TEST_SIZE,
    load_frame,
    make_pipeline,
)

ROOT = Path(__file__).resolve().parent
NEW_DATA_ZIP = ROOT / "redflag-10k-data.zip"
OUT_DIR = ROOT / "outputs"
V1_RESULTS = OUT_DIR / "v1_results.json"
RESULTS_PATH = OUT_DIR / "v2_results.json"
MODEL_PATH = OUT_DIR / "v2_model.json"
CHART_PATH = OUT_DIR / "v1_vs_v2.png"

BAD_DEBT = {"insolvency", "compulsory_strike_off"}
LOSS_GBP = 9000.0
FALSE_ALARM_GBP = 0.30 * 15000.0
THRESHOLD = FALSE_ALARM_GBP / (LOSS_GBP + FALSE_ALARM_GBP)
XGB = dict(
    n_estimators=500,
    max_depth=2,
    learning_rate=0.02,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    random_state=0,
    n_jobs=1,
    verbosity=0,
)
XGB_V2A = {**XGB, "max_depth": 3}  # PRD-10 model (c)
ACCOUNTS_CSV = OUT_DIR / "accounts_values.csv"

FEATURES = [
    "log_age",
    "log_accounts_filings",
    "no_accounts_yet",
    "avg_days_late",
    "max_days_late",
    "days_since_accounts",
    "accounts_overdue",
    "directors_active",
    "director_resignations_12m",
    "director_appointments_12m",
    "address_changes",
    "strike_off_warnings",
    "has_charge",
    "charges_outstanding",
    "log_filings_total",
    "filings_per_year",
    "licensed_restaurant",
    "takeaway",
    "pub_or_bar",
    "multi_sic",
    "scotland_or_ni",
    "micro_entity",
    "dormant",
    "full_or_small",
]


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """Turn snapshot fields into model features. Mirrored line for line in the app."""
    days_since = d["days_since_last_accounts"].fillna(d["age_years"] * 365)
    out = pd.DataFrame(
        {
            "log_age": np.log1p(d["age_years"]),
            "log_accounts_filings": np.log1p(d["accounts_filings"]),
            "no_accounts_yet": (d["accounts_filings"] == 0).astype(float),
            "avg_days_late": d["avg_days_late_accounts"].fillna(0).clip(-200, 400) / 100,
            "max_days_late": d["max_days_late_accounts"].fillna(0).clip(-200, 600) / 100,
            "days_since_accounts": days_since.clip(0, 1500) / 365,
            "accounts_overdue": (days_since > 640).astype(float),
            "directors_active": d["directors_active"].clip(0, 5),
            "director_resignations_12m": d["director_resignations_12m"].clip(0, 3),
            "director_appointments_12m": d["director_appointments_12m"].clip(0, 3),
            "address_changes": d["address_changes"].clip(0, 5),
            "strike_off_warnings": d["strike_off_warnings"].clip(0, 5),
            "has_charge": (d["charges_created"] > 0).astype(float),
            "charges_outstanding": d["charges_outstanding"].clip(0, 5),
            "log_filings_total": np.log1p(d["filings_total"]),
            "filings_per_year": (
                d["filings_total"] / d["age_years"].clip(lower=0.5)
            ).clip(0, 15),
            "licensed_restaurant": (d["sic_1"] == "56101").astype(float),
            "takeaway": (d["sic_1"] == "56103").astype(float),
            "pub_or_bar": (d["sic_1"] == "56302").astype(float),
            "multi_sic": (d["n_sic_codes"] > 1).astype(float),
            "scotland_or_ni": (d["jurisdiction"] != "england-wales").astype(float),
            "micro_entity": (d["last_accounts_type"] == "micro-entity").astype(float),
            "dormant": (d["last_accounts_type"] == "dormant").astype(float),
            "full_or_small": d["last_accounts_type"]
            .isin(
                {
                    "total-exemption-full",
                    "total-exemption-small",
                    "unaudited-abridged",
                    "small",
                    "full",
                }
            )
            .astype(float),
        }
    )
    return out[FEATURES].astype(float)


ACCOUNT_FEATURES = [
    "has_financials",
    "slog_net_assets",
    "negative_net_assets",
    "slog_net_current_assets",
    "current_ratio",
    "slog_cash",
    "cash_to_current_liabilities",
    "net_assets_change",
    "employees",
]
FEATURES_V2A = FEATURES + ACCOUNT_FEATURES


def slog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def _present(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def account_row_features(r: dict | None) -> list[float]:
    """The 9 accounts features from one accounts row (None = no accounts filed yet)."""
    r = r or {}
    na, ca, nca = r.get("net_assets"), r.get("current_assets"), r.get("net_current_assets")
    cash, emp, prior = r.get("cash"), r.get("employees"), r.get("prior_net_assets")
    cl = (ca - nca) if (_present(ca) and _present(nca)) else None
    return [
        1.0 if (_present(na) or _present(ca)) else 0.0,
        slog(na) if _present(na) else 0.0,
        1.0 if _present(na) and na < 0 else 0.0,
        slog(nca) if _present(nca) else 0.0,
        min(max(ca / cl, 0.0), 10.0) if cl is not None and cl > 0 else 0.0,
        slog(cash) if _present(cash) else 0.0,
        min(max(cash / cl, 0.0), 10.0) if cl is not None and cl > 0 and _present(cash) else 0.0,
        slog(na) - slog(prior) if _present(na) and _present(prior) else 0.0,
        min(emp, 50.0) if _present(emp) else 0.0,
    ]


def build_account_features(frame: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """Point in time: latest accounts with filed_on <= as_of_date (never made_up_date)."""
    acc = accounts.copy()
    acc["company_number"] = acc["company_number"].astype(str)
    acc["filed_on"] = pd.to_datetime(acc["filed_on"])
    acc["made_up_date"] = pd.to_datetime(acc["made_up_date"], errors="coerce")
    acc = acc.sort_values(["company_number", "filed_on", "made_up_date"])
    value_cols = [c for c in acc.columns
                  if c not in ("company_number", "transaction_id", "filed_on", "made_up_date")]
    by_company = {c: g for c, g in acc.groupby("company_number")}
    rows = []
    for company, as_of in zip(frame["company_number"].astype(str), pd.to_datetime(frame["as_of_date"])):
        g = by_company.get(company)
        chosen = None
        if g is not None:
            avail = g[g["filed_on"] <= as_of]
            if len(avail):
                last = avail.iloc[-1]
                chosen = {k: (None if pd.isna(last[k]) else float(last[k])) for k in value_cols}
        rows.append(account_row_features(chosen))
    return pd.DataFrame(rows, columns=ACCOUNT_FEATURES, index=frame.index)


def load_accounts() -> pd.DataFrame:
    """Old parsed accounts plus the accounts shipped in the 10k zip.

    Rows that appear in both files are identical. Keep one copy.
    """
    old = pd.read_csv(ACCOUNTS_CSV, dtype={"company_number": str, "transaction_id": str})
    with zipfile.ZipFile(NEW_DATA_ZIP) as archive:
        new = pd.read_csv(
            archive.open("outputs/accounts_values.csv"),
            dtype={"company_number": str, "transaction_id": str},
        )
    accounts = pd.concat([new, old], ignore_index=True)
    return accounts.drop_duplicates(["company_number", "transaction_id"], keep="first")


def load_combined_frame() -> pd.DataFrame:
    """Snapshots from data.zip and redflag-10k-data.zip.

    89 snapshots are in both files with the same values. Keep the 10k copy.
    The 201 companies that exist only in data.zip stay in the fit.
    """
    new = load_frame(
        NEW_DATA_ZIP, panel_name="training_panel.csv", cache_prefix="cache/"
    )
    old = load_frame(DATA_ZIP)
    frame = pd.concat([new, old], ignore_index=True)
    frame = frame.drop_duplicates(["company_number", "as_of_date"], keep="first")
    return frame.reset_index(drop=True)


def add_account_features(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([frame, build_account_features(frame, load_accounts())], axis=1)


def decision_confusion(bad, flag) -> dict:
    """Confusion matrix at the upfront-payment threshold. Rows are the truth."""
    bad = np.asarray(bad).astype(int)
    flag = np.asarray(flag).astype(int)
    matrix = confusion_matrix(bad, flag, labels=[0, 1])
    return {
        "threshold": THRESHOLD,
        "labels": ["not_bad_debt", "bad_debt"],
        "rows_are": "true class",
        "columns_are": "predicted class",
        "matrix": matrix.tolist(),
        "accuracy": float(accuracy_score(bad, flag)),
    }


def build_features_v2a(d: pd.DataFrame) -> pd.DataFrame:
    """The 24 filing features followed by the 9 accounts features (FEATURES_V2A order)."""
    return pd.concat([build_features(d), d[ACCOUNT_FEATURES].astype(float)], axis=1)[FEATURES_V2A]


def build_features_v2b(d: pd.DataFrame) -> pd.DataFrame:
    """v2 features plus point-in-time history, peer, and SIC-rate features."""
    from extra_features import EXTRA_FEATURES

    base = build_features_v2a(d)
    return pd.concat([base, d[EXTRA_FEATURES].astype(float)], axis=1)


def money(bad, flag) -> dict:
    bad = np.asarray(bad).astype(bool)
    flag = np.asarray(flag).astype(bool)
    customers = int(len(bad))
    bad_debts = int(bad.sum())
    caught = int((bad & flag).sum())
    missed = int((bad & ~flag).sum())
    false_alarms = int((~bad & flag).sum())
    cost_gbp = float(missed * LOSS_GBP + false_alarms * FALSE_ALARM_GBP)
    baseline_cost_gbp = float(bad_debts * LOSS_GBP)
    return {
        "customers": customers,
        "bad_debts": bad_debts,
        "caught": caught,
        "missed": missed,
        "false_alarms": false_alarms,
        "flagged_share": float(flag.mean()) if customers else 0.0,
        "precision": float(caught / max(caught + false_alarms, 1)),
        "recall": float(caught / max(bad_debts, 1)),
        "accuracy": float(np.mean(bad == flag)) if customers else 0.0,
        "cost_gbp": cost_gbp,
        "baseline_cost_gbp": baseline_cost_gbp,
        "saving_per_customer_gbp": float(
            (baseline_cost_gbp - cost_gbp) / customers if customers else 0.0
        ),
    }


def fit_v1(train: pd.DataFrame):
    best_params = json.loads(V1_RESULTS.read_text())["optimization"]["best_params"]
    model = make_pipeline()
    model.set_params(**{f"tree__{key}": value for key, value in best_params.items()})
    model.fit(train[NUMERIC + CATEGORICAL], train["final_outcome"])
    return model


def v1_flags(model, rows: pd.DataFrame) -> np.ndarray:
    return model.predict(rows[NUMERIC + CATEGORICAL]) != "active"


class BadDebtModel:
    """XGBoost plus a SIC failure rate fit on the training companies only."""

    def fit(self, train: pd.DataFrame) -> "BadDebtModel":
        from extra_features import assign_sic_rate, sic_failure_map

        self.sic_rate, self.sic_default = sic_failure_map(train)
        train = assign_sic_rate(train, self.sic_rate, self.sic_default)
        self.booster = XGBClassifier(**XGB_V2A).fit(
            build_features_v2b(train), train["bad_debt"]
        )
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        from extra_features import assign_sic_rate

        rows = assign_sic_rate(rows, self.sic_rate, self.sic_default)
        return self.booster.predict_proba(build_features_v2b(rows))[:, 1]


def fit_v2(train: pd.DataFrame) -> BadDebtModel:
    return BadDebtModel().fit(train)


def v2_proba(model: BadDebtModel, rows: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(rows)


def v2_flags(model: BadDebtModel, rows: pd.DataFrame) -> np.ndarray:
    return v2_proba(model, rows) >= THRESHOLD


def mean_sd(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "sd": float(np.std(arr))}


def held_out_69(frame: pd.DataFrame) -> dict:
    companies = frame.groupby("company_number", as_index=False)["final_outcome"].first()
    train_c, test_c = train_test_split(
        companies["company_number"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=companies["final_outcome"],
    )
    train = frame[frame["company_number"].isin(set(train_c))]
    test = frame[frame["company_number"].isin(set(test_c))]
    bad = test["bad_debt"].to_numpy()

    v1 = fit_v1(train)
    v2 = fit_v2(train)
    flag_v1 = v1_flags(v1, test)
    proba_v2 = v2_proba(v2, test)
    flag_v2 = proba_v2 >= THRESHOLD
    flag_base = np.zeros(len(test), dtype=bool)

    return {
        "train_companies": int(pd.Series(train_c).nunique()),
        "test_companies": int(pd.Series(test_c).nunique()),
        "test_snapshots": int(len(test)),
        "baseline": money(bad, flag_base),
        "v1": money(bad, flag_v1),
        "v2": money(bad, flag_v2),
        "v2_auc": float(roc_auc_score(bad, proba_v2)),
        "v2_confusion": decision_confusion(bad, flag_v2),
    }


def repeated_grouped_cv(frame: pd.DataFrame) -> dict:
    y = frame["final_outcome"]
    groups = frame["company_number"]
    bad_all = frame["bad_debt"].to_numpy()

    metrics = [
        "caught",
        "missed",
        "false_alarms",
        "flagged_share",
        "precision",
        "recall",
        "accuracy",
        "saving_per_customer_gbp",
    ]
    base_runs: list[dict] = []
    v1_runs: list[dict] = []
    v2_runs: list[dict] = []
    auc_runs: list[float] = []
    oof_confusion = None
    oof_proba = None

    for repeat in range(5):
        sgkf = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=100 + repeat
        )
        flag_v1 = np.zeros(len(frame), dtype=bool)
        proba_v2 = np.zeros(len(frame), dtype=float)
        for train_idx, test_idx in sgkf.split(frame, y, groups):
            train = frame.iloc[train_idx]
            test = frame.iloc[test_idx]
            model_v1 = fit_v1(train)
            model_v2 = fit_v2(train)
            flag_v1[test_idx] = v1_flags(model_v1, test)
            proba_v2[test_idx] = v2_proba(model_v2, test)

        flag_v2 = proba_v2 >= THRESHOLD
        flag_base = np.zeros(len(frame), dtype=bool)
        base_runs.append(money(bad_all, flag_base))
        v1_runs.append(money(bad_all, flag_v1))
        v2_runs.append(money(bad_all, flag_v2))
        auc_runs.append(float(roc_auc_score(bad_all, proba_v2)))
        if repeat == 0:
            oof_confusion = decision_confusion(bad_all, flag_v2)
            oof_proba = proba_v2.copy()

    def summarise(runs: list[dict]) -> dict:
        return {metric: mean_sd([run[metric] for run in runs]) for metric in metrics}

    return {
        "design": (
            "5 repeats × StratifiedGroupKFold(n_splits=5), company-grouped, "
            "stratified on final_outcome"
        ),
        "baseline": summarise(base_runs),
        "v1": summarise(v1_runs),
        "v2": summarise(v2_runs),
        "v2_auc": mean_sd(auc_runs),
        "v2_oof_confusion_repeat_0": oof_confusion,
        "v2_oof_proba_repeat_0": oof_proba,
    }


def confident_band(y, proba) -> dict:
    """Widest rule that stays near 80% accuracy when the score is sure."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    best = None
    for low in np.round(np.arange(0.10, 0.36, 0.05), 2):
        for high in np.round(np.arange(0.55, 0.86, 0.05), 2):
            decide = (proba <= low) | (proba >= high)
            coverage = float(decide.mean())
            if coverage < 0.10:
                continue
            pred = (proba[decide] >= high).astype(int)
            truth = y[decide]
            accuracy = float(np.mean(pred == truth))
            caught = int(((pred == 1) & (truth == 1)).sum())
            missed = int(((pred == 0) & (truth == 1)).sum())
            false_alarms = int(((pred == 1) & (truth == 0)).sum())
            recall = caught / max(caught + missed, 1)
            precision = caught / max(caught + false_alarms, 1)
            if accuracy < 0.80 or recall < 0.60:
                continue
            row = (coverage, accuracy, float(low), float(high), precision, recall)
            if best is None or row > best:
                best = row
    if best is None:
        return {}
    coverage, accuracy, low, high, precision, recall = best
    return {
        "predict_not_bad_debt_when_below": low,
        "predict_bad_debt_when_at_least": high,
        "otherwise": "do not auto-decide",
        "coverage": coverage,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
    }


def recalibrate(p: np.ndarray, pi_train: float, pi_new: float) -> np.ndarray:
    a = p * pi_new / pi_train
    b = (1.0 - p) * (1.0 - pi_new) / (1.0 - pi_train)
    return a / (a + b)


def drift_check(frame: pd.DataFrame) -> list[dict]:
    frozen_train = frame[frame["as_of_date"] <= "2022-06-30"]
    frozen_model = fit_v2(frozen_train)
    years = ["2023", "2024", "2025"]
    rows = []
    for year in years:
        test = frame[frame["as_of_date"].str.startswith(year)]
        past = frame[frame["as_of_date"] < f"{year}-01-01"]
        bad = test["bad_debt"].to_numpy()

        frozen_p = v2_proba(frozen_model, test)
        retrained = fit_v2(past)
        retrained_p = v2_proba(retrained, test)

        prev_year = str(int(year) - 1)
        pi_train = float(past["bad_debt"].mean())
        pi_new = float(
            frame.loc[frame["as_of_date"].str.startswith(prev_year), "bad_debt"].mean()
        )
        recal_p = recalibrate(retrained_p, pi_train, pi_new)

        rows.append(
            {
                "year": year,
                "bad_debt_rate": float(bad.mean()),
                "frozen_2021_22_saving_per_customer_gbp": money(
                    bad, frozen_p >= THRESHOLD
                )["saving_per_customer_gbp"],
                "retrained_saving_per_customer_gbp": money(
                    bad, retrained_p >= THRESHOLD
                )["saving_per_customer_gbp"],
                "retrained_recalibrated_saving_per_customer_gbp": money(
                    bad, recal_p >= THRESHOLD
                )["saving_per_customer_gbp"],
            }
        )
    return rows


def draw_chart(held_out: dict, cv: dict, path: Path) -> None:
    labels = ["Always offer 60-day terms", "v1 tree", "v2 XGBoost"]
    held = [
        held_out["baseline"]["saving_per_customer_gbp"],
        held_out["v1"]["saving_per_customer_gbp"],
        held_out["v2"]["saving_per_customer_gbp"],
    ]
    cv_mean = [
        cv["baseline"]["saving_per_customer_gbp"]["mean"],
        cv["v1"]["saving_per_customer_gbp"]["mean"],
        cv["v2"]["saving_per_customer_gbp"]["mean"],
    ]
    cv_sd = [
        cv["baseline"]["saving_per_customer_gbp"]["sd"],
        cv["v1"]["saving_per_customer_gbp"]["sd"],
        cv["v2"]["saving_per_customer_gbp"]["sd"],
    ]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars_held = ax.bar(
        x - width / 2,
        held,
        width,
        color="#9aa0a6",
        label=f"Held-out {held_out['test_companies']} companies",
    )
    bars_cv = ax.bar(
        x + width / 2,
        cv_mean,
        width,
        yerr=cv_sd,
        color="#b42318",
        label="Repeated grouped CV (mean ± SD)",
        capsize=3,
    )
    for bar, value in zip(bars_held, held):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (12 if value >= 0 else -40),
            f"£{value:.0f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8,
        )
    for bar, value in zip(bars_cv, cv_mean):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (12 if value >= 0 else -40),
            f"£{value:.0f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Saving per customer vs always offering terms (GBP)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def export_model(
    model: BadDebtModel, frame: pd.DataFrame, path: Path, cv: dict, band: dict | None = None
) -> None:
    """Write the boosted trees as plain arrays for the app.

    Each tree: feature index per node (-1 = leaf), threshold, left, right, and value.
    A company goes LEFT when its feature value (as a 32-bit float) is < threshold.
    Leaf value = that tree's score (log-odds). Inner-node value = the hessian-weighted
    average of its children, so the app can credit each split to its feature.
    Probability = sigmoid(base_margin + sum of the leaf values reached).
    """
    booster = model.booster.get_booster()
    raw = json.loads(booster.save_raw("json").decode())
    base_score = float(raw["learner"]["learner_model_param"]["base_score"].strip("[]"))
    base_margin = float(np.log(base_score / (1 - base_score)))
    trees = []
    for t in raw["learner"]["gradient_booster"]["model"]["trees"]:
        left, right = t["left_children"], t["right_children"]
        cond, hess = t["split_conditions"], t["sum_hessian"]
        value = [0.0] * len(left)

        def fill(node):
            if left[node] == -1:
                value[node] = float(cond[node])
            else:
                fill(left[node])
                fill(right[node])
                hl, hr = hess[left[node]], hess[right[node]]
                value[node] = (hl * value[left[node]] + hr * value[right[node]]) / (hl + hr)

        fill(0)
        trees.append(
            {
                "feature": [-1 if left[i] == -1 else int(t["split_indices"][i]) for i in range(len(left))],
                "threshold": [0.0 if left[i] == -1 else float(np.float32(cond[i])) for i in range(len(left))],
                "left": left,
                "right": right,
                "value": value,
            }
        )
    from extra_features import assign_sic_rate

    scored = model.predict_proba(frame)
    features = build_features_v2b(assign_sic_rate(frame, model.sic_rate, model.sic_default))
    probs = scored
    expected_margin = base_margin + sum(t["value"][0] for t in trees)
    payload = {
        "model": "RedFlag v2 gradient-boosted trees (XGBoost)",
        "kind": "boosted",
        "target": "chance the company ends in insolvency or compulsory strike-off",
        "features": list(features.columns),
        "sic_failure_rate": model.sic_rate,
        "sic_failure_rate_default": model.sic_default,
        "split_rule": "go left when float32(value) < threshold",
        "base_margin": base_margin,
        "average_probability": float(1 / (1 + np.exp(-expected_margin))),
        "threshold_default": THRESHOLD,
        "confident_decision": band or {},
        "band_cutoffs": [float(np.quantile(probs, q)) for q in (0.2, 0.4, 0.6, 0.8)],
        "training_rows": int(len(frame)),
        "training_companies": int(frame["company_number"].nunique()),
        "track_record": {
            "v2_accuracy": cv["v2"]["accuracy"]["mean"],
            "baseline_accuracy": cv["baseline"]["accuracy"]["mean"],
            "v2_recall": cv["v2"]["recall"]["mean"],
            "v2_precision": cv["v2"]["precision"]["mean"],
            "v2_saving_per_customer_gbp": cv["v2"]["saving_per_customer_gbp"]["mean"],
            "v1_saving_per_customer_gbp": cv["v1"]["saving_per_customer_gbp"]["mean"],
            "v2_auc": cv["v2_auc"]["mean"],
            "evaluated_companies": int(frame["company_number"].nunique()),
        },
        "trees": trees,
        "check_rows": [
            {"features": features.iloc[i].tolist(), "probability": float(probs[i])}
            for i in range(0, len(frame), 75)
        ],
    }
    path.write_text(json.dumps(payload, separators=(",", ":")))


def main() -> None:
    from extra_features import add_point_in_time_features

    frame = add_point_in_time_features(add_account_features(load_combined_frame()))
    frame["bad_debt"] = (
        frame["final_outcome"].isin({"insolvency", "compulsory_strike_off"}).astype(int)
    )
    print(
        f"Combined panel: {len(frame)} snapshots, "
        f"{frame['company_number'].nunique()} companies, "
        f"bad-debt rate {frame['bad_debt'].mean():.1%}"
    )

    held = held_out_69(frame)
    print(
        f"Held-out {held['test_companies']} companies: "
        f"v2 accuracy {held['v2']['accuracy']:.1%}, "
        f"confusion {held['v2_confusion']['matrix']}"
    )

    cv = repeated_grouped_cv(frame)
    oof_proba = cv.pop("v2_oof_proba_repeat_0")
    band = confident_band(frame["bad_debt"].to_numpy(), oof_proba)
    oof = cv["v2_oof_confusion_repeat_0"]
    if band:
        print(
            f"Confident decisions outside {band['predict_not_bad_debt_when_below']:.2f}"
            f"–{band['predict_bad_debt_when_at_least']:.2f}: "
            f"coverage {band['coverage']:.1%}, accuracy {band['accuracy']:.1%}, "
            f"precision {band['precision']:.1%}, recall {band['recall']:.1%}"
        )
    print(
        f"Repeated grouped CV accuracy {cv['v2']['accuracy']['mean']:.1%}. "
        f"Out-of-fold confusion {oof['matrix']}, accuracy {oof['accuracy']:.1%}"
    )

    drift = drift_check(frame)
    for row in drift:
        print(
            f"{row['year']}: frozen £{row['frozen_2021_22_saving_per_customer_gbp']:.0f}, "
            f"retrained £{row['retrained_saving_per_customer_gbp']:.0f}, "
            f"retrained + recalibrated £{row['retrained_recalibrated_saving_per_customer_gbp']:.0f}"
        )

    results = {
        "assumptions": {
            "bad_debt": sorted(BAD_DEBT),
            "LOSS_GBP": LOSS_GBP,
            "FALSE_ALARM_GBP": FALSE_ALARM_GBP,
            "THRESHOLD": THRESHOLD,
            "baseline": "always offer 60-day terms",
        },
        "data": {
            "sources": ["data.zip", "redflag-10k-data.zip"],
            "snapshots": int(len(frame)),
            "companies": int(frame["company_number"].nunique()),
            "bad_debt_rate": float(frame["bad_debt"].mean()),
        },
        "xgboost_settings": XGB_V2A,
        "held_out_69_companies": held,
        "repeated_grouped_cv": cv,
        "drift": drift,
        "confident_decision": band,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"wrote {RESULTS_PATH}")

    draw_chart(held, cv, CHART_PATH)
    print(f"wrote {CHART_PATH}")

    final = fit_v2(frame)
    export_model(final, frame, OUT_DIR / "v2_model.json", cv, band)
    print(f"wrote {MODEL_PATH}")


if __name__ == "__main__":
    main()

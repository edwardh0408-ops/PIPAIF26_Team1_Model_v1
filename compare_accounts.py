"""PRD-10 step D: does adding filed-accounts features improve model v2?

Compares, with identical XGB settings, threshold 1/3 and money() from train_v2.py:
  (a) current v2, 24 features
  (b) 24 + 9 accounts features
  (c) (b) with max_depth=3
(b) vs (c) is chosen by 5x5 repeated grouped CV on the 159 training companies only.
All three are then scored on the held-out 69 companies and on the 5x5 repeated grouped
CV over all 228 companies (StratifiedGroupKFold(5, shuffle, random_state=100+r),
y = final_outcome, groups = company_number). Writes outputs/accounts_comparison.json.

Point-in-time rule: a snapshot uses only the most recent parsed accounts whose FILING
date (filed_on) is <= as_of_date. made_up_date is never used to decide availability.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from xgboost import XGBClassifier

from train_decision_tree_v1 import DATA_ZIP, RANDOM_STATE, TEST_SIZE, load_frame
from train_v2 import (ACCOUNT_FEATURES, BAD_DEBT, FEATURES_V2A, OUT_DIR, THRESHOLD, XGB,
                      build_account_features, build_features, money)

ACCOUNTS_CSV = OUT_DIR / "accounts_values.csv"
OUT_PATH = OUT_DIR / "accounts_comparison.json"


def matrix(frame: pd.DataFrame, use_accounts: bool) -> pd.DataFrame:
    x = build_features(frame)
    if use_accounts:
        x = pd.concat([x, frame[ACCOUNT_FEATURES]], axis=1)[FEATURES_V2A]
    return x.astype(float)


MODELS = {
    "a_v2_24": (False, XGB),
    "b_v2_plus_accounts": (True, XGB),
    "c_v2_plus_accounts_depth3": (True, {**XGB, "max_depth": 3}),
}


def fit(name: str, train: pd.DataFrame) -> XGBClassifier:
    use, params = MODELS[name]
    return XGBClassifier(**params).fit(matrix(train, use), train["bad_debt"])


def proba(name: str, model: XGBClassifier, rows: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(matrix(rows, MODELS[name][0]))[:, 1]


def score(bad: np.ndarray, p: np.ndarray) -> dict:
    m = money(bad, p >= THRESHOLD)
    return {
        "accuracy_at_1_3": m["accuracy"],
        "accuracy_at_0_5": float(np.mean(bad.astype(bool) == (p >= 0.5))),
        "recall": m["recall"],
        "precision": m["precision"],
        "auc": float(roc_auc_score(bad, p)),
        "saving_per_customer_gbp": m["saving_per_customer_gbp"],
    }


def repeated_cv(frame: pd.DataFrame, names: list[str]) -> dict:
    frame = frame.reset_index(drop=True)
    y, groups, bad = frame["final_outcome"], frame["company_number"], frame["bad_debt"].to_numpy()
    runs = {n: [] for n in names}
    for r in range(5):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=100 + r)
        p = {n: np.zeros(len(frame)) for n in names}
        for tr, te in sgkf.split(frame, y, groups):
            for n in names:
                p[n][te] = proba(n, fit(n, frame.iloc[tr]), frame.iloc[te])
        for n in names:
            runs[n].append(score(bad, p[n]))
    return {n: {k: {"mean": float(np.mean([x[k] for x in v])), "sd": float(np.std([x[k] for x in v]))}
                for k in v[0]} for n, v in runs.items()}


def split_69(frame: pd.DataFrame):
    companies = frame.groupby("company_number", as_index=False)["final_outcome"].first()
    train_c, test_c = train_test_split(companies["company_number"], test_size=TEST_SIZE,
                                       random_state=RANDOM_STATE, stratify=companies["final_outcome"])
    return (frame[frame["company_number"].isin(set(train_c))],
            frame[frame["company_number"].isin(set(test_c))])


def main() -> None:
    frame = load_frame(DATA_ZIP).reset_index(drop=True)
    frame["bad_debt"] = frame["final_outcome"].isin(BAD_DEBT).astype(int)
    accounts = pd.read_csv(ACCOUNTS_CSV, dtype={"company_number": str, "transaction_id": str})
    frame = pd.concat([frame, build_account_features(frame, accounts)], axis=1)
    coverage = float(frame["has_financials"].mean())
    print(f"{len(frame)} snapshots; has_financials = 1 for {coverage:.1%}")

    train, test = split_69(frame)
    print(f"train companies {train['company_number'].nunique()}, held-out {test['company_number'].nunique()}")

    # Choose (b) vs (c) on the 159 training companies only, by CV saving per customer.
    select = repeated_cv(train, ["b_v2_plus_accounts", "c_v2_plus_accounts_depth3"])
    chosen = max(select, key=lambda n: select[n]["saving_per_customer_gbp"]["mean"])
    print("selection CV on 159 training companies:",
          {n: round(v["saving_per_customer_gbp"]["mean"]) for n, v in select.items()}, "->", chosen)

    names = list(MODELS)
    bad_test = test["bad_debt"].to_numpy()
    held = {n: score(bad_test, proba(n, fit(n, train), test)) for n in names}
    cv = repeated_cv(frame, names)

    print(f"\n{'model':28s} {'split':8s} {'acc@1/3':>8s} {'acc@0.5':>8s} {'recall':>7s} "
          f"{'prec':>6s} {'AUC':>6s} {'saving':>12s}")
    for n in names:
        h, c = held[n], cv[n]
        print(f"{n:28s} {'held69':8s} {h['accuracy_at_1_3']:8.1%} {h['accuracy_at_0_5']:8.1%} "
              f"{h['recall']:7.1%} {h['precision']:6.1%} {h['auc']:6.3f} £{h['saving_per_customer_gbp']:>6.0f}")
        print(f"{'':28s} {'CV':8s} {c['accuracy_at_1_3']['mean']:8.1%} {c['accuracy_at_0_5']['mean']:8.1%} "
              f"{c['recall']['mean']:7.1%} {c['precision']['mean']:6.1%} {c['auc']['mean']:6.3f} "
              f"£{c['saving_per_customer_gbp']['mean']:>4.0f} ± {c['saving_per_customer_gbp']['sd']:.0f}")

    a = "a_v2_24"
    checks = {
        "cv_accuracy_at_1_3_up_at_least_1_point":
            cv[chosen]["accuracy_at_1_3"]["mean"] - cv[a]["accuracy_at_1_3"]["mean"] >= 0.01,
        "cv_saving_not_lower":
            cv[chosen]["saving_per_customer_gbp"]["mean"] >= cv[a]["saving_per_customer_gbp"]["mean"],
        "held_out_accuracy_at_1_3_not_lower":
            held[chosen]["accuracy_at_1_3"] >= held[a]["accuracy_at_1_3"],
    }
    adopt = all(checks.values())
    print(f"\nchosen accounts model: {chosen}")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print("DECISION:", "ADOPT" if adopt else "DO NOT ADOPT")

    final = fit(chosen, frame)
    gain = final.get_booster().get_score(importance_type="gain")
    top10 = sorted(gain.items(), key=lambda kv: -kv[1])[:10]
    print("\ntop 10 features by gain:")
    for f, g in top10:
        print(f"  {f:32s} {g:.3f}")

    OUT_PATH.write_text(json.dumps({
        "protocol": "same held-out 69 companies and 5x5 repeated grouped CV as train_v2.py; "
                    "threshold 1/3; money() from train_v2.py",
        "snapshots": len(frame),
        "has_financials_share": coverage,
        "selection_cv_on_159_training_companies": select,
        "chosen_accounts_model": chosen,
        "held_out_69_companies": held,
        "repeated_grouped_cv": cv,
        "decision_checks": checks,
        "adopted": adopt,
        "top10_gain_chosen_model": dict(top10),
    }, indent=2))
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()

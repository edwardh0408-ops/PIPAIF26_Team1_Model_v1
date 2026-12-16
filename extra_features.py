"""Point-in-time features that are not in the original 33.

History changes use only earlier snapshots of the same company.
Accounts changes use only filings dated on or before the snapshot.
Director links use only appointments and insolvency or dissolution filings
dated on or before the snapshot. The current registered office is not used:
failed companies are often moved to an insolvency practitioner afterwards.
SIC failure rates are fit from the training companies only, inside the model.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from train_decision_tree_v1 import DATA_ZIP

NEW_DATA_ZIP = Path(__file__).resolve().parent / "redflag-10k-data.zip"

EXTRA_FEATURES = [
    "late_change",
    "warn_change",
    "director_change",
    "filing_change",
    "snapshots_so_far",
    "slog_total_assets_less_cl",
    "net_assets_filing_change",
    "cash_filing_change",
    "employee_change",
    "formal_filings_before",
    "directors_on_failed_peers",
    "sic_failure_rate",
]
DISTRESS_CATEGORIES = {"insolvency", "dissolution"}


def _slog(value):
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return None
    value = float(value)
    return float(np.sign(value) * np.log1p(abs(value)))


def add_history(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["company_number", "as_of_date"]).reset_index(drop=True)
    grouped = frame.groupby("company_number", sort=False)
    frame["late_change"] = grouped["avg_days_late_accounts"].diff().fillna(0).clip(-400, 400) / 100
    frame["warn_change"] = grouped["strike_off_warnings"].diff().fillna(0).clip(-3, 3)
    frame["director_change"] = grouped["directors_active"].diff().fillna(0).clip(-3, 3)
    frame["filing_change"] = grouped["filings_total"].diff().fillna(0).clip(0, 30)
    frame["snapshots_so_far"] = grouped.cumcount().astype(float)
    return frame


def add_account_changes(frame: pd.DataFrame) -> pd.DataFrame:
    from train_v2 import load_accounts

    accounts = load_accounts()
    accounts["company_number"] = accounts["company_number"].astype(str)
    accounts["filed_on"] = pd.to_datetime(accounts["filed_on"])
    accounts = accounts.sort_values(["company_number", "filed_on"])
    by_company = {
        company: list(
            zip(
                sub["filed_on"],
                sub["net_assets"],
                sub["cash"],
                sub["employees"],
                sub["total_assets_less_cl"],
            )
        )
        for company, sub in accounts.groupby("company_number", sort=False)
    }
    assets, net_change, cash_change, employee_change = [], [], [], []
    for company, as_of in zip(
        frame["company_number"].astype(str), pd.to_datetime(frame["as_of_date"])
    ):
        rows = [row for row in by_company.get(company, []) if row[0] <= as_of]
        assets.append(0.0 if not rows or _slog(rows[-1][4]) is None else _slog(rows[-1][4]))
        if len(rows) >= 2 and _slog(rows[-1][1]) is not None and _slog(rows[-2][1]) is not None:
            net_change.append(_slog(rows[-1][1]) - _slog(rows[-2][1]))
        else:
            net_change.append(0.0)
        if len(rows) >= 2 and _slog(rows[-1][2]) is not None and _slog(rows[-2][2]) is not None:
            cash_change.append(_slog(rows[-1][2]) - _slog(rows[-2][2]))
        else:
            cash_change.append(0.0)
        if len(rows) >= 2 and pd.notna(rows[-1][3]) and pd.notna(rows[-2][3]):
            employee_change.append(float(np.clip(float(rows[-1][3]) - float(rows[-2][3]), -50, 50)))
        else:
            employee_change.append(0.0)
    frame["slog_total_assets_less_cl"] = assets
    frame["net_assets_filing_change"] = net_change
    frame["cash_filing_change"] = cash_change
    frame["employee_change"] = employee_change
    return frame


def _load_profiles() -> dict[str, dict]:
    profiles: dict[str, dict] = {}
    sources = (
        (NEW_DATA_ZIP, "cache/"),
        (DATA_ZIP, "data/cache/"),
    )
    for path, prefix in sources:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.startswith(prefix) or not name.endswith(".json"):
                    continue
                payload = json.loads(archive.read(name))
                profiles.setdefault(str(payload["company_number"]), payload)
    return profiles


def _officer_id(officer: dict) -> str | None:
    name = (officer.get("name") or "").upper().strip()
    born = officer.get("date_of_birth") or {}
    year, month = born.get("year"), born.get("month")
    if not name or year is None or month is None:
        return None
    return f"{name}|{year}|{month}"


def add_director_and_filing_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Counts known on the snapshot date. Does not use final_outcome."""
    profiles = _load_profiles()
    distress: dict[str, list[str]] = {}
    appointments: dict[str, list[tuple[str, str]]] = {}
    peers: dict[str, list[tuple[str, str]]] = {}
    for company, payload in profiles.items():
        dates = sorted(
            {
                item.get("date") or ""
                for item in payload.get("filing_history") or []
                if (item.get("date") or "") and (item.get("category") in DISTRESS_CATEGORIES)
            }
        )
        distress[company] = dates
        appointed = []
        for officer in payload.get("officers") or []:
            identity = _officer_id(officer)
            appointed_on = officer.get("appointed_on") or ""
            if identity is None or not appointed_on:
                continue
            appointed.append((identity, appointed_on))
            peers.setdefault(identity, []).append((company, appointed_on))
        appointments[company] = appointed

    own_counts = []
    peer_counts = []
    for company, as_of in zip(frame["company_number"].astype(str), frame["as_of_date"].astype(str)):
        own = sum(date <= as_of for date in distress.get(company, []))
        own_counts.append(float(min(own, 5)))
        linked = 0
        for identity, appointed_on in appointments.get(company, []):
            if appointed_on > as_of:
                continue
            for other, other_appointed, in peers.get(identity, []):
                if other == company or other_appointed > as_of:
                    continue
                if any(date <= as_of for date in distress.get(other, [])):
                    linked += 1
                    break
        peer_counts.append(float(min(linked, 5)))
    frame["formal_filings_before"] = own_counts
    frame["directors_on_failed_peers"] = peer_counts
    return frame


def sic_failure_map(train: pd.DataFrame, m: float = 30.0) -> tuple[dict[str, float], float]:
    rate = float(train["bad_debt"].mean())
    stats = train.groupby(train["sic_1"].astype(str))["bad_debt"].agg(["sum", "count"])
    mapped = (stats["sum"] + m * rate) / (stats["count"] + m)
    return {str(code): float(value) for code, value in mapped.items()}, rate


def assign_sic_rate(frame: pd.DataFrame, mapping: dict[str, float], default: float) -> pd.DataFrame:
    frame = frame.copy()
    frame["sic_failure_rate"] = frame["sic_1"].astype(str).map(mapping).fillna(default).astype(float)
    return frame


def add_point_in_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = add_history(frame)
    frame = add_account_changes(frame)
    frame = add_director_and_filing_features(frame)
    return frame

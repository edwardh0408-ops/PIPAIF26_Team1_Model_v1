"""PRD-10 step B: parse the iXBRL accounts downloaded by fetch_accounts.py.

Usage:
    python parse_accounts.py <accounts_cache dir>      # writes outputs/accounts_values.csv

For each document with status ok in fetch_log.csv, read the ix:nonFraction facts
(matched on local name, prefixes vary), apply sign="-" and scale, and keep only facts
whose context has no segment/scenario (no dimensions). Current period = contexts whose
end/instant date equals made_up_date, else the latest end date in the document. Prior
period = the latest end date before the current one (used for prior_net_assets).
"""
import csv
import re
import sys
from datetime import date
from pathlib import Path

from lxml import etree

# First tag found wins. The PRD's FRS 102 tags come first; the later names are the
# same line items in the older UK GAAP 2009 taxonomy used by pre-2017 filings.
FIELDS = {
    "net_assets": ["NetAssetsLiabilities", "Equity",
                   "NetAssetsLiabilitiesIncludingPensionAssetLiability", "ShareholderFunds"],
    "current_assets": ["CurrentAssets"],
    "net_current_assets": ["NetCurrentAssetsLiabilities"],
    "cash": ["CashBankOnHand", "CashBankInHand"],
    "total_assets_less_cl": ["TotalAssetsLessCurrentLiabilities"],
    "employees": ["AverageNumberEmployeesDuringPeriod", "AverageNumberEmployees"],
}
COLUMNS = ["company_number", "transaction_id", "filed_on", "made_up_date", *FIELDS,
           "prior_net_assets"]
OUT = Path(__file__).parent / "outputs" / "accounts_values.csv"


def local(tag):
    return etree.QName(tag).localname if isinstance(tag, str) else ""


def parse_date(s):
    try:
        return date.fromisoformat(s.strip()[:10])
    except (ValueError, AttributeError):
        return None


def contexts(root):
    """context id -> end/instant date, for contexts without dimensions only."""
    out = {}
    for el in root.iter():
        if local(el.tag) != "context":
            continue
        if any(local(c.tag) in ("segment", "scenario") for c in el.iter()):
            continue
        end = None
        for c in el.iter():
            if local(c.tag) in ("instant", "endDate"):
                end = parse_date(c.text or "")
        if end and el.get("id"):
            out[el.get("id")] = end
    return out


def number(el):
    if el.get("{http://www.w3.org/2001/XMLSchema-instance}nil") == "true":
        return 0.0
    text = "".join(el.itertext()).strip()
    fmt = (el.get("format") or "").lower()
    if text in ("", "-", "–", "—") or text.lower() == "nil" or "zerodash" in fmt \
            or "fixed-zero" in fmt or "fixedzero" in fmt:
        value = 0.0
    else:
        comma_decimal = "comma" in fmt and "decimal" in fmt and "dot" not in fmt
        if comma_decimal:
            text = text.replace(".", "").replace(" ", "").replace(",", ".")
        else:
            text = text.replace(",", "").replace(" ", "")
        text = re.sub(r"[^0-9.]", "", text)
        if not text:
            return None
        value = float(text)
    value *= 10 ** int(el.get("scale") or 0)
    if el.get("sign") == "-":
        value = -value
    return value


def parse(path, made_up):
    root = etree.parse(str(path), etree.XMLParser(recover=True, huge_tree=True)).getroot()
    ctx = contexts(root)
    facts = {}  # (local name, end date) -> value, first one wins
    for el in root.iter():
        if local(el.tag) != "nonFraction":
            continue
        name = (el.get("name") or "").split(":")[-1]
        end = ctx.get(el.get("contextRef"))
        if end is None:
            continue
        value = number(el)
        if value is not None:
            facts.setdefault((name, end), value)
    ends = sorted({end for _, end in facts})
    if not ends:
        return {}
    made_up = parse_date(made_up)
    current = made_up if made_up in ends else ends[-1]
    earlier = [e for e in ends if e < current]
    prior = earlier[-1] if earlier else None

    def pick(tags, end):
        for t in tags:
            if (t, end) in facts:
                return facts[(t, end)]
        return None

    row = {f: pick(tags, current) for f, tags in FIELDS.items()}
    row["prior_net_assets"] = pick(FIELDS["net_assets"], prior) if prior else None
    return row


def main():
    cache = Path(sys.argv[1] if len(sys.argv) > 1 else "accounts_cache")
    with (cache / "fetch_log.csv").open() as fh:
        log = [r for r in csv.DictReader(fh) if r["status"] == "ok"]
    rows, failed = [], 0
    for r in log:
        path = cache / r["company_number"] / f"{r['transaction_id']}.xhtml"
        try:
            values = parse(path, r["made_up_date"])
        except Exception as e:  # noqa: BLE001 - report and keep going
            print("parse failed", path, e)
            values, failed = {}, failed + 1
        rows.append({**{k: r[k] for k in COLUMNS[:4]},
                     **{k: values.get(k) for k in COLUMNS[4:]}})
    rows.sort(key=lambda x: (x["company_number"], x["filed_on"], x["transaction_id"]))
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if v is None else (int(v) if isinstance(v, float) and v.is_integer() else v))
                        for k, v in row.items()})
    print(f"wrote {OUT}: {len(rows)} documents, {failed} failed to parse")
    for k in COLUMNS[4:]:
        n = sum(r[k] is not None for r in rows)
        print(f"  {k:22s} {n:4d} / {len(rows)}  ({100 * n / max(len(rows), 1):.0f}%)")


if __name__ == "__main__":
    main()

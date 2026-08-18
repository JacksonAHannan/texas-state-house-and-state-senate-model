"""Download comparable July TEC totals and match them to historical candidates."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_2026_finance_features import match_key
from common import PROCESSED, RAW, ensure_layout

CYCLES = (2012, 2014, 2016, 2018, 2020, 2022, 2024)
URLS = {
    2012: "https://www.ethics.state.tx.us/search/cf/2012/CashOnHand_8B_Oct12.html",
    2014: "https://www.ethics.state.tx.us/search/cf/2014/CashOnHand_8B_Oct27.html",
    2016: "https://www.ethics.state.tx.us/search/cf/2016/CashOnHand_8B_Oct16.html",
    2018: "https://www.ethics.state.tx.us/search/cf/2018/CashOnHand_8B_Oct18.html",
    2020: "https://www.ethics.state.tx.us/search/cf/2020/CashOnHand_8BOct20.html",
    2022: "https://www.ethics.state.tx.us/search/cf/2022/CashOnHand_8BOct22.html",
    2024: "https://www.ethics.state.tx.us/search/cf/2024/CashOnHand_8BOCT24_Prod.html",
}


def read_table(url: str, cycle: int) -> pd.DataFrame:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    text = BeautifulSoup(response.text, "html.parser").get_text(" ", strip=True)
    pattern = re.compile(r"\b(\d{8})\s+(\d{6,9})\s+(.+?)\s+\$([\d,]+\.\d{2})\s+(\d{1,2}/\d{1,2}/\d{4})")
    rows = [{"cycle": cycle, "filer_id": filer, "report_id": report,
             "filer_name": name, "cash_on_hand": amount}
            for filer, report, name, amount, _date in pattern.findall(text)]
    table = pd.DataFrame(rows)
    table["cash_on_hand"] = pd.to_numeric(table.cash_on_hand.str.replace(r"[$,]", "", regex=True), errors="coerce")
    table["filer_name"] = table.filer_name.astype(str).str.replace(r"\s*\(DISSOLVED\)\s*$", "", regex=True)
    table["match_key"] = table.filer_name.map(lambda name: match_key(" ".join(reversed(name.split(",", 1))) if "," in name else name))
    return table[["cycle", "report_id", "filer_id", "filer_name", "match_key", "cash_on_hand"]]


def main() -> None:
    ensure_layout()
    filings, manifests = [], []
    for cycle in CYCLES:
        url = URLS[cycle]
        parsed = read_table(url, cycle)
        filings.append(parsed)
        manifests.append({"cycle": cycle, "url": url, "snapshot": "8-day pre-general cash on hand", "parsed_filings": len(parsed)})
    filings = pd.concat(filings, ignore_index=True)
    candidates = pd.read_csv(PROCESSED / "elections" / "canonical_candidates.csv")
    candidates = candidates[candidates.cycle.isin(CYCLES) & candidates.party.isin(["D", "R"])].copy()
    candidates["match_key"] = candidates.candidate_name.map(match_key)
    # A name must identify exactly one filer within a cycle; ambiguous matches stay missing.
    unique = filings[~filings.duplicated(["cycle", "match_key"], keep=False)]
    matched = candidates.merge(unique, on=["cycle", "match_key"], how="left", validate="many_to_one")
    matched["finance_match_method"] = matched.filer_id.notna().map({True: "cycle_first_last_exact", False: "unmatched"})
    matched.to_csv(PROCESSED / "features" / "historical_candidate_finance.csv", index=False)
    destination = RAW / "tx_ethics" / "historical"
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifests).to_csv(destination / "manifest.csv", index=False)
    print(f"Parsed {len(filings):,} pre-election filings; matched {matched.filer_id.notna().sum():,}/{len(matched):,} D/R candidate rows")


if __name__ == "__main__":
    main()

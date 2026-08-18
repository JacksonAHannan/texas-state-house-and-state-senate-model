"""Archive, parse, and conservatively link official pre-2012 TEC cash tables."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_2026_finance_features import match_key

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/tx_ethics/historical_pre2012"
OUTPUT = ROOT / "data/processed/features/historical_candidate_finance_pre2012.csv"
AUDIT = ROOT / "project_docs/audits/HISTORICAL_FINANCE_PRE2012.md"
RETURNS = ROOT / "data/raw/tx_sos/Texas_Precincts_2012_2020_Downloader/Texas_Precincts_2012_2020/2012/2012_vtd_results/FTP_Election_Data_12G"
URLS = {
    2006: "https://www.ethics.state.tx.us/search/cf/2006/CashOnHand_8BG.html",
    2008: "https://www.ethics.state.tx.us/search/cf/2008/CashOnHand_8B_Oct08.html",
    2010: "https://www.ethics.state.tx.us/search/cf/2010/CashOnHand_8B_Oct10.html",
}
PATTERN = re.compile(r"\b(\d{8})\s+(\d{6,9})\s+(.+?)\s+\$([\d,]+\.\d{2})\s+(\d{1,2}/\d{1,2}/\d{4})")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows, manifest = [], []
    for cycle, url in URLS.items():
        path = RAW / f"tec_cash_on_hand_8day_general_{cycle}.html"
        if path.exists():
            payload = path.read_bytes()
        else:
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            payload = response.content
            path.write_bytes(payload)
        found = PATTERN.findall(BeautifulSoup(payload, "html.parser").get_text(" ", strip=True))
        if not found:
            raise RuntimeError(f"No TEC records parsed for {cycle}")
        for filer, report, name, amount, date_filed in found:
            clean = re.sub(r"\s*\(DISSOLVED\)\s*$", "", name)
            rows.append({"cycle": cycle, "report_id": report, "filer_id": filer,
                         "filer_name": clean, "cash_on_hand": float(amount.replace(",", "")),
                         "date_filed": date_filed,
                         "surname_key": match_key(clean.split(",", 1)[0]) if "," in clean else ""})
        manifest.append({"cycle": cycle, "url": url, "local_file": path.as_posix(),
                         "sha256": hashlib.sha256(payload).hexdigest(), "parsed_filings": len(found)})

    filings = pd.DataFrame(rows)
    rosters = []
    for cycle in URLS:
        returns = pd.read_csv(RETURNS / f"{cycle}_General_Election_Returns.csv", dtype={"VTD": str})
        roster = returns[
            returns["Office"].str.match(r"State (Rep|Sen) \d+$", na=False)
            & returns["Party"].isin(["D", "R"])
        ][["Office", "Name", "Party", "Incumbent"]].drop_duplicates()
        roster.insert(0, "cycle", cycle)
        roster["surname_key"] = roster["Name"].map(match_key)
        roster[["office_type", "district"]] = roster["Office"].str.extract(r"State (Rep|Sen) (\d+)")
        roster["chamber"] = roster["office_type"].map({"Rep": "house", "Sen": "senate"})
        roster["district"] = pd.to_numeric(roster["district"])
        rosters.append(roster.drop(columns="office_type"))
    candidates = pd.concat(rosters, ignore_index=True)

    # TLC returns contain surnames only. Accept links only when a surname identifies
    # exactly one legislative candidate and exactly one TEC filer within the cycle.
    candidates["candidate_surname_unique"] = ~candidates.duplicated(["cycle", "surname_key"], keep=False)
    unique_filers = filings[
        ~filings.duplicated(["cycle", "surname_key"], keep=False) & filings["surname_key"].ne("")
    ]
    matched = candidates.merge(unique_filers, on=["cycle", "surname_key"], how="left", validate="many_to_one")
    rejected = ~matched["candidate_surname_unique"]
    matched.loc[rejected, ["report_id", "filer_id", "filer_name", "cash_on_hand", "date_filed"]] = pd.NA
    matched["candidate_match_status"] = "unmatched"
    accepted = matched["candidate_surname_unique"] & matched["filer_id"].notna()
    matched.loc[accepted, "candidate_match_status"] = "unique_cycle_surname"
    matched.to_csv(OUTPUT, index=False)
    pd.DataFrame(manifest).to_csv(RAW / "manifest.csv", index=False)

    counts = filings.groupby("cycle").size().to_dict()
    coverage = matched.groupby("cycle")["filer_id"].agg(["count", "size"]).to_dict("index")
    AUDIT.write_text(f"""# Historical TEC finance acquisition (2006-2010)

Official Texas Ethics Commission eight-day pre-general cash-on-hand tables were archived
without modifying the source bytes. Parsed filer records: {counts}. Legislative candidate
coverage after conservative matching: {coverage}.

Candidate rosters come from TLC general-election returns. Those files expose surnames only,
so a link is accepted only when the normalized surname is unique among legislative candidates
and TEC filers within a cycle. Ambiguous surnames remain unmatched for manual or filer-ID
adjudication. Missing rows must not be interpreted as zero fundraising.

TEC states that pre-July-2010 paper reports expose totals but not complete report detail online.
Cash on hand is therefore comparable here, while transaction-level finance may remain less
complete for paper filers. Candidate linkage requires identity review before model promotion.
""", encoding="utf-8")
    print(f"Parsed {len(filings):,} TEC filer reports; candidate coverage: {coverage}")


if __name__ == "__main__":
    main()

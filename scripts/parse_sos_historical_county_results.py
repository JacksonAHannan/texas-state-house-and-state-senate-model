"""Normalize archived Texas SOS legacy county-by-race result pages."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, ROOT, ensure_layout

ARCHIVE = ROOT / "data" / "raw" / "tx_sos" / "historical_county_html"
PARTY = {"REP": "R", "DEM": "D", "LIB": "L", "GRN": "G", "IND": "I"}


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def cells(row) -> list[str]:
    return [clean(cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"], recursive=False)]


def race_metadata(name: str) -> tuple[str, int | None]:
    district_match = re.search(r"District\s*,?\s*(\d+)", name, re.I)
    district = int(district_match.group(1)) if district_match else None
    if re.match(r"State Senator", name, re.I):
        return "senate", district
    if re.match(r"State Representative", name, re.I):
        return "house", district
    return "statewide", None


def parse_page(path: Path, manifest_row) -> tuple[list[dict], list[dict]]:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    table_rows = [cells(row) for row in soup.find_all("tr")]
    header_index = next((i for i, row in enumerate(table_rows) if row and row[0].upper() == "COUNTY"), None)
    if header_index is None or header_index < 2:
        raise ValueError("County header not found")
    candidate_row, party_row, header = table_rows[header_index - 2:header_index + 1]
    width = min(len(candidate_row), len(party_row), len(header))
    candidate_columns = []
    for column in range(1, width):
        candidate, party = candidate_row[column], party_row[column].upper()
        # Early pages split first and last names across two header rows and put
        # the party code in the third; later pages put the full name above party.
        if header[column].upper() in PARTY:
            candidate = clean(f"{candidate_row[column]} {party_row[column]}")
            party = header[column].upper()
        if candidate not in ("", "...") and header[column].upper() not in ("TOTAL", "VOTES", "VOTERS", "TURNOUT"):
            candidate_columns.append((column, candidate, PARTY.get(party, party)))
    if not candidate_columns:
        raise ValueError("No candidate columns found")
    chamber, district = race_metadata(manifest_row.race_name)
    detail, totals = [], []
    for row in table_rows[header_index + 1:]:
        if not row or len(row) <= max(column for column, _, _ in candidate_columns):
            continue
        county = row[0].upper()
        if not county or county.startswith("NOTE"):
            continue
        for column, candidate, party in candidate_columns:
            votes = pd.to_numeric(row[column].replace(",", ""), errors="coerce")
            if pd.isna(votes):
                continue
            record = {"cycle": int(manifest_row.year), "election_id": int(manifest_row.election_id),
                      "race_id": int(manifest_row.race_id), "office": manifest_row.race_name,
                      "chamber": chamber, "district": district, "county": county,
                      "candidate_name": candidate, "party": party, "votes": int(votes),
                      "source_url": manifest_row.url}
            (totals if county == "ALL COUNTIES" else detail).append(record)
    return detail, totals


def main() -> None:
    ensure_layout()
    manifest = pd.read_csv(ARCHIVE / "manifest_model.csv")
    detail_rows, total_rows, audits = [], [], []
    for race in manifest.itertuples(index=False):
        path = ROOT / race.relative_path
        try:
            detail, totals = parse_page(path, race)
            detail_rows.extend(detail); total_rows.extend(totals)
            audits.append({"cycle": race.year, "election_id": race.election_id, "race_id": race.race_id,
                           "office": race.race_name, "status": "parsed", "error": ""})
        except Exception as exc:
            audits.append({"cycle": race.year, "election_id": race.election_id, "race_id": race.race_id,
                           "office": race.race_name, "status": "failed", "error": str(exc)})
    detail, totals, audit = pd.DataFrame(detail_rows), pd.DataFrame(total_rows), pd.DataFrame(audits)
    keys = ["cycle", "election_id", "race_id", "candidate_name", "party"]
    summed = detail.groupby(keys, as_index=False).votes.sum().rename(columns={"votes": "county_sum_votes"})
    official = totals[keys + ["votes"]].rename(columns={"votes": "all_counties_votes"})
    reconciliation = official.merge(summed, on=keys, how="outer")
    reconciliation["difference"] = reconciliation.county_sum_votes - reconciliation.all_counties_votes
    reconciliation["verification_status"] = "derived_from_counties"
    both = reconciliation.all_counties_votes.notna() & reconciliation.county_sum_votes.notna()
    reconciliation.loc[both & reconciliation.difference.eq(0), "verification_status"] = "exact_to_all_counties"
    reconciliation.loc[both & reconciliation.difference.ne(0), "verification_status"] = "mismatch"
    reconciliation.loc[reconciliation.county_sum_votes.isna(), "verification_status"] = "all_counties_only"
    canonical_totals = reconciliation.merge(
        detail[["cycle", "election_id", "race_id", "office", "chamber", "district",
                "candidate_name", "party", "source_url"]].drop_duplicates(keys),
        on=keys, how="left", validate="one_to_one")
    canonical_totals["votes"] = canonical_totals.all_counties_votes.fillna(canonical_totals.county_sum_votes).astype("Int64")
    out = PROCESSED / "elections"
    detail.to_csv(out / "sos_county_candidate_results_1992_2018.csv", index=False)
    totals.to_csv(out / "sos_candidate_totals_1992_2018.csv", index=False)
    canonical_totals.to_csv(out / "sos_canonical_candidate_totals_1992_2018.csv", index=False)
    reconciliation.to_csv(out / "sos_county_total_reconciliation_1992_2018.csv", index=False)
    audit.to_csv(out / "sos_historical_parse_audit.csv", index=False)
    print(f"Parsed {(audit.status == 'parsed').sum():,}/{len(audit):,} races into {len(detail):,} county-candidate rows")
    print(reconciliation.verification_status.value_counts().to_string())
    if (audit.status == "failed").any():
        print(audit[audit.status == "failed"].error.value_counts().head().to_string())


if __name__ == "__main__":
    main()

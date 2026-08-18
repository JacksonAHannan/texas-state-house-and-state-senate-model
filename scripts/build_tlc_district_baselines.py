"""Parse Texas Legislative Council Red-206 district election-analysis workbooks."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ensure_layout

SELECTED_OFFICE = re.compile(
    r"^(PRESIDENT|GOVERNOR|LT\. GOVERNOR|LT GOVERNOR|ATTORNEY GEN|COMPTROLLER|LAND COMM|AG COMM|RR COMM)",
    re.I,
)
PRESIDENT = re.compile(r"^PRESIDENT", re.I)
STATE_TOP_TICKET = re.compile(
    r"^(GOVERNOR|LT\. GOVERNOR|LT GOVERNOR|ATTORNEY GEN|COMPTROLLER|LAND COMM|AG COMM|RR COMM)", re.I
)


def metadata(path: Path) -> tuple[int, str]:
    match = re.match(r"(\d{4})_(house|senate)_statewides\.xls", path.name)
    if not match:
        raise ValueError(path.name)
    return int(match.group(1)), match.group(2)


def parse(path: Path) -> pd.DataFrame:
    cycle, chamber = metadata(path)
    frame = pd.read_excel(path, sheet_name="Sheet2", header=None)
    office_row, candidate_row, first_data_row = 8, 10, 12
    # Some workbook generations place office headings one row later.
    if not any(SELECTED_OFFICE.search(str(value)) for value in frame.iloc[office_row].dropna()):
        office_row = 9
    columns = []
    current_office = ""
    for index in range(frame.shape[1]):
        office_cell = frame.iat[office_row, index]
        if pd.notna(office_cell) and str(office_cell).strip():
            current_office = str(office_cell).strip()
        candidate = frame.iat[candidate_row, index]
        if pd.isna(candidate):
            continue
        candidate = str(candidate).strip()
        party_match = re.search(r"-([DR])\s*$", candidate, re.I)
        if party_match and SELECTED_OFFICE.search(current_office):
            columns.append((index, current_office, party_match.group(1).upper(), candidate))
    if not columns:
        raise ValueError(f"No core D/R columns found in {path.name}")
    rows = []
    for row_index in range(first_data_row, len(frame)):
        district_raw = frame.iat[row_index, 1]
        if isinstance(district_raw, (int, float, np.integer, np.floating)) and not pd.isna(district_raw):
            district = int(district_raw)
        else:
            leading = " ".join(str(frame.iat[row_index, column]) for column in range(min(4, frame.shape[1]))
                               if pd.notna(frame.iat[row_index, column]))
            match = re.search(r"\bDISTRICT\s+(\d+)\b", leading, re.I)
            if not match:
                continue
            district = int(match.group(1))
        observations = []
        for column, office, party, candidate in columns:
            votes = pd.to_numeric(frame.iat[row_index, column], errors="coerce")
            if pd.notna(votes):
                observations.append((office, party, float(votes), candidate))
        by_office = {}
        for office, party, votes, candidate in observations:
            by_office.setdefault(office, {})[party] = by_office.setdefault(office, {}).get(party, 0) + votes
        state_margins = []
        president_margin = np.nan
        office_rows = []
        for office, parties in by_office.items():
            if parties.get("D", 0) > 0 and parties.get("R", 0) > 0:
                margin = 100 * (parties["D"] - parties["R"]) / (parties["D"] + parties["R"])
                office_type = "president" if PRESIDENT.search(office) else "state_top_ticket"
                office_rows.append({"cycle": cycle, "chamber": chamber, "district": district,
                                    "office": office, "office_type": office_type,
                                    "dem_votes": parties["D"], "rep_votes": parties["R"],
                                    "dem_margin": margin})
                if PRESIDENT.search(office):
                    president_margin = margin
                elif STATE_TOP_TICKET.search(office):
                    state_margins.append(margin)
        rows.append({
            "cycle": cycle, "chamber": chamber, "district": district,
            "state_top_ticket_margin": float(np.mean(state_margins)) if state_margins else np.nan,
            "presidential_dem_margin": president_margin,
            "state_top_ticket_office_count": len(state_margins),
            "baseline_source": "texas_legislative_council_red206",
            "_office_rows": office_rows,
        })
    result = pd.DataFrame(rows)
    expected = 150 if chamber == "house" else 31
    if len(result) != expected or result.district.nunique() != expected:
        raise ValueError(f"{path.name}: expected {expected} districts, found {len(result)}")
    return result


def main() -> None:
    ensure_layout()
    files = sorted((RAW / "baselines").glob("*_statewides.xls"))
    if not files:
        raise SystemExit("No TLC workbooks. Run acquisition groups baselines and forecast_baseline")
    result = pd.concat([parse(path) for path in files], ignore_index=True)
    office_rows = pd.DataFrame([item for items in result.pop("_office_rows") for item in items])
    # Compatibility alias: this now means only the state-office aggregate and never includes President.
    result["statewide_index_margin"] = result.state_top_ticket_margin
    result.to_csv(PROCESSED / "features" / "district_partisan_baselines.csv", index=False)
    office_rows.to_csv(PROCESSED / "features" / "district_top_ticket_offices.csv", index=False)
    forecast = result[result.cycle.eq(2024)].copy()
    forecast.to_csv(PROCESSED / "features" / "2026_direct_baseline.csv", index=False)
    print(f"Parsed {len(result)} district baselines; {len(forecast)} prospective 2026 rows")


if __name__ == "__main__":
    main()

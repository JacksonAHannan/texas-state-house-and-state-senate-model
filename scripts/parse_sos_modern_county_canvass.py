"""Normalize 2020-2024 SOS county canvass workbooks and reconcile 2024 totals."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_election_database import normalize_office, normalized_name, party_code
from common import PROCESSED, RAW, ensure_layout

YEARS = (2020, 2022, 2024)


def candidate_key(value: object) -> str:
    return normalized_name(re.sub(r"\s*\(I\)\s*$", "", str(value), flags=re.I))


def main() -> None:
    ensure_layout()
    frames = []
    for cycle in YEARS:
        path = RAW / "tx_sos" / f"CountybyCountyCanvassReport{cycle}.xlsx"
        raw = pd.read_excel(path)
        raw.columns = [re.sub(r"\s+", "_", str(column).strip().lower()) for column in raw.columns]
        raw = raw.rename(columns={"office_name": "office", "candidate_name": "candidate_name",
                                  "county_name": "county", "total_votes_per_office_per_county": "votes"})
        raw["cycle"] = cycle
        raw["votes"] = pd.to_numeric(raw.votes.astype(str).str.replace(",", "", regex=False), errors="raise").astype(int)
        parsed = raw.office.map(normalize_office)
        raw[["office_canonical", "chamber", "district"]] = pd.DataFrame(parsed.tolist(), index=raw.index)
        raw["candidate_key"] = raw.candidate_name.map(candidate_key)
        frames.append(raw[["cycle", "office", "office_canonical", "chamber", "district", "county",
                           "candidate_name", "candidate_key", "votes"]])
    county = pd.concat(frames, ignore_index=True)
    totals = county.groupby(["cycle", "office", "office_canonical", "chamber", "district",
                             "candidate_name", "candidate_key"], dropna=False, as_index=False).votes.sum()
    totals = totals.rename(columns={"votes": "county_sum_votes"})

    official_frames = []
    for cycle in YEARS:
        official_path = RAW / "tx_sos" / f"OfficialCanvassReport{cycle}.xlsx"
        official = pd.read_excel(official_path)
        official.columns = [re.sub(r"\s+", "_", str(column).strip().lower()) for column in official.columns]
        official = official.rename(columns={"office_name": "office", "canvass_votes": "official_votes"})
        official["cycle"] = cycle
        official["official_votes"] = pd.to_numeric(
            official.official_votes.astype(str).str.replace(",", "", regex=False), errors="raise").astype(int)
        parsed = official.office.map(normalize_office)
        official[["office_canonical", "chamber", "district"]] = pd.DataFrame(parsed.tolist(), index=official.index)
        official["candidate_key"] = official.candidate_name.map(candidate_key)
        official["party"] = official.party.map(party_code)
        official_frames.append(official)
    official = pd.concat(official_frames, ignore_index=True)
    official["incumbent"] = official.candidate_name.str.contains(r"\(I\)\s*$", case=False, na=False)
    official["candidate_name"] = official.candidate_name.str.replace(r"\s*\(I\)\s*$", "", regex=True)
    join = ["cycle", "office_canonical", "chamber", "district", "candidate_key"]
    audit = totals.merge(
        official[join + ["party", "official_votes"]], on=join, how="outer", validate="one_to_one")
    audit["difference"] = audit.county_sum_votes - audit.official_votes
    audit["matches"] = audit.difference.eq(0)

    # Attach authoritative party from each statewide official canvass.
    party_lookup = official[join + ["party"]]
    county = county.merge(party_lookup, on=join, how="left", validate="many_to_one")
    totals = totals.merge(party_lookup, on=join, how="left", validate="one_to_one")
    out = PROCESSED / "elections"
    county.to_csv(out / "sos_county_candidate_results_2020_2024.csv", index=False)
    totals.to_csv(out / "sos_candidate_totals_2020_2024.csv", index=False)
    official[["cycle", "office", "office_canonical", "chamber", "district", "candidate_name",
              "candidate_key", "party", "official_votes", "incumbent"]].to_csv(
        out / "sos_official_candidate_totals_2020_2024.csv", index=False)
    audit.to_csv(out / "sos_2020_2024_county_official_reconciliation.csv", index=False)
    audit[audit.cycle.eq(2024)].to_csv(out / "sos_2024_county_official_reconciliation.csv", index=False)
    print(f"Normalized {len(county):,} county-candidate rows and {len(totals):,} candidate totals")
    print(audit.groupby("cycle").matches.agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()

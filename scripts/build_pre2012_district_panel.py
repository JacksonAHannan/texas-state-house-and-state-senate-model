"""Build contested pre-2012 district observations from TLC VTD-normalized returns."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/tx_sos/Texas_Precincts_2012_2020_Downloader/Texas_Precincts_2012_2020/2012/2012_vtd_results/FTP_Election_Data_12G"
OUTPUT = ROOT / "data/processed/features/pre2012_district_panel.csv"
AUDIT = ROOT / "project_docs/audits/PRE2012_DISTRICT_PANEL.md"
YEARS = tuple(range(1998, 2012, 2))
PRIOR_PRESIDENT = {1998: 1996, 2000: 1996, 2002: 2000, 2004: 2000,
                   2006: 2004, 2008: 2004, 2010: 2008}
# Democratic two-party national margins. Presidential-year values are presidential
# popular vote; midterms are aggregate U.S. House vote. Source: House Clerk statistics.
NATIONAL_MARGIN = {1996: 9.48, 1998: -1.18, 2000: 0.54, 2002: -4.96,
                   2004: -2.46, 2006: 8.28, 2008: 7.38, 2010: -6.98}


def load(year: int) -> pd.DataFrame:
    data = pd.read_csv(SOURCE / f"{year}_General_Election_Returns.csv",
                       dtype={"FIPS": str, "VTD": str, "cntyvtd": str}, low_memory=False)
    data.columns = data.columns.str.lower()
    data["cntyvtd"] = data["cntyvtd"].astype(str).str.replace(r"\.0$", "", regex=True)
    data["votes"] = pd.to_numeric(data["votes"], errors="raise")
    return data


def margin(dem: float, rep: float) -> float:
    return 100 * (dem - rep) / (dem + rep)


def main() -> None:
    cache = {year: load(year) for year in sorted(set(YEARS) | set(PRIOR_PRESIDENT.values()))}
    rows, audits = [], []
    for year in YEARS:
        current = cache[year]
        parsed = current["office"].str.extract(r"^State (Rep|Sen) (\d+)$")
        leg = current.loc[parsed[0].notna() & current["party"].isin(["D", "R"])].copy()
        leg["chamber"] = parsed.loc[leg.index, 0].map({"Rep": "house", "Sen": "senate"})
        leg["district"] = pd.to_numeric(parsed.loc[leg.index, 1])
        prior = cache[PRIOR_PRESIDENT[year]]
        prior = prior[prior["office"].str.fullmatch("President", case=False, na=False)
                      & prior["party"].isin(["D", "R"])].copy()
        pres = prior.groupby(["cntyvtd", "party"], as_index=False)["votes"].sum()
        accepted = 0
        for (chamber, district), race in leg.groupby(["chamber", "district"]):
            party_votes = race.groupby("party")["votes"].sum()
            if not {"D", "R"}.issubset(party_votes.index):
                continue
            vtds = race["cntyvtd"].dropna().unique()
            allocated = pres[pres["cntyvtd"].isin(vtds)].groupby("party")["votes"].sum()
            if not {"D", "R"}.issubset(allocated.index) or allocated[["D", "R"]].sum() == 0:
                continue
            rows.append({
                "cycle": year, "chamber": chamber, "district": int(district),
                "dem_votes": party_votes["D"], "rep_votes": party_votes["R"],
                "legislative_dem_margin": margin(party_votes["D"], party_votes["R"]),
                "prior_presidential_year": PRIOR_PRESIDENT[year],
                "prior_presidential_dem_votes": allocated["D"],
                "prior_presidential_rep_votes": allocated["R"],
                "prior_comparable_presidential_margin": margin(allocated["D"], allocated["R"]),
                "prior_presidential_dem_margin_national": NATIONAL_MARGIN[PRIOR_PRESIDENT[year]],
                "current_national_dem_margin": NATIONAL_MARGIN[year],
                "national_environment_movement": NATIONAL_MARGIN[year] - NATIONAL_MARGIN[PRIOR_PRESIDENT[year]],
                "vtd_count": len(vtds), "allocation_method": "contested_race_vtd_membership_on_2012_vtds",
            })
            accepted += 1
        audits.append({"cycle": year, "major_party_legislative_rows": len(leg),
                       "contested_district_observations": accepted,
                       "prior_presidential_year": PRIOR_PRESIDENT[year]})
    panel = pd.DataFrame(rows).sort_values(["cycle", "chamber", "district"])
    if panel.duplicated(["cycle", "chamber", "district"]).any():
        raise ValueError("Duplicate district-cycle rows")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUTPUT, index=False)
    audit = pd.DataFrame(audits)
    AUDIT.write_text("""# Pre-2012 district panel

This panel uses TLC returns already normalized to common 2012 general-election VTDs.
For each contested D/R legislative race, its observed VTD set defines the district and
allocates the preceding presidential election into that district. This avoids pretending
that pre-2008 omitted uncontested races have zero votes. The separately supplied cycle-specific
precinct shapefiles remain authoritative geography evidence and will be required to reconstruct
uncontested districts, but no spatial interpolation is needed for these contested model rows.

National presidential and aggregate House margins are two-party margins derived from the
official U.S. House Clerk election-statistics series.

""" + audit.to_markdown(index=False) + "\n", encoding="utf-8")
    print(audit.to_string(index=False))
    print(f"Wrote {len(panel):,} district-cycle observations")


if __name__ == "__main__":
    main()

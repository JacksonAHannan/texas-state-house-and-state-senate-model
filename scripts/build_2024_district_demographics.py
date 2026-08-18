"""Aggregate block elections/CVAP and block-group ACS estimates to enacted districts."""
from __future__ import annotations
import sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ensure_layout

def crosswalk(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        result = pd.read_csv(archive.open(member), dtype={"SCTBKEY": str})
    return result.rename(columns={"SCTBKEY": "GEOID20", "DISTRICT": "district"})

def main() -> None:
    ensure_layout()
    president = pd.read_csv(PROCESSED / "elections" / "rdh_2024_block_president.csv", dtype={"GEOID20": str})
    cvap = pd.read_csv(PROCESSED / "features" / "rdh_2024_block_cvap.csv", dtype={"GEOID20": str})
    bg = pd.read_csv(PROCESSED / "features" / "rdh_2024_block_group_demographics.csv", dtype={"GEOID": str})
    outputs, qa = [], []
    for chamber, filename, expected in [("house", "planh2316_blk.zip", 150), ("senate", "plans2168_blk.zip", 31)]:
        xwalk = crosswalk(RAW / "plans" / filename)
        if xwalk.GEOID20.duplicated().any(): raise ValueError(f"Duplicate blocks in {filename}")
        base = xwalk.merge(president, on="GEOID20", how="left", validate="one_to_one").merge(cvap, on="GEOID20", how="left", validate="one_to_one")
        base["GEOID"] = base.GEOID20.str[:12]
        weights = base.groupby(["GEOID", "district"], as_index=False).CVAP_TOT24.sum()
        weights["bg_cvap"] = weights.groupby("GEOID").CVAP_TOT24.transform("sum")
        weights["allocation_weight"] = weights.CVAP_TOT24.div(weights.bg_cvap).fillna(0)
        alloc = weights.merge(bg, on="GEOID", how="left", validate="many_to_one")
        alloc["college_count"] = alloc.college_share * alloc.POP_25OV24
        count_columns = ["TOT_POP24", "WHT_NHSP24", "BLK_NHSP24", "HSP_POP24", "ASN_NHSP24", "POP_25OV24", "college_count"]
        for column in count_columns: alloc[column] *= alloc.allocation_weight
        acs = alloc.groupby("district", as_index=False)[count_columns].sum()
        direct = base.groupby("district", as_index=False).agg(dem_votes=("dem_votes", "sum"), rep_votes=("rep_votes", "sum"), CVAP_TOT24=("CVAP_TOT24", "sum"), CVAP_WHT24=("CVAP_WHT24", "sum"), CVAP_BLK24=("CVAP_BLK24", "sum"), CVAP_HSP24=("CVAP_HSP24", "sum"), CVAP_ASN24=("CVAP_ASN24", "sum"))
        district = direct.merge(acs, on="district", how="left", validate="one_to_one")
        district.insert(0, "chamber", chamber); district.insert(0, "cycle", 2024)
        district["presidential_dem_margin"] = (district.dem_votes-district.rep_votes)/(district.dem_votes+district.rep_votes)*100
        district["nonwhite_cvap_share"] = 1-district.CVAP_WHT24/district.CVAP_TOT24
        district["black_cvap_share"] = district.CVAP_BLK24/district.CVAP_TOT24
        district["hispanic_cvap_share"] = district.CVAP_HSP24/district.CVAP_TOT24
        district["nonwhite_share"] = 1-district.WHT_NHSP24/district.TOT_POP24
        district["college_share"] = district.college_count/district.POP_25OV24
        district["acs_allocation_method"] = "block_cvap_weighted_block_group_allocation"
        outputs.append(district)
        qa.append({"chamber": chamber, "districts": district.district.nunique(), "expected_districts": expected, "crosswalk_blocks": len(xwalk), "matched_election_blocks": int(base.dem_votes.notna().sum()), "matched_cvap_blocks": int(base.CVAP_TOT24.notna().sum())})
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(PROCESSED / "features" / "2024_district_demographics.csv", index=False)
    pd.DataFrame(qa).to_csv(PROCESSED / "qa" / "2024_district_aggregation_coverage.csv", index=False)
    print(f"Wrote {len(result)} district rows ({result.chamber.value_counts().to_dict()})")

if __name__ == "__main__": main()

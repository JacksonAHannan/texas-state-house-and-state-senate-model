"""Normalize RDH 2020-block CVAP and 2024 ACS block-group features."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ensure_layout


def read_zipped_csv(name: str, **kwargs) -> pd.DataFrame:
    path = RAW / "rdh" / name
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        return pd.read_csv(archive.open(member), **kwargs)


def safe_share(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.replace(0, np.nan))


def main() -> None:
    ensure_layout()
    cvap = read_zipped_csv("tx_cvap_2024_2020_b_csv.zip", dtype={"GEOID20": str})
    out = cvap[["GEOID20", "CVAP_TOT24", "CVAP_WHT24", "CVAP_BLK24", "CVAP_HSP24", "CVAP_ASN24"]].copy()
    out["nonwhite_cvap_share"] = 1 - safe_share(out.CVAP_WHT24, out.CVAP_TOT24)
    out["black_cvap_share"] = safe_share(out.CVAP_BLK24, out.CVAP_TOT24)
    out["hispanic_cvap_share"] = safe_share(out.CVAP_HSP24, out.CVAP_TOT24)
    out["asian_cvap_share"] = safe_share(out.CVAP_ASN24, out.CVAP_TOT24)
    out.to_csv(PROCESSED / "features" / "rdh_2024_block_cvap.csv", index=False)

    race = read_zipped_csv("tx_race_2024_bg_csv.zip", dtype={"GEOID": str})
    edu = read_zipped_csv("tx_edu_2024_bg_csv.zip", dtype={"GEOID": str})
    race_out = race[["GEOID", "TOT_POP24", "WHT_NHSP24", "BLK_NHSP24", "HSP_POP24", "ASN_NHSP24"]].copy()
    race_out["nonwhite_share"] = 1 - safe_share(race_out.WHT_NHSP24, race_out.TOT_POP24)
    race_out["black_share"] = safe_share(race_out.BLK_NHSP24, race_out.TOT_POP24)
    race_out["hispanic_share"] = safe_share(race_out.HSP_POP24, race_out.TOT_POP24)
    race_out["asian_share"] = safe_share(race_out.ASN_NHSP24, race_out.TOT_POP24)
    degree = edu[["BACH_DEG24", "MAST_DEG24", "PROF_DEG24", "DOCT_DEG24"]].sum(axis=1)
    edu_out = edu[["GEOID", "POP_25OV24"]].copy()
    edu_out["college_share"] = safe_share(degree, edu.POP_25OV24)
    bg = race_out.merge(edu_out, on="GEOID", how="outer", validate="one_to_one")
    bg.to_csv(PROCESSED / "features" / "rdh_2024_block_group_demographics.csv", index=False)
    print(f"Wrote {len(out):,} block CVAP rows and {len(bg):,} block-group demographic rows")


if __name__ == "__main__":
    main()

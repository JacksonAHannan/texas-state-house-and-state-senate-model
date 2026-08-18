"""Download leakage-safe historical Texas ACS block-group features."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ROOT, ensure_layout, sha256

VINTAGES = {2012: 2011, 2014: 2013, 2016: 2015, 2018: 2017, 2020: 2019, 2022: 2021}
COLLEGE = ["B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E"]
COLLEGE_2011 = ["B15002_015E", "B15002_016E", "B15002_017E", "B15002_018E",
                "B15002_032E", "B15002_033E", "B15002_034E", "B15002_035E"]
VARIABLES = ["NAME", "B03002_001E", "B03002_003E", "B03002_004E", "B03002_006E",
             "B03002_012E", "B15003_001E", *COLLEGE,
             "C15002H_001E", "C15002H_006E", "C15002H_011E"]


def census_key() -> str:
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("CENSUS_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("CENSUS_API_KEY is missing from .env")


def main() -> None:
    ensure_layout()
    raw_dir = RAW / "census" / "acs_block_group"
    out_dir = PROCESSED / "features" / "historical_demographics"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = census_key()
    county_response = requests.get("https://api.census.gov/data/2021/acs/acs5",
                                   params={"get": "NAME", "for": "county:*", "in": "state:48", "key": key}, timeout=60)
    county_response.raise_for_status()
    counties = [row[-1] for row in county_response.json()[1:]]
    frames, manifest = [], []
    for cycle, vintage in VINTAGES.items():
        url = f"https://api.census.gov/data/{vintage}/acs/acs5"
        variables = VARIABLES if vintage != 2011 else [
            v for v in VARIABLES if not v.startswith("B15003_")] + ["B15002_001E", *COLLEGE_2011]
        geography = "tract" if vintage == 2011 else "block group"
        def fetch(county: str) -> list[list[str]]:
            within = f"state:48 county:{county}" + (" tract:*" if geography == "block group" else "")
            params = {"get": ",".join(variables), "for": f"{geography}:*",
                      "in": within, "key": key}
            response = requests.get(url, params=params, timeout=180)
            if not response.ok or not response.text.lstrip().startswith("["):
                raise RuntimeError(f"Census API failed for {vintage}/{county}: HTTP {response.status_code}")
            return response.json()
        with ThreadPoolExecutor(max_workers=12) as pool:
            county_payloads = list(pool.map(fetch, counties))
        header = county_payloads[0][0]
        rows = [row for payload in county_payloads for row in payload[1:]]
        payload = [header, *rows]
        raw_path = raw_dir / f"tx_acs5_{vintage}_{geography.replace(' ', '_')}s.json"
        raw_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        frame = pd.DataFrame(payload[1:], columns=payload[0])
        numeric = [v for v in variables if v != "NAME"]
        frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
        frame["GEOID"] = frame.state + frame.county + frame.tract
        if geography == "block group": frame["GEOID"] += frame["block group"]
        frame["geography_level"] = geography.replace(" ", "_")
        frame["cycle"] = cycle
        frame["acs_vintage"] = vintage
        frame["total_population"] = frame.B03002_001E
        frame["nonwhite_share"] = 1 - frame.B03002_003E.div(frame.B03002_001E.replace(0, np.nan))
        frame["black_share"] = frame.B03002_004E.div(frame.B03002_001E.replace(0, np.nan))
        frame["asian_share"] = frame.B03002_006E.div(frame.B03002_001E.replace(0, np.nan))
        frame["hispanic_share"] = frame.B03002_012E.div(frame.B03002_001E.replace(0, np.nan))
        if vintage == 2011:
            frame["B15003_001E"] = frame.B15002_001E
            frame["college_share"] = frame[COLLEGE_2011].sum(axis=1).div(frame.B15002_001E.replace(0, np.nan))
        else:
            frame["college_share"] = frame[COLLEGE].sum(axis=1).div(frame.B15003_001E.replace(0, np.nan))
        frame["white_college_share"] = (frame.C15002H_006E + frame.C15002H_011E).div(
            frame.C15002H_001E.replace(0, np.nan))
        keep = ["cycle", "acs_vintage", "geography_level", "GEOID", "NAME", "total_population", "B15003_001E",
                "nonwhite_share", "black_share", "asian_share", "hispanic_share",
                "college_share", "white_college_share"]
        normalized = frame[keep]
        normalized.to_csv(out_dir / f"tx_{cycle}_{geography.replace(' ', '_')}_demographics.csv", index=False)
        frames.append(normalized)
        manifest.append({"cycle": cycle, "acs_vintage": vintage, "rows": len(frame),
                         "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                         "raw_path": str(raw_path.relative_to(ROOT)), "sha256": sha256(raw_path)})
        print(f"{cycle}: ACS {vintage}, {len(frame):,} {geography} rows")
    pd.concat(frames, ignore_index=True).to_csv(out_dir / "historical_block_group_demographics.csv", index=False)
    pd.DataFrame(manifest).to_csv(RAW / "census" / "historical_acs_manifest.csv", index=False)
    print(f"Wrote {sum(len(f) for f in frames):,} normalized cycle-block-group rows")


if __name__ == "__main__":
    main()

"""Ingest an authenticated RDH 2024 VTD bundle when it is present locally."""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ensure_layout


def main() -> None:
    ensure_layout()
    bundle = RAW / "rdh" / "tx_2024_gen_tx_vtd.zip"
    if not bundle.exists() or not zipfile.is_zipfile(bundle):
        raise SystemExit(
            "RDH bundle is not present. Download dataset 53220 with a free RDH account and place it at "
            "data/raw/rdh/tx_2024_gen_tx_vtd.zip"
        )
    import geopandas as gpd
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        shapefiles = [name for name in names if name.lower().endswith(".shp") and
                      ("sldl" in name.lower() or "sldu" in name.lower())]
        split_layers_present = bool(shapefiles)
        if not shapefiles:
            shapefiles = [name for name in names if name.lower().endswith(".shp") and "_all_" in name.lower()]
        readme_name = next((name for name in names if name.lower().endswith("readme.txt")), None)
        readme = archive.read(readme_name).decode("utf-8", errors="replace") if readme_name else ""
    if not shapefiles:
        raise ValueError("RDH archive contains neither legislative-split nor all-results shapefiles")
    descriptions = {}
    for match in re.finditer(r"\b(G(?:SL|SU)\d{2,3}[DR][A-Z]{3})\s+(.+?)\s+\([DR]\)\s+State (?:Rep|Sen)\s+\d+", readme):
        descriptions[match.group(1)] = match.group(2).strip()
    candidate_rows = []
    for member in shapefiles:
        frame = gpd.read_file(f"zip://{bundle}!{member}")
        for column in frame.columns:
            match = re.match(r"G(SL|SU)(\d{2,3})([DR])", column)
            if not match:
                continue
            chamber = "house" if match.group(1) == "SL" else "senate"
            district = int(match.group(2))
            party = match.group(3)
            votes = pd.to_numeric(frame[column], errors="coerce").fillna(0).sum()
            candidate_rows.append({"cycle": 2024, "chamber": chamber, "district": district,
                                   "party": party, "candidate_name": descriptions.get(column, column),
                                   "field": column, "votes": votes, "source": "rdh_2024_vtd",
                                   "split_layers_present": split_layers_present})
    result = pd.DataFrame(candidate_rows).drop_duplicates(["cycle", "chamber", "district", "field"])
    result.to_csv(PROCESSED / "elections" / "rdh_2024_legislative_totals.csv", index=False)
    print(f"Wrote {len(result)} candidate-field totals")


if __name__ == "__main__":
    main()

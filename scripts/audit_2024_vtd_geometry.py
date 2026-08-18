"""Inventory the public TLC 2024 VTD geometry used beneath the RDH product."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ensure_layout


def main() -> None:
    import geopandas as gpd
    ensure_layout()
    archive = RAW / "tlc" / "vtds_24pg.zip"
    frame = gpd.read_file(f"zip://{archive}")
    report = {
        "source": "Texas Legislative Council VTDs_24PG.zip",
        "features": len(frame),
        "counties": int(frame.CNTY.nunique()),
        "unique_county_vtd": bool(frame.CNTYVTD.is_unique),
        "invalid_geometries": int((~frame.geometry.is_valid).sum()),
        "empty_geometries": int(frame.geometry.is_empty.sum()),
        "crs": str(frame.crs),
        "contains_election_results": any(column.startswith("G24") for column in frame.columns),
    }
    (PROCESSED / "qa" / "2024_vtd_geometry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

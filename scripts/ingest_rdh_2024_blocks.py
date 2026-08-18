"""Normalize RDH's 2024 block-disaggregated election results and audit VTD totals."""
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
    bundle = RAW / "rdh" / "tx_2024_gen_2020_blocks_csv.zip"
    if not bundle.exists():
        raise SystemExit(f"Missing {bundle}")
    with zipfile.ZipFile(bundle) as archive:
        csv_name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        readme_name = next(n for n in archive.namelist() if n.lower().endswith("readme.txt"))
        readme = archive.read(readme_name).decode("utf-8", errors="replace")
        header = pd.read_csv(archive.open(csv_name), nrows=0).columns.tolist()
        vote_columns = [c for c in header if re.match(r"G(?:SL|SU)\d{2,3}[DR]", c)]
        presidential = [c for c in header if re.match(r"G24PRE[DR]", c)]
        usecols = ["GEOID20", *vote_columns, *presidential]
        frame = pd.read_csv(archive.open(csv_name), dtype={"GEOID20": str}, usecols=usecols)
    if frame.GEOID20.duplicated().any() or not frame.GEOID20.str.fullmatch(r"48\d{13}").all():
        raise ValueError("Block GEOIDs are not unique valid Texas 2020 block identifiers")
    descriptions = {}
    for line in readme.splitlines():
        match = re.match(r"^(G(?:SL|SU)\d{2,3}[DR]\S*)\s+(.+?)\s+\([DR]\)\s+State (?:Rep|Sen)\s+\d+", line)
        if match:
            descriptions[match.group(1)] = match.group(2).strip()
    rows = []
    for column in vote_columns:
        match = re.match(r"G(SL|SU)(\d{2,3})([DR])", column)
        rows.append({"cycle": 2024, "chamber": "house" if match.group(1) == "SL" else "senate",
                     "district": int(match.group(2)), "party": match.group(3),
                     "candidate_name": descriptions.get(column, column), "field": column,
                     "votes": int(pd.to_numeric(frame[column], errors="coerce").fillna(0).sum()),
                     "source": "rdh_2024_blocks"})
    totals = pd.DataFrame(rows).drop_duplicates(["chamber", "district", "field"])
    totals.to_csv(PROCESSED / "elections" / "rdh_2024_block_legislative_totals.csv", index=False)
    president = frame[["GEOID20", *presidential]].copy()
    president["dem_votes"] = president[[c for c in presidential if "PRED" in c]].sum(axis=1)
    president["rep_votes"] = president[[c for c in presidential if "PRER" in c]].sum(axis=1)
    president[["GEOID20", "dem_votes", "rep_votes"]].to_csv(
        PROCESSED / "elections" / "rdh_2024_block_president.csv", index=False)
    vtd_path = PROCESSED / "elections" / "rdh_2024_legislative_totals.csv"
    if vtd_path.exists():
        vtd = pd.read_csv(vtd_path)
        audit = totals.merge(vtd[["field", "votes"]], on="field", how="outer", suffixes=("_block", "_vtd"))
        audit["difference"] = audit.votes_block.fillna(0) - audit.votes_vtd.fillna(0)
        audit.to_csv(PROCESSED / "qa" / "rdh_2024_block_vtd_audit.csv", index=False)
        print(f"VTD parity: {(audit.difference == 0).sum()}/{len(audit)} fields exact; max delta {audit.difference.abs().max():,.0f}")
    print(f"Wrote {len(totals)} candidate totals and {len(president):,} block presidential rows")


if __name__ == "__main__":
    main()

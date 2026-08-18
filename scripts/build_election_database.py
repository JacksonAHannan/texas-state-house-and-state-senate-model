"""Normalize available statewide general returns into the canonical SQLite warehouse."""
from __future__ import annotations

import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ROOT, ensure_layout, sha256

DB = PROCESSED / "elections" / "texas_elections.sqlite"


def normalized_name(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).upper()
    return re.sub(r"[^A-Z0-9]+", " ", text).strip()


def normalize_office(value: object) -> tuple[str, str | None, int | None]:
    office = str(value or "").strip()
    patterns = [
        (r"(?:STATE REPRESENTATIVE|STATE HOUSE|HOUSE),?\s*(?:DISTRICT)?\s*(\d+)", "house", "State House"),
        (r"(?:STATE SENATOR|STATE SENATE|SENATE),?\s*(?:DISTRICT)?\s*(\d+)", "senate", "State Senate"),
    ]
    for pattern, chamber, canonical in patterns:
        match = re.search(pattern, office, flags=re.I)
        if match:
            return canonical, chamber, int(match.group(1))
    return office, None, None


def party_code(value: object) -> str:
    party = normalized_name(value)
    if party in {"DEM", "DEMOCRAT", "DEMOCRATIC", "D"}:
        return "D"
    if party in {"REP", "REPUBLICAN", "R"}:
        return "R"
    if party in {"LIB", "LIBERTARIAN", "L"}:
        return "L"
    if party in {"GRN", "GREEN", "G"}:
        return "G"
    return "O"


def read_openelections(path: Path, cycle: int) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    raw.columns = [str(column).strip().lower() for column in raw.columns]
    aliases = {
        "candidate_name": "candidate", "candidate_name_raw": "candidate",
        "office_name": "office", "party_name": "party", "vote_total": "votes",
    }
    raw = raw.rename(columns={key: value for key, value in aliases.items() if key in raw})
    required = {"office", "candidate", "party", "votes"}
    if not required.issubset(raw.columns):
        raise ValueError(f"{path.name}: columns={list(raw.columns)}; missing={required-set(raw.columns)}")
    source_district = pd.to_numeric(raw["district"], errors="coerce") if "district" in raw else None
    parsed = raw.office.apply(normalize_office)
    raw[["office_canonical", "chamber", "district"]] = pd.DataFrame(parsed.tolist(), index=raw.index)
    office_text = raw.office.astype(str).str.strip().str.lower()
    raw.loc[office_text.isin(["state representative", "state house"]),
            ["office_canonical", "chamber"]] = ["State House", "house"]
    raw.loc[office_text.isin(["state senator", "state senate"]), ["office_canonical", "chamber"]] = ["State Senate", "senate"]
    if source_district is not None:
        # OpenElections stores district separately in its statewide files.
        raw["district"] = pd.to_numeric(raw["district"], errors="coerce").fillna(source_district)
    raw["cycle"] = cycle
    raw["candidate_name"] = raw.candidate.astype(str).str.strip()
    raw["candidate_key"] = raw.candidate_name.map(normalized_name)
    raw["party"] = raw.party.map(party_code)
    raw["votes"] = pd.to_numeric(raw.votes, errors="coerce")
    raw["source_id"] = f"oe_{cycle}_general"
    raw["source_authority"] = "normalized_secondary"
    incumbent_source = raw["incumbent"] if "incumbent" in raw else pd.Series(False, index=raw.index)
    raw["incumbent"] = incumbent_source.astype(str).str.lower().isin(["true", "1", "yes"])
    return raw[["cycle", "office_canonical", "chamber", "district", "candidate_name",
                "candidate_key", "party", "votes", "incumbent", "source_id", "source_authority"]]


def main() -> None:
    ensure_layout()
    files = sorted((RAW / "openelections").glob("*_general.csv"))
    if not files:
        raise SystemExit("No bootstrap files. Run acquire_sources.py --group bootstrap")
    frames = []
    registry = []
    for path in files:
        cycle = int(path.stem.split("_")[0])
        frames.append(read_openelections(path, cycle))
        registry.append({"source_id": f"oe_{cycle}_general", "path": str(path.relative_to(ROOT)),
                         "sha256": sha256(path), "rows": len(frames[-1])})
    block_path = PROCESSED / "elections" / "rdh_2024_block_legislative_totals.csv"
    rdh_path = block_path if block_path.exists() else PROCESSED / "elections" / "rdh_2024_legislative_totals.csv"
    if rdh_path.exists():
        rdh = pd.read_csv(rdh_path)
        rdh["office_canonical"] = rdh.chamber.map({"house": "State House", "senate": "State Senate"})
        rdh["candidate_key"] = rdh.candidate_name.map(normalized_name)
        rdh["incumbent"] = False
        rdh_source = "rdh_2024_blocks" if rdh_path == block_path else "rdh_2024_vtd"
        rdh["source_id"] = rdh_source
        rdh["source_authority"] = "processed_official_source"
        frames.append(rdh[["cycle", "office_canonical", "chamber", "district", "candidate_name",
                           "candidate_key", "party", "votes", "incumbent", "source_id", "source_authority"]])
        registry.append({"source_id": rdh_source, "path": str(rdh_path.relative_to(ROOT)),
                         "sha256": sha256(rdh_path), "rows": len(rdh)})
    observations = pd.concat(frames, ignore_index=True)
    sos_path = PROCESSED / "elections" / "sos_canonical_candidate_totals_1992_2018.csv"
    if sos_path.exists():
        sos = pd.read_csv(sos_path)
        sos = sos[sos.cycle.isin([2012, 2014, 2016, 2018]) & sos.chamber.isin(["house", "senate"])
                  & ~sos.office.str.contains("Unexpired Term", case=False, na=False)].copy()
        sos["party"] = sos.party.map(party_code)
        sos["office_canonical"] = sos.chamber.map({"house": "State House", "senate": "State Senate"})
        sos["candidate_key"] = sos.candidate_name.map(normalized_name)
        sos["incumbent"] = False
        # Retain any positive source incumbency flag while replacing vote totals.
        prior_flags = observations[observations.chamber.notna()].groupby(
            ["cycle", "chamber", "district", "party", "candidate_key"], as_index=False).incumbent.max()
        sos = sos.merge(prior_flags, on=["cycle", "chamber", "district", "party", "candidate_key"],
                        how="left", suffixes=("", "_prior"))
        sos["incumbent"] = sos.incumbent_prior.eq(True)
        sos["source_id"] = "tx_sos_historical_county_1992_2018"
        sos["source_authority"] = "official_state_canvass_web_table"
        replace_cycles = set(sos.cycle.unique())
        observations = observations[~(observations.cycle.isin(replace_cycles) & observations.chamber.notna())]
        observations = pd.concat([observations, sos[["cycle", "office_canonical", "chamber", "district",
            "candidate_name", "candidate_key", "party", "votes", "incumbent", "source_id", "source_authority"]]],
            ignore_index=True)
        registry.append({"source_id": "tx_sos_historical_county_1992_2018",
                         "path": str(sos_path.relative_to(ROOT)), "sha256": sha256(sos_path), "rows": len(sos)})
    modern_path = PROCESSED / "elections" / "sos_official_candidate_totals_2020_2024.csv"
    if modern_path.exists():
        modern = pd.read_csv(modern_path)
        modern = modern[modern.cycle.isin([2020, 2022, 2024]) & modern.chamber.isin(["house", "senate"])
                        & modern.party.notna()].copy()
        modern["party"] = modern.party.map(party_code)
        modern["office_canonical"] = modern.chamber.map({"house": "State House", "senate": "State Senate"})
        modern["votes"] = modern.official_votes
        modern["source_id"] = "tx_sos_official_canvass_2020_2024"
        modern["source_authority"] = "official_state_canvass_workbook"
        observations = observations[~(observations.cycle.isin([2020, 2022, 2024]) & observations.chamber.notna())]
        observations = pd.concat([observations, modern[["cycle", "office_canonical", "chamber", "district",
            "candidate_name", "candidate_key", "party", "votes", "incumbent", "source_id", "source_authority"]]],
            ignore_index=True)
        registry.append({"source_id": "tx_sos_official_canvass_2020_2024", "path": str(modern_path.relative_to(ROOT)),
                         "sha256": sha256(modern_path), "rows": len(modern)})
    legislative = observations[observations.chamber.notna() & observations.district.notna()].copy()
    legislative["district"] = legislative.district.astype(int)
    candidates = (legislative.groupby(
        ["cycle", "chamber", "district", "candidate_key", "party"], as_index=False,
        dropna=False).agg(candidate_name=("candidate_name", "first"), votes=("votes", "sum"),
                          incumbent=("incumbent", "max")))
    candidates["candidate_id"] = (
        "TX-" + candidates.cycle.astype(str) + "-" + candidates.chamber.str[0].str.upper()
        + candidates.district.astype(str).str.zfill(3) + "-" + candidates.party + "-"
        + candidates.candidate_key.str.replace(" ", "-", regex=False)
    )
    candidates["person_id"] = ("TX-P-" + candidates.chamber.str[0].str.upper() + "-" +
                               candidates.candidate_key.str.replace(" ", "-", regex=False))
    candidates["identity_method"] = "exact_normalized_name_within_chamber"
    # Backfill positive incumbency evidence from the previous general-election
    # winner. Exact person-name continuity across any district in the chamber
    # handles most redistricting moves without declaring unmatched people non-incumbent.
    eligible_winners = candidates[candidates.party.isin(["D", "R", "L", "G"]) &
                                  ~candidates.candidate_key.isin(["TOTAL", "UNDERVOTES", "OVERVOTES", "WRITE IN"])].copy()
    winners = (eligible_winners.sort_values("votes").groupby(["cycle", "chamber", "district"], as_index=False).tail(1)
               [["cycle", "chamber", "candidate_key"]].copy())
    winners["cycle"] = winners.cycle + 2
    prior_winner = set(winners.itertuples(index=False, name=None))
    inferred = candidates.apply(lambda row: (row.cycle, row.chamber, row.candidate_key) in prior_winner, axis=1)
    candidates["incumbent"] = candidates.incumbent.astype(bool) | inferred
    candidates["incumbent_source"] = np.select(
        [candidates.incumbent & inferred, candidates.incumbent],
        ["prior_general_winner_or_source", "source_flag"], default="no_positive_evidence",
    )
    dr = candidates[candidates.party.isin(["D", "R"])].pivot_table(
        index=["cycle", "chamber", "district"], columns="party", values="votes", aggfunc="sum", fill_value=0
    ).reset_index()
    for party in ("D", "R"):
        if party not in dr:
            dr[party] = 0
    dr["contest_status"] = np.select(
        [dr.D.gt(0) & dr.R.gt(0), dr.D.gt(0), dr.R.gt(0)],
        ["contested_dr", "unopposed_democrat", "unopposed_republican"], default="no_major_party_votes",
    )
    dr["two_party_votes"] = dr.D + dr.R
    dr["legislative_dem_margin"] = 100 * (dr.D - dr.R) / dr.two_party_votes.where(dr.two_party_votes.gt(0))
    dr = dr.rename(columns={"D": "dem_votes", "R": "rep_votes"})
    plans = pd.read_csv(ROOT / "config" / "cycle_plan_matrix.csv")
    universe = []
    for row in plans[plans.cycle.isin(candidates.cycle.unique())].itertuples(index=False):
        for district in range(1, int(row.district_count) + 1):
            universe.append({"cycle": row.cycle, "chamber": row.chamber, "district": district,
                             "election_scope": row.election_scope, "plan_id": row.plan_id})
    races = pd.DataFrame(universe).merge(dr, on=["cycle", "chamber", "district"], how="left")
    missing_status = pd.Series(
        np.where(races.election_scope.eq("staggered"), "not_scheduled_or_missing", "missing_source"),
        index=races.index,
    )
    races["contest_status"] = races.contest_status.fillna(missing_status)
    mask_2024 = races.cycle.eq(2024) & races.contest_status.eq("missing_source")
    races.loc[mask_2024, "contest_status"] = "uncontested_omitted_by_rdh"
    mask_2024_senate = races.cycle.eq(2024) & races.chamber.eq("senate") & races.legislative_dem_margin.isna()
    races.loc[mask_2024_senate, "contest_status"] = "not_scheduled_or_uncontested_omitted"
    tec_crosswalk_path = PROCESSED / "features" / "tec_candidate_filer_crosswalk.csv"
    tec_historical_path = PROCESSED / "features" / "historical_candidate_finance.csv"
    tec_current_path = PROCESSED / "features" / "2026_candidate_finance.csv"
    tec_relationship_path = PROCESSED / "features" / "tec_candidate_committee_relationships.csv"
    tec_crosswalk = pd.read_csv(tec_crosswalk_path, dtype={"filer_id": str})
    if tec_crosswalk.duplicated(["cycle", "chamber", "district", "candidate_key"]).any():
        raise RuntimeError("TEC crosswalk candidate-cycle key is not unique")
    report_columns = [
        "cycle", "chamber", "district", "candidate_key", "party", "candidate_name",
        "filer_id", "filer_match_method", "reportInfoIdent", "filerName", "reportTypeCd1",
        "sourceCategoryCd", "dueDt", "filedDt", "periodStartDt", "periodEndDt",
        "cash_on_hand", "total_contributions", "total_expenditures", "loanBalanceAmount",
        "noActivityFlag", "finance_match_method", "finance_missing_reason",
    ]
    tec_historical = pd.read_csv(tec_historical_path, dtype={"filer_id": str})
    tec_current = pd.read_csv(tec_current_path, dtype={"filer_id": str})
    tec_reports = pd.concat([
        tec_historical.reindex(columns=report_columns),
        tec_current.reindex(columns=report_columns),
    ], ignore_index=True)
    if tec_reports.duplicated(["cycle", "chamber", "district", "candidate_key"]).any():
        raise RuntimeError("TEC report candidate-cycle key is not unique")
    tec_relationships = pd.read_csv(
        tec_relationship_path, dtype={"candidate_filer_id": str, "committee_filer_id": str}
    ).drop_duplicates()
    tec_relationships.insert(0, "relationship_id", [f"TX-TEC-SPAC-{i:04d}" for i in range(1, len(tec_relationships) + 1)])
    tec_manifest = RAW / "tx_ethics" / "tec_cf_csv" / "manifest.csv"
    for source_id, path, rows in [
        ("tx_tec_candidate_filer_crosswalk", tec_crosswalk_path, len(tec_crosswalk)),
        ("tx_tec_candidate_reports", tec_historical_path, len(tec_reports)),
        ("tx_tec_spac_relationships", tec_relationship_path, len(tec_relationships)),
    ]:
        registry.append({"source_id": source_id, "path": str(path.relative_to(ROOT)),
                         "sha256": sha256(path), "rows": rows})
    if tec_manifest.exists():
        registry.append({"source_id": "tx_tec_full_csv_manifest", "path": str(tec_manifest.relative_to(ROOT)),
                         "sha256": sha256(tec_manifest), "rows": len(pd.read_csv(tec_manifest))})
    temp = DB.with_suffix(".tmp.sqlite")
    temp.unlink(missing_ok=True)
    connection = sqlite3.connect(temp)
    try:
        observations.to_sql("source_vote_observation", connection, index=False, if_exists="replace")
        candidates.to_sql("fact_candidate_election", connection, index=False, if_exists="replace")
        races.to_sql("mart_legislative_race", connection, index=False, if_exists="replace")
        tec_crosswalk.to_sql("bridge_candidate_tec_filer", connection, index=False, if_exists="replace")
        tec_reports.to_sql("fact_tec_candidate_report", connection, index=False, if_exists="replace")
        tec_relationships.to_sql("bridge_tec_spac_candidate", connection, index=False, if_exists="replace")
        pd.DataFrame(registry).to_sql("warehouse_source_file", connection, index=False, if_exists="replace")
        connection.executescript("""
        CREATE UNIQUE INDEX ux_candidate_id ON fact_candidate_election(candidate_id);
        CREATE UNIQUE INDEX ux_race ON mart_legislative_race(cycle,chamber,district);
        CREATE INDEX ix_vote_office ON source_vote_observation(cycle,office_canonical);
        CREATE UNIQUE INDEX ux_candidate_tec_filer ON bridge_candidate_tec_filer(cycle,chamber,district,candidate_key);
        CREATE UNIQUE INDEX ux_tec_candidate_report ON fact_tec_candidate_report(cycle,chamber,district,candidate_key);
        CREATE UNIQUE INDEX ux_tec_spac_relationship ON bridge_tec_spac_candidate(relationship_id);
        CREATE INDEX ix_tec_filer ON fact_tec_candidate_report(filer_id);
        CREATE INDEX ix_spac_candidate_filer ON bridge_tec_spac_candidate(candidate_filer_id);
        """)
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("SQLite integrity check failed")
        connection.commit()
    finally:
        connection.close()
    DB.unlink(missing_ok=True)
    temp.replace(DB)
    candidates.to_csv(PROCESSED / "elections" / "canonical_candidates.csv", index=False)
    races.to_csv(PROCESSED / "elections" / "legislative_races.csv", index=False)
    print(f"Built {DB.relative_to(ROOT)} with {len(candidates)} candidate rows and {len(races)} race-universe rows")


if __name__ == "__main__":
    main()

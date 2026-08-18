"""Produce evidence-based historical and 2026 readiness manifests."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, ROOT, ensure_layout


def main() -> None:
    ensure_layout()
    races = pd.read_csv(PROCESSED / "elections" / "legislative_races.csv")
    features = pd.read_csv(PROCESSED / "features" / "historical_cmo_features.csv")
    cycles = pd.read_csv(ROOT / "config" / "cycle_plan_matrix.csv")
    coverage = (races.groupby(["cycle", "chamber"], as_index=False)
                .agg(universe_rows=("district", "size"), observed_races=("legislative_dem_margin", "count"),
                     contested_dr=("contest_status", lambda values: int((values == "contested_dr").sum()))))
    coverage["baseline_rows"] = coverage.apply(
        lambda row: int(features[(features.cycle == row.cycle) & (features.chamber == row.chamber)]
                        .statewide_index_margin.notna().sum()), axis=1,
    )
    coverage.to_csv(PROCESSED / "qa" / "historical_coverage.csv", index=False)
    required_cycles = set(range(2012, 2025, 2))
    loaded_cycles = set(map(int, races.cycle.unique()))
    historical_plan_unverified = cycles[(cycles.cycle <= 2024) & cycles.status.str.contains("provisional|verify")]
    forecast_baseline = pd.read_csv(PROCESSED / "features" / "2026_direct_baseline.csv")
    demographics_path = PROCESSED / "features" / "2024_district_demographics.csv"
    demographics = pd.read_csv(demographics_path) if demographics_path.exists() else pd.DataFrame()
    roster_path = PROCESSED / "features" / "2026_candidate_roster.csv"
    roster = pd.read_csv(roster_path) if roster_path.exists() else pd.DataFrame()
    warehouse = PROCESSED / "elections" / "texas_elections.sqlite"
    with sqlite3.connect(warehouse) as connection:
        finance = pd.read_sql_query(
            "SELECT * FROM fact_tec_candidate_report WHERE cycle = 2026", connection
        )
    plan_2026 = cycles[cycles.cycle.eq(2026)]
    plans_verified = len(plan_2026) == 2 and plan_2026.status.eq("verified").all()
    environment_path = ROOT / "config" / "2026_political_environment.csv"
    environment_available = environment_path.exists() and len(pd.read_csv(environment_path)) > 0
    blockers = []
    if not environment_available:
        blockers.append("no dated central 2026 political-environment snapshot")
    if not plans_verified:
        blockers.append("applicable 2026 House and Senate plans are not frozen as verified")
    reports = finance.reportInfoIdent.notna()
    filer_ids = finance.filer_id.notna()
    readiness = {
        "historical_ready": required_cycles.issubset(loaded_cycles) and historical_plan_unverified.empty,
        "historical_loaded_cycles": sorted(loaded_cycles),
        "historical_missing_cycles": sorted(required_cycles - loaded_cycles),
        "historical_model_status": "official_returns_complete_model_validation_active",
        "forecast_ready": bool(plans_verified and environment_available),
        "forecast_baseline_rows": len(forecast_baseline),
        "forecast_expected_district_rows": 181,
        "contemporary_demographic_rows": len(demographics),
        "contemporary_demographics_complete": len(demographics) == 181,
        "official_2026_candidate_rows": len(roster),
        "scheduled_2026_races": int(roster[["chamber", "district"]].drop_duplicates().shape[0]) if len(roster) else 0,
        "finance_filer_ids_resolved": int(filer_ids.sum()),
        "finance_applicable_reports": int(reports.sum()),
        "finance_explicit_zero_cash": int(finance.cash_on_hand.eq(0).sum()),
        "finance_filer_no_applicable_report": int((filer_ids & ~reports).sum()),
        "finance_filer_unresolved": int((~filer_ids).sum()),
        "plans_2026_verified": bool(plans_verified),
        "political_environment_snapshot_available": bool(environment_available),
        "forecast_blockers": blockers,
        "forecast_advisories": [
            "July candidate finance is not comparable to the historical eight-day feature and remains excluded from prediction",
            "headline CMO remains unpromoted because it misses the latest-cycle forward-error gate",
        ],
    }
    (PROCESSED / "qa" / "readiness.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")
    print(json.dumps(readiness, indent=2))


if __name__ == "__main__":
    main()
